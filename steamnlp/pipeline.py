"""Full crawl: choose games -> store pages -> reviews, with a log file.
Resumable: every page is cached, so re-running skips work already done.
One game failing is logged and skipped; a crashed Chrome is restarted."""
import time
import traceback
from datetime import datetime

import pandas as pd

from . import details, reviews, sampling
from .browser import Browser


class RunLog:
    """Print and append every message to a log file (readable while the crawl runs)."""
    def __init__(self, path):
        self.path = path

    def __call__(self, msg):
        line = f"{datetime.now():%H:%M:%S}  {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class ProgressBrowser(Browser):
    """A Browser that logs every page it loads, with progress and time left for review pages."""
    def __init__(self, cfg, log, start, state=None):
        super().__init__(cfg)
        self.log, self.start = log, start
        self.state = state if state is not None else {"review_target": None, "review_done": 0}

    def get(self, url):
        super().get(url)
        mins = (time.time() - self.start) / 60
        short = url.split("://", 1)[-1].split("?")[0]
        st = self.state
        if "reviews/" in url and st["review_target"]:
            st["review_done"] += 1
            done, target = st["review_done"], st["review_target"]
            per_page = (time.time() - st["review_clock"]) / 60 / done
            left = per_page * max(target - done, 0)
            self.log(f"    review page {done}/{target} ({done / target:.0%}) {short} | {mins:.0f} min | about {left:.0f} min left")
        else:
            self.log(f"    loaded {short} | {mins:.0f} min")


def run_full_crawl(cfg, frame, tag="full", max_tries_per_stratum=6, max_attempts_per_game=2):
    """For every stratum (genre x band x rating group), walk the candidates in pick_rank order
    until one game passes all checks: store page loads, not software, and enough usable reviews.
    Every candidate tried is logged with the reason it was chosen or skipped."""
    cfg.ensure_dirs()
    out = cfg.processed_dir
    log = RunLog(cfg.data_dir / f"{tag}_crawl.log")
    start = time.time()
    log(f"=== {tag} crawl started: {cfg.summary()} ===")

    ranked = sampling.rank_candidates(frame, cfg)
    ranked.to_csv(out / f"ranked_candidates_{tag}.csv", index=False)
    strata = list(ranked.groupby(["genre", "band", "rating_group"], sort=False))
    log(f"Candidates ranked: {len(ranked)} across {len(strata)} strata")

    # review pages still to load for each stratum's first choice (used for the time-left estimate)
    firsts = ranked[ranked["pick_rank"] == 1]["appid"]
    to_load = sum(not (cfg.raw_dir / f"reviews_{a}_{w}_{o}_{cfg.review_pool_per_order}.html").exists()
                  for a in firsts for w, o in cfg.review_sources)
    log(f"Review pages to load (first choices): {to_load} of {len(firsts) * len(cfg.review_sources)}")

    browser = ProgressBrowser(cfg, log, start, {"review_target": to_load, "review_done": 0, "review_clock": time.time()})
    details.set_age_cookies(browser, cfg)
    chosen, tried, samples, pools, page_logs, report = [], [], [], [], [], []

    def save():
        pd.DataFrame(chosen).to_csv(out / f"{tag}_games.csv", index=False)
        pd.DataFrame(tried).to_csv(out / f"{tag}_games_tried.csv", index=False)
        if samples:
            pd.concat(samples, ignore_index=True).to_csv(out / f"{tag}_corpus.csv", index=False)
            pd.concat(pools, ignore_index=True).to_csv(out / f"{tag}_pools.csv", index=False)
        pd.DataFrame(report).to_csv(out / f"{tag}_game_report.csv", index=False)
        pd.DataFrame(page_logs).to_csv(out / f"{tag}_page_logs.csv", index=False)

    try:
        for s_no, ((genre, band, group), cands) in enumerate(strata, 1):
            accepted = False
            for _, cand in cands.sort_values("pick_rank").head(max_tries_per_stratum).iterrows():
                entry = {"genre": genre, "band": band, "rating_group": group,
                         "pick_rank": cand["pick_rank"], "appid": cand["appid"], "title": cand["title"]}
                html, status, info, pool, logs = None, "error", None, None, []
                for attempt in range(1, max_attempts_per_game + 1):
                    try:
                        html, status = details.fetch_store_page(browser, cfg, cand["appid"])
                        if html is None:
                            break
                        info = details.parse_store_page(html)
                        if info["is_software"]:
                            break
                        pool, logs = reviews.build_pool(browser, cfg, int(cand["appid"]))
                        break
                    except Exception as err:
                        log(f"  ERROR on {cand['title']} (attempt {attempt}): {type(err).__name__}: {str(err)[:150]}")
                        with open(cfg.data_dir / f"{tag}_errors.log", "a", encoding="utf-8") as f:
                            f.write(f"\n--- {cand['title']} ({cand['appid']}) attempt {attempt}\n{traceback.format_exc()}")
                        state = browser.state
                        browser.quit()
                        browser = ProgressBrowser(cfg, log, start, state)      # fresh Chrome
                        details.set_age_cookies(browser, cfg)
                        html = None
                if html is None:
                    tried.append({**entry, "result": f"skipped: store page ({status})"})
                    continue
                if info["is_software"]:
                    tried.append({**entry, "result": f"skipped: software ({info['store_genres']})"})
                    continue
                if pool is None:
                    tried.append({**entry, "result": "skipped: error collecting reviews"})
                    continue
                n_usable = len(reviews.usable(pool, cfg))
                if n_usable < cfg.reviews_per_game:
                    tried.append({**entry, "result": f"skipped: only {n_usable} usable reviews"})
                    log(f"    {cand['title']}: only {n_usable} usable reviews, trying the next backup")
                    page_logs += logs
                    continue
                # accepted
                sample = reviews.sample_reviews(pool, cfg)
                name = info["name"] or cand["title"]
                meta = {"genre": genre, "band": band, "rating_group": group, "game_name": name}
                chosen.append({**cand.to_dict(), **info})
                tried.append({**entry, "result": "chosen"})
                samples.append(sample.assign(**meta))
                pools.append(pool.assign(**meta))
                page_logs += logs
                rep = reviews.pool_report(pool, cfg)
                rep.pop("found via", None)
                n_neg = int((sample["recommended"] == False).sum())
                report.append({**meta, "appid": int(cand["appid"]), **rep,
                               "natural negative share": reviews.natural_negative_share(pool),
                               "sampled": len(sample), "sampled not recommended": n_neg,
                               "content gate": any(l.get("content_gate") for l in logs)})
                mins = (time.time() - start) / 60
                log(f"[{s_no}/{len(strata)}] {genre:<11} {band:<4} {str(name)[:34]:<34} "
                    f"pool {rep.get('cards', 0):>4} | sampled {len(sample):>3} ({n_neg} not rec.) | {mins:.0f} min")
                accepted = True
                save()
                break
            if not accepted:
                log(f"[{s_no}/{len(strata)}] WARNING: no usable game found for {genre} / {band} / group {group}")
                save()
    finally:
        browser.quit()

    save()
    corpus = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()
    skipped = sum(t["result"].startswith("skipped") for t in tried)
    log(f"=== Done in {(time.time() - start) / 60:.0f} min: {len(corpus)} reviews from "
        f"{len(chosen)} games; {int((corpus['recommended'] == False).sum()) if len(corpus) else 0} not recommended; "
        f"{skipped} candidates skipped ===")
    return corpus, pd.DataFrame(report)


def progress(cfg, tag="full", last=15):
    """Last lines of the crawl log (can be read from another notebook while a crawl runs)."""
    path = cfg.data_dir / f"{tag}_crawl.log"
    if not path.exists():
        return "No log yet."
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[-last:])
