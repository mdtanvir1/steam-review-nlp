"""Load each game's Steam Community review pages with Selenium (they load
more reviews on scroll), parse them with review_parser, and draw a time-spread sample."""
import math
import time

import pandas as pd
from selenium.webdriver.common.by import By

from .review_parser import parse_review_cards

CARD_CSS = "div.apphub_Card"
# Steam Community shows this warning instead of reviews for mature games
GATE_TEXT = "View Community Hub"
GATE_XPATH = f"//*[self::a or self::button or self::span or self::div][normalize-space(text())='{GATE_TEXT}']"


def pass_content_gate(browser, url):
    """Click 'View Community Hub' on the mature-content warning, then reload the review page.
    Returns True if the warning was there and was clicked."""
    for el in browser.driver.find_elements(By.XPATH, GATE_XPATH):
        try:
            el.click()
        except Exception:
            continue
        time.sleep(browser.cfg.delay_seconds)
        if not browser.wait_for(CARD_CSS, timeout=8):
            browser.get(url)                        # the click may land on the hub's front page
        return True
    return False


PAGE_FOR = {"all": "reviews", "negative": "negativereviews", "positive": "positivereviews"}


def reviews_url(cfg, appid, order, which="all"):
    return f"{cfg.community_base}/app/{appid}/{PAGE_FOR[which]}/?browsefilter={order}&filterLanguage=english&p=1"


def fetch_review_page(browser, cfg, appid, order, which="all", use_cache=True):
    """Scroll one page until review_pool_per_order cards have loaded (or no more load).
    Returns (html, log)."""
    target = cfg.review_pool_per_order
    cache = cfg.raw_dir / f"reviews_{appid}_{which}_{order}_{target}.html"
    base_log = {"appid": appid, "which": which, "order": order}
    if use_cache and cache.exists():
        return cache.read_text(encoding="utf-8"), {**base_log, "source": "cache"}
    url = reviews_url(cfg, appid, order, which)
    browser.get(url)
    gate = False
    if not browser.wait_for(CARD_CSS, timeout=8) and GATE_TEXT in browser.html:
        gate = pass_content_gate(browser, url)
    if not browser.wait_for(CARD_CSS):
        return "", {**base_log, "source": "live", "content_gate": gate, "cards_after_each_scroll": [0]}
    counts = browser.scroll_until(CARD_CSS, target, max_scrolls=max(cfg.max_scrolls, target // 10 + 5))
    html = browser.html
    cache.write_text(html, encoding="utf-8")
    return html, {**base_log, "source": "live", "content_gate": gate, "cards_after_each_scroll": counts}


def build_pool(browser, cfg, appid):
    """Every page in cfg.review_sources for one game, parsed and combined; duplicates removed."""
    rows, logs = [], []
    for which, order in cfg.review_sources:
        html, log = fetch_review_page(browser, cfg, appid, order, which)
        parsed = parse_review_cards(html, appid) if html else []
        rows += [{**r, "found_via": f"{which}/{order}"} for r in parsed]
        logs.append({**log, "cards_parsed": len(parsed)})
    pool = pd.DataFrame(rows)
    if not pool.empty:
        via = pool.groupby("review_key")["found_via"].agg(lambda s: " + ".join(sorted(set(s))))
        pool = pool.drop_duplicates("review_key").drop(columns="found_via").merge(via.rename("found_via"), on="review_key")
    return pool, logs


def usable(pool, cfg):
    """Reviews the model can use: labelled, long enough, not duplicated text."""
    if pool.empty or "recommended" not in pool:
        return pd.DataFrame(columns=["review_key", "recommended", "review", "n_words", "posted_date"])
    keep = pool[pool["recommended"].notna() & (pool["n_words"] >= cfg.min_words)]
    return keep.drop_duplicates("review").copy()


def sample_reviews(pool, cfg):
    """Label-stratified, time-spread sample for one game.
    Aims for target_negative_share Not Recommended reviews (all of them if fewer exist);
    the rest are Recommended. Each label is spread over time by time_spread()."""
    ok = usable(pool, cfg)
    n = cfg.reviews_per_game
    neg, pos = ok[ok["recommended"] == False], ok[ok["recommended"] == True]
    n_neg = min(round(n * cfg.target_negative_share), len(neg))
    n_pos = min(n - n_neg, len(pos))
    if n_neg + n_pos < n:                       # too few positives: use more negatives if available
        n_neg = min(n - n_pos, len(neg))
    parts = [time_spread(neg, n_neg, cfg), time_spread(pos, n_pos, cfg)]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts) if parts else ok.head(0).assign(time_window=0)


def time_spread(ok, n, cfg):
    """Split the posted dates into time_windows equal spans, take an equal share from each,
    then top up at random if a window runs short."""
    ok = ok.copy()
    if n <= 0 or ok.empty:
        return ok.head(0).assign(time_window=0)
    if len(ok) <= n:
        return ok.assign(time_window=0)
    dates = pd.to_datetime(ok["posted_date"])
    if dates.notna().sum() < 2 or dates.min() == dates.max():
        ok["time_window"] = 0
    else:
        edges = pd.date_range(dates.min(), dates.max(), periods=cfg.time_windows + 1)
        ok["time_window"] = pd.cut(dates, bins=edges, labels=False, include_lowest=True).fillna(0).astype(int)
    quota = math.ceil(n / cfg.time_windows)
    picked = pd.concat([g.sample(min(quota, len(g)), random_state=cfg.random_seed)
                        for _, g in ok.groupby("time_window")])
    if len(picked) < n:
        rest = ok.drop(picked.index)
        picked = pd.concat([picked, rest.sample(min(n - len(picked), len(rest)), random_state=cfg.random_seed)])
    return picked.head(n)


def pool_report(pool, cfg):
    """What one game's pool looks like before sampling."""
    if pool.empty:
        return {"cards": 0}
    ok = usable(pool, cfg)
    d = pd.to_datetime(pool["posted_date"])
    return {"cards": len(pool),
            "usable (labelled, >= min words)": len(ok),
            "not recommended (usable)": int((ok["recommended"] == False).sum()),
            "not recommended share (usable)": round(float((ok["recommended"] == False).mean()), 2),
            "found via": pool["found_via"].value_counts().to_dict(),
            "posted from": str(d.min().date()) if d.notna().any() else None,
            "posted to": str(d.max().date()) if d.notna().any() else None}


def natural_negative_share(pool):
    """Not Recommended share among reviews from the unfiltered 'all' pages only:
    an estimate of the real ratio, before the deliberate label balancing."""
    if pool.empty:
        return None
    unfiltered = pool[pool["found_via"].str.contains("all/")]
    return round(float((unfiltered["recommended"] == False).mean()), 3) if len(unfiltered) else None


def collect_corpus(browser, cfg, games):
    """Pool and sample every game. Returns (corpus, pools, page logs, per-game report).
    corpus = the sampled reviews; pools = everything loaded (kept for analysis)."""
    samples, pools, logs, report = [], [], [], []
    for i, g in enumerate(games.itertuples(index=False), 1):
        name = getattr(g, "name", None) or g.title
        meta = {"genre": g.genre, "band": g.band, "game_name": name}
        pool, page_logs = build_pool(browser, cfg, int(g.appid))
        sample = sample_reviews(pool, cfg)
        samples.append(sample.assign(**meta))
        pools.append(pool.assign(**meta))
        logs += page_logs
        info = pool_report(pool, cfg)
        info.pop("found via", None)
        report.append({**meta, "appid": int(g.appid), **info,
                       "natural negative share": natural_negative_share(pool),
                       "sampled": len(sample),
                       "sampled not recommended": int((sample["recommended"] == False).sum()) if len(sample) else 0})
        print(f"[{i}/{len(games)}] {g.genre:<11} {str(name)[:38]:<38} pool {info.get('cards', 0):>4} | "
              f"sampled {len(sample):>3} ({report[-1]['sampled not recommended']} not recommended)")
    corpus = pd.concat(samples, ignore_index=True)
    all_pools = pd.concat(pools, ignore_index=True)
    return corpus, all_pools, logs, pd.DataFrame(report)
