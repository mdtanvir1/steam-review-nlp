"""Find candidate games for each genre on Steam's search page.
Selenium scrolls (the page loads more games through JavaScript); BeautifulSoup parses."""
import re

import pandas as pd
from bs4 import BeautifulSoup

ROW_CSS = "a.search_result_row"


def search_url(cfg, tag_id, sort_by=None):
    """sort_by: None (Steam's relevance order), "Reviews_DESC", "Released_DESC", ..."""
    url = f"{cfg.store_base}/search/?tags={tag_id}&category1=998&supportedlang=english"
    return url + (f"&sort_by={sort_by}" if sort_by else "")


def parse_search_rows(html):
    """Each search result -> appid, title, release year, total reviews, % positive."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for a in soup.select(ROW_CSS):
        appid = a.get("data-ds-appid", "")
        if not appid.isdigit():                  # bundles list several IDs: skip them
            continue
        title = a.select_one("span.title")
        released = a.select_one("div.search_released")
        summary = a.select_one("span.search_review_summary")
        n_reviews = pct_positive = None
        if summary is not None and summary.get("data-tooltip-html"):
            m = re.search(r"(\d+)% of the ([\d,]+) user reviews", summary["data-tooltip-html"])
            if m:
                pct_positive, n_reviews = int(m.group(1)), int(m.group(2).replace(",", ""))
        year = re.search(r"\b(19|20)\d{2}\b", released.get_text()) if released else None
        rows.append({
            "appid": int(appid),
            "title": title.get_text(strip=True) if title else None,
            "release_text": released.get_text(strip=True) if released else None,
            "release_year": int(year.group(0)) if year else None,
            "total_reviews": n_reviews,
            "pct_positive": pct_positive,
        })
    return rows


def popularity_band(n_reviews, bands):
    if n_reviews is None or pd.isna(n_reviews):
        return None
    for band, (low, high) in bands.items():
        if n_reviews >= low and (high is None or n_reviews <= high):
            return band
    return None


def discover_genre(browser, cfg, genre, tag_id, sort_by=None, target=None, use_cache=True):
    """Scroll one genre's search page, save it, parse it. Returns (games DataFrame, scroll log).
    Each (tag, sort order, target) is saved separately in data/raw/."""
    target = target or cfg.search_results_per_genre
    order = sort_by or "relevance"
    cache = cfg.raw_dir / f"search_{tag_id}_{order}_{target}.html"
    url = search_url(cfg, tag_id, sort_by)
    if use_cache and cache.exists():
        html, log = cache.read_text(encoding="utf-8"), {"genre": genre, "order": order, "source": "cache"}
    else:
        browser.get(url)
        if not browser.wait_for(ROW_CSS):
            raise RuntimeError(f"No search results appeared for {genre}: open {url} to check")
        max_scrolls = max(cfg.max_scrolls, target // 50 + 5)     # about 50 games load per scroll
        counts = browser.scroll_until(ROW_CSS, target, max_scrolls)
        html = browser.html
        cache.write_text(html, encoding="utf-8")
        log = {"genre": genre, "order": order, "source": "live", "rows_after_each_scroll": counts}
    df = pd.DataFrame(parse_search_rows(html)).drop_duplicates("appid")
    df["genre"] = genre
    df["order"] = order
    df["band"] = df["total_reviews"].apply(lambda n: popularity_band(n, cfg.popularity_bands))
    log["games_parsed"] = len(df)
    return df, log


def eligible_games(df, cfg):
    """Games released in the study years that fall in a popularity band."""
    first, last = cfg.release_years
    return df[df["release_year"].between(first, last) & df["band"].notna()]


def check_search_rows(df):
    """How complete is each parsed field?"""
    return {
        "games": len(df),
        "year missing": int(df["release_year"].isna().sum()),
        "review count missing": int(df["total_reviews"].isna().sum()),
        "duplicate appids": int(df["appid"].duplicated().sum()),
    }


def compare_frames(frames, cfg):
    """frames: {name: DataFrame}. Eligible games per popularity band for each way of building the list."""
    table = {name: eligible_games(df, cfg)["band"].value_counts() for name, df in frames.items()}
    out = pd.DataFrame(table).T.reindex(columns=list(cfg.popularity_bands)).fillna(0).astype(int)
    out["all games loaded"] = [len(df) for df in frames.values()]
    return out


# Sampling frame = the two orderings combined (neither ordering covers all bands alone)
DEFAULT_FRAME = (("relevance", None, 1000), ("user reviews", "Reviews_DESC", 1000))


def build_frame(browser, cfg, genre, tag_id, ways=DEFAULT_FRAME):
    """One genre's candidate list from several orderings, duplicates removed.
    'found_via' records which ordering(s) found each game."""
    parts, logs = [], []
    for name, sort_by, target in ways:
        df, log = discover_genre(browser, cfg, genre, tag_id, sort_by=sort_by, target=target)
        parts.append(df.assign(found_via=name))
        logs.append(log)
    combined = pd.concat(parts, ignore_index=True)
    via = combined.groupby("appid")["found_via"].agg(lambda s: " + ".join(sorted(set(s))))
    frame = combined.drop_duplicates("appid").drop(columns=["found_via", "order"])
    return frame.merge(via.rename("found_via"), on="appid"), logs


def build_all_frames(browser, cfg, ways=DEFAULT_FRAME, save=True):
    """Every genre's frame in one table (a game can appear under several genres)."""
    frames, logs = [], []
    for genre, tag_id in cfg.genres.items():
        frame, genre_logs = build_frame(browser, cfg, genre, tag_id, ways)
        frames.append(frame)
        logs += genre_logs
        print(f"{genre:<11} {len(frame)} unique games")
    all_frames = pd.concat(frames, ignore_index=True)
    if save:
        all_frames.to_csv(cfg.processed_dir / "sampling_frame.csv", index=False)
    return all_frames, logs


def frame_summary(all_frames, cfg):
    """Eligible games per genre and band, and the median % positive (checks rating bias)."""
    elig = eligible_games(all_frames, cfg)
    bands = list(cfg.popularity_bands)
    counts = elig.pivot_table(index="genre", columns="band", values="appid", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=bands, fill_value=0)
    pct = elig.pivot_table(index="genre", columns="band", values="pct_positive", aggfunc="median")
    pct = pct.reindex(columns=bands).round(0)
    return counts.join(pct.add_prefix("median % positive: "))
