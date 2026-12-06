"""Audit of the collected data before cleaning.
Read-only: nothing is changed or removed here, so every later cleaning rule is based on evidence."""
import re

import numpy as np
import pandas as pd

URL = re.compile(r"https?://|www\.", re.I)
REPEAT = re.compile(r"(.)\1{5,}")                 # the same character 6+ times: "!!!!!!", "aaaaaa"
EN_STOPWORDS = {"the", "and", "is", "it", "to", "a", "of", "i", "this", "you", "that", "in", "for", "but", "game", "not"}


def load(cfg, tag="full"):
    d = cfg.processed_dir
    corpus = pd.read_csv(d / f"{tag}_corpus.csv", parse_dates=["posted_date"])
    pools = pd.read_csv(d / f"{tag}_pools.csv", parse_dates=["posted_date"])
    games = pd.read_csv(d / f"{tag}_games.csv")
    return corpus, pools, games


def text_flags(text):
    """Simple yes/no flags for unusual text. Used to count, not yet to remove."""
    t = str(text)
    letters = [c for c in t if c.isalpha()]
    words = re.findall(r"[a-z']+", t.lower())
    lines = [ln for ln in t.splitlines() if ln.strip()]
    symbol_lines = [ln for ln in lines if sum(c.isalnum() for c in ln) < 0.5 * len(ln.strip())]
    return {
        "has_url": bool(URL.search(t)),
        "repeated_chars": bool(REPEAT.search(t)),
        "ascii_art": len(symbol_lines) >= 3,                                  # 3+ lines mostly symbols
        "mostly_caps": len(letters) > 20 and sum(c.isupper() for c in letters) / len(letters) > 0.6,
        "non_latin": len(letters) > 0 and sum(not c.isascii() for c in letters) / len(letters) > 0.3,
        "few_english_words": len(words) >= 10 and sum(w in EN_STOPWORDS for w in words) / len(words) < 0.03,
    }


def audit(corpus, pools, games):
    """Returns a dict of small tables, one per check."""
    out = {}
    c = corpus.copy()
    c["words_recount"] = c["review"].astype(str).str.split().str.len()

    out["1. Size and balance"] = pd.DataFrame({
        "measure": ["reviews", "games", "genres", "reviews per game (min-max)", "not recommended",
                    "not recommended share"],
        "value": [len(c), c["appid"].nunique(), c["genre"].nunique(),
                  f"{c.groupby('appid').size().min()}-{c.groupby('appid').size().max()}",
                  int((c["recommended"] == False).sum()), f"{(c['recommended'] == False).mean():.1%}"]})

    out["2. Label share by band and genre"] = (c.assign(not_rec=c["recommended"] == False)
        .pivot_table(index="genre", columns="band", values="not_rec", aggfunc="mean").round(2)
        .reindex(columns=["high", "mid", "low"]))

    miss = c.isna().sum()
    out["3. Missing values"] = miss[miss > 0].rename("missing").to_frame() if miss.any() else pd.DataFrame({"missing": ["none"]})

    dup_text = c[c.duplicated("review", keep=False)]
    out["4. Duplicates"] = pd.DataFrame({
        "check": ["duplicate review_key", "identical review text", "identical text across different games",
                  "word count matches recount"],
        "result": [int(c["review_key"].duplicated().sum()), int(c["review"].duplicated().sum()),
                   int(dup_text.groupby("review")["appid"].nunique().gt(1).sum()),
                   bool((c["words_recount"] == c["n_words"]).all())]})

    out["5. Review length (words)"] = c.groupby("recommended")["n_words"].describe(
        percentiles=[.25, .5, .75, .95]).round(0)

    flags = pd.DataFrame([text_flags(t) for t in c["review"]], index=c.index)
    out["6. Unusual text (count of reviews)"] = flags.sum().rename("reviews").to_frame()
    out["_flags"] = flags                                   # kept for examples

    games_year = games.set_index("appid")["release_year"]
    c["release_year"] = c["appid"].map(games_year)
    early = c[c["posted_date"].dt.year < c["release_year"]]
    out["7. Dates"] = pd.DataFrame({
        "measure": ["earliest review", "latest review", "reviews posted before the listed release year",
                    "games with such reviews"],
        "value": [str(c["posted_date"].min().date()), str(c["posted_date"].max().date()), len(early),
                  early["game_name"].nunique()]})

    h = c["hours_on_record"]
    out["8. Hours played"] = pd.DataFrame({
        "measure": ["missing", "under 1 hour", "median: recommended", "median: not recommended"],
        "value": [int(h.isna().sum()), int((h < 1).sum()),
                  c.loc[c["recommended"] == True, "hours_on_record"].median(),
                  c.loc[c["recommended"] == False, "hours_on_record"].median()]})

    unf = pools[pools["found_via"].str.contains("all/")]
    out["9. Pools (all loaded reviews)"] = pd.DataFrame({
        "measure": ["reviews loaded", "labelled and >= 20 words", "natural not-recommended share (unfiltered pages)"],
        "value": [pools["review_key"].nunique(),
                  int((pools["recommended"].notna() & (pools["n_words"] >= 20)).sum()),
                  f"{(unf['recommended'] == False).mean():.1%}"]})
    return out


def examples(corpus, flags, flag, n=3, chars=300):
    """A few flagged reviews to look at before deciding a cleaning rule."""
    idx = flags.index[flags[flag]][:n]
    return [(corpus.loc[i, "game_name"], corpus.loc[i, "recommended"], str(corpus.loc[i, "review"])[:chars]) for i in idx]
