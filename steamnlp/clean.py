"""Cleaning rules, each one based on the data quality audit.

Keeps the original text in `review_raw` and writes the cleaned text to `review_clean`
(case kept: lower-casing and tokens come in preprocessing). Reviews that fail a rule are logged
with the reason, and refilled from the same game's pool with the same label."""
import re
import unicodedata

import pandas as pd

HEARTS = re.compile(r"♥+")                         # Steam's profanity filter
URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
REPEAT = re.compile(r"([A-Za-z!?])\1{2,}")          # 3+ of the same letter or !/? -> 2 ("YESSSS" -> "YESS")
MARKDOWN = re.compile(r"[#*_~>|`]+")                # formatting symbols (the words stay)
SPACES = re.compile(r"[ \t]+")
WORD = re.compile(r"[a-z']+")
EN_COMMON = set("the and is it to a of i this you that in for but not with my was are on have be so if just "
                "game play like it's i'm can do all get no more there what they time one fun".split())
# Every non-English review the audit found was Indonesian or Malay, so these act as a second signal
ID_COMMON = set("yang dan ini itu tidak ada dengan untuk di ke dari saya aku gua gw banget juga tapi sama "
                "nya bisa lebih sudah belum sangat kalian buat main bagus seru cerita kurang tak nak lagi "
                "walaupun gamenya ceritanya pertama".split())


def _mostly_symbols(line):
    s = line.strip()
    return bool(s) and sum(c.isalnum() for c in s) < 0.5 * len(s)


def _mostly_non_latin(line):
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and sum(not c.isascii() for c in letters) / len(letters) > 0.5


def clean_text(text):
    """Normalise one review. Order matters: hearts and links first, then line filters, then spacing."""
    t = unicodedata.normalize("NFKC", str(text))
    t = HEARTS.sub(" censored ", t)
    t = URL.sub(" url ", t)
    t = MARKDOWN.sub(" ", t)
    lines = [ln for ln in t.splitlines() if not _mostly_symbols(ln) and not _mostly_non_latin(ln)]
    t = "\n".join(lines)
    t = REPEAT.sub(r"\1\1", t)
    t = "\n".join(SPACES.sub(" ", ln).strip() for ln in t.splitlines())
    return re.sub(r"\n{2,}", "\n", t).strip()


def language_shares(text):
    """Share of words that are common English words, and common Indonesian/Malay words."""
    words = WORD.findall(str(text).lower())
    if not words:
        return 0.0, 0.0
    return (sum(w in EN_COMMON for w in words) / len(words), sum(w in ID_COMMON for w in words) / len(words))


def exclusion_reason(clean, min_words=20):
    """Why a cleaned review should not be used (None = keep).
    Words are counted the same way as during collection (split on spaces)."""
    if len(clean.split()) < min_words:
        return f"under {min_words} words after cleaning"
    words = WORD.findall(clean.lower())
    if words and len(set(words)) / len(words) < 0.25:
        return "spam (very repetitive)"
    en, idn = language_shares(clean)
    if idn >= 0.06:
        return "not English (Indonesian/Malay)"
    if en < 0.10:
        return "not English"
    return None


def apply_rules(df, min_words=20):
    out = df.copy()
    out["review_raw"] = out["review"]
    out["review_clean"] = out["review"].map(clean_text)
    out["exclude_reason"] = out["review_clean"].map(lambda t: exclusion_reason(t, min_words))
    out["english_share"] = out["review_clean"].map(lambda t: round(language_shares(t)[0], 3))
    out["n_words_clean"] = out["review_clean"].str.split().str.len()
    return out


def clean_corpus(corpus, pools, games, cfg):
    """Returns (clean corpus, log of every excluded or refilled review)."""
    c = apply_rules(corpus, cfg.min_words)
    excluded = c[c["exclude_reason"].notna()]
    kept = c[c["exclude_reason"].isna()].assign(refilled=False)

    # refill: same game, same label, not already used, passes every rule
    p = pools[pools["recommended"].notna() & ~pools["review_key"].isin(corpus["review_key"])]
    p = apply_rules(p.drop_duplicates("review_key"), cfg.min_words)
    p = p[p["exclude_reason"].isna()]
    refills, log = [], []
    for (appid, label), grp in excluded.groupby(["appid", "recommended"]):
        cand = p[(p["appid"] == appid) & (p["recommended"] == label)]
        take = cand.sample(min(len(grp), len(cand)), random_state=cfg.random_seed)
        refills.append(take.assign(refilled=True))
        for _, r in grp.iterrows():
            log.append({"game_name": r["game_name"], "recommended": label, "action": "excluded",
                        "reason": r["exclude_reason"], "text_start": str(r["review_raw"])[:120]})
        for _, r in take.iterrows():
            log.append({"game_name": r["game_name"], "recommended": label, "action": "refilled from pool",
                        "reason": "", "text_start": str(r["review_raw"])[:120]})
        if len(take) < len(grp):
            log.append({"game_name": grp["game_name"].iloc[0], "recommended": label, "action": "not refilled",
                        "reason": f"pool had only {len(take)} spare", "text_start": ""})
    clean = pd.concat([kept] + refills, ignore_index=True)

    # flags for later analysis (nothing removed for these)
    year = games.set_index("appid")["release_year"]
    early = games.set_index("appid")["store_genres"].fillna("").str.contains("Early Access")
    clean["posted_before_release_year"] = pd.to_datetime(clean["posted_date"]).dt.year < clean["appid"].map(year)
    clean["game_lists_early_access"] = clean["appid"].map(early)
    clean["under_1_hour"] = clean["hours_on_record"] < 1
    clean = clean.drop(columns=[c for c in ["hours_at_review", "exclude_reason", "review", "game_lists_early_access"]
                                if c in clean.columns])
    return clean, pd.DataFrame(log)


def cleaning_summary(before, after, log):
    ex = log[log["action"] == "excluded"]
    return pd.DataFrame({
        "measure": ["reviews before", "excluded", "refilled from pools", "reviews after",
                    "not recommended after", "games with 34 reviews"] + [f"excluded: {r}" for r in ex["reason"].value_counts().index],
        "value": [len(before), len(ex), int((log["action"] == "refilled from pool").sum()), len(after),
                  f"{(after['recommended'] == False).mean():.1%}",
                  f"{int((after.groupby('appid').size() == 34).sum())} of {after['appid'].nunique()}"]
                 + list(ex["reason"].value_counts().values)})
