"""Text preprocessing: one text version per model family.

text_vader  cleaned text, case and punctuation kept (VADER uses both)
text_bert   cleaned text on one line (DistilBERT has its own tokenizer)
text_tokens lower-case tokens, stopwords removed except negations, game title masked
            (TF-IDF and Word2Vec)
"""
import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "nobody", "nowhere", "neither", "cannot",
             "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "won't", "wouldn't",
             "can't", "couldn't", "shouldn't", "haven't", "hasn't", "hadn't", "without"}
STOPWORDS = (set(ENGLISH_STOP_WORDS) | {"i'm", "i've", "it's", "that's", "there's", "you're", "i'd", "i'll"}) - NEGATIONS
TITLE_MASK = "gametitle"


def title_words(game_name):
    """Distinctive words of a game title, e.g. 'Dwarf Fortress' -> {'dwarf', 'fortress'}."""
    return {w for w in TOKEN.findall(str(game_name).lower()) if len(w) > 2 and w not in STOPWORDS}


def tokenize(text, mask=frozenset()):
    """Lower-case word tokens, apostrophes normalised, stopwords dropped, title words masked.
    A run of title words becomes a single mask token."""
    t = str(text).lower().replace("’", "'")
    out = []
    for w in TOKEN.findall(t):
        if w in mask:
            if not out or out[-1] != TITLE_MASK:
                out.append(TITLE_MASK)
        elif w not in STOPWORDS:
            out.append(w)
    return out


def preprocess(df):
    out = df.copy()
    out["text_vader"] = out["review_clean"]
    out["text_bert"] = out["review_clean"].str.replace(r"\s*\n\s*", " ", regex=True)
    toks = [tokenize(t, title_words(g)) for t, g in zip(out["review_clean"], out["game_name"])]
    out["text_tokens"] = [" ".join(t) for t in toks]
    out["n_tokens"] = [len(t) for t in toks]
    return out


def preprocessing_summary(df):
    """Effect of each preprocessing choice on the vocabulary."""
    all_words = [w for t in df["review_clean"] for w in TOKEN.findall(str(t).lower().replace("’", "'"))]
    kept = [w for t in df["text_tokens"] for w in t.split()]
    neg_kept = sum(w in NEGATIONS for w in kept)
    return pd.DataFrame({
        "measure": ["word tokens before stopword removal", "word tokens after", "share removed",
                    "vocabulary before", "vocabulary after", "negation tokens kept",
                    "game-title tokens masked", "median tokens per review", "reviews with < 5 tokens"],
        "value": [len(all_words), len(kept), f"{1 - len(kept) / len(all_words):.0%}",
                  len(set(all_words)), len(set(kept)), neg_kept, kept.count(TITLE_MASK),
                  int(df["n_tokens"].median()), int((df["n_tokens"] < 5).sum())]})


def top_tokens(df, n=15):
    """Most frequent tokens per label (a first look before EDA)."""
    rows = {}
    for label, grp in df.groupby("recommended"):
        c = Counter(w for t in grp["text_tokens"] for w in t.split() if w != TITLE_MASK)
        rows["recommended" if label else "not recommended"] = [f"{w} ({k})" for w, k in c.most_common(n)]
    return pd.DataFrame(rows)
