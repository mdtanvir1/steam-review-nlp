"""Feature extraction for the review classifiers.

TF-IDF features are fitted on training reviews only and then applied to the
test sets, so no information from held-out games reaches the vocabulary or
the IDF weights.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocess import TITLE_MASK


# Loading

def load_model_data(cfg):
    """Return (model_data, natural_test) with token text ready for vectorising."""
    data = pd.read_csv(cfg.processed_dir / "model_data.csv")
    natural = pd.read_csv(cfg.processed_dir / "natural_test.csv")
    for df in (data, natural):
        df["text_tokens"] = df["text_tokens"].fillna("").astype(str)
        df["label"] = (~df["recommended"].astype(bool)).astype(int)   # 1 = Not Recommended
    return data, natural


# TF-IDF

def make_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
               max_features=None, vocabulary=None):
    """TF-IDF on pre-tokenised text (tokens separated by spaces)."""
    return TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False,
        ngram_range=ngram_range, min_df=min_df, max_df=max_df,
        sublinear_tf=sublinear_tf, max_features=max_features,
        vocabulary=vocabulary, dtype=np.float32,
    )


def games_per_term(vec, X, groups):
    """Number of distinct games whose reviews use each term."""
    groups = np.asarray(groups)
    X = X.tocsc()
    return np.array([len(np.unique(groups[X.indices[X.indptr[j]:X.indptr[j + 1]]]))
                     for j in range(X.shape[1])])


def fit_tfidf(texts, groups=None, min_games=1, **params):
    """Fit TF-IDF on training texts.

    min_games > 1 keeps only terms used in at least that many games, which
    removes game-specific vocabulary (names, unique mechanics).
    """
    vec = make_tfidf(**params)
    X = vec.fit_transform(texts)
    if min_games > 1:
        if groups is None:
            raise ValueError("groups (game ids) are required when min_games > 1")
        spread = games_per_term(vec, X, groups)
        kept = vec.get_feature_names_out()[spread >= min_games]
        keep = {k: v for k, v in params.items() if k not in ("min_df", "max_df", "max_features")}
        vec = make_tfidf(vocabulary=kept, **keep)
        X = vec.fit_transform(texts)
    return vec, X


# Reports

def vocabulary_table(vec, X, groups):
    """One row per term: n-gram size, document frequency, games, IDF."""
    terms = vec.get_feature_names_out()
    return pd.DataFrame({
        "term": terms,
        "ngram": [t.count(" ") + 1 for t in terms],
        "doc_freq": np.asarray((X > 0).sum(axis=0)).ravel(),
        "games": games_per_term(vec, X, groups),
        "idf": vec.idf_.round(3),
    }).sort_values("doc_freq", ascending=False, ignore_index=True)


def token_coverage(vec, texts):
    """Share of unigram tokens found in the vocabulary (title mask excluded)."""
    vocab = set(vec.vocabulary_)
    toks = [w for t in texts for w in t.split() if w != TITLE_MASK]
    return round(sum(w in vocab for w in toks) / max(len(toks), 1), 3)


def tfidf_summary(vec, matrices, texts):
    """Size, sparsity and coverage for each named matrix (train, test, ...)."""
    terms = vec.get_feature_names_out()
    rows = []
    for name, X in matrices.items():
        nnz = np.diff(X.tocsr().indptr)
        rows.append({
            "set": name, "reviews": X.shape[0], "features": X.shape[1],
            "unigrams": int(sum(" " not in t for t in terms)),
            "bigrams": int(sum(" " in t for t in terms)),
            "density %": round(100 * X.nnz / max(X.shape[0] * X.shape[1], 1), 3),
            "median terms per review": int(np.median(nnz)),
            "empty reviews": int((nnz == 0).sum()),
            "token coverage": token_coverage(vec, texts[name]),
        })
    return pd.DataFrame(rows)


def spread_summary(vocab):
    """How many terms are confined to one game or spread across many."""
    bins = pd.cut(vocab["games"], [0, 1, 2, 4, 9, np.inf],
                  labels=["1 game", "2 games", "3-4 games", "5-9 games", "10+ games"])
    return (vocab.groupby(bins, observed=False)
                 .agg(terms=("term", "size"), bigrams=("ngram", lambda s: int((s == 2).sum())))
                 .assign(share=lambda t: (t["terms"] / t["terms"].sum()).map("{:.1%}".format)))


def top_terms(vec, X, labels, n=15):
    """Terms with the largest gap in mean TF-IDF between the two classes."""
    labels = np.asarray(labels)
    terms = vec.get_feature_names_out()
    neg = np.asarray(X[labels == 1].mean(axis=0)).ravel()
    pos = np.asarray(X[labels == 0].mean(axis=0)).ravel()
    gap = neg - pos
    keep = np.array([t != TITLE_MASK for t in terms])
    order = np.argsort(gap)
    neg_idx = [i for i in order[::-1] if keep[i]][:n]
    pos_idx = [i for i in order if keep[i]][:n]
    return pd.DataFrame({
        "not recommended": terms[neg_idx], "gap (neg)": gap[neg_idx].round(4),
        "recommended": terms[pos_idx], "gap (pos)": (-gap[pos_idx]).round(4),
    })


# Word2Vec

def sentences_by_game(pools, appids, min_words=5):
    """Token lists of every loaded review, grouped by game: {appid: [[tokens], ...]}.

    Labels are not used. Only the given games are included.
    """
    from . import clean, preprocess
    p = pools[pools["appid"].isin(set(appids)) & pools["review"].notna()].drop_duplicates("review_key")
    p = clean.apply_rules(p, min_words)
    p = preprocess.preprocess(p[p["exclude_reason"].isna()])
    p = p[p["text_tokens"].str.len() > 0]
    return {a: [t.split() for t in g["text_tokens"]] for a, g in p.groupby("appid")}


def embedding_corpus(pools, data, min_words=5):
    """Token lists for training Word2Vec: every loaded review of the training games.

    Reviews of test games are excluded, so their vocabulary stays unseen.
    """
    train_ids = sorted(set(data.loc[data["split"] == "train", "appid"]))
    by_game = sentences_by_game(pools, train_ids, min_words)
    return [s for a in train_ids for s in by_game.get(a, [])]


def train_word2vec(sentences, vector_size=100, window=5, min_count=2, sg=1,
                   epochs=20, seed=5851, workers=1):
    """Skip-gram Word2Vec (sg=1), which suits small corpora. workers=1 keeps runs repeatable."""
    from gensim.models import Word2Vec
    return Word2Vec(sentences=sentences, vector_size=vector_size, window=window,
                    min_count=min_count, sg=sg, epochs=epochs, seed=seed, workers=workers)


def doc_vectors(wv, texts, idf=None):
    """One vector per review: mean of its word vectors, optionally IDF-weighted.

    idf: dict term -> weight (e.g. from a fitted TF-IDF). Reviews with no
    known words get a zero vector.
    """
    out = np.zeros((len(texts), wv.vector_size), dtype=np.float32)
    for i, t in enumerate(texts):
        words = [w for w in t.split() if w in wv.key_to_index]
        if not words:
            continue
        vecs = wv[words]
        if idf is None:
            out[i] = vecs.mean(axis=0)
        else:
            w = np.array([idf.get(x, 1.0) for x in words], dtype=np.float32)
            out[i] = (vecs * w[:, None]).sum(axis=0) / w.sum()
    return out


def embedding_summary(wv, sentences, texts):
    """Training corpus size, vocabulary and coverage for each named set."""
    vocab = set(wv.key_to_index)
    rows = [{"set": "embedding corpus", "reviews": len(sentences),
             "tokens": sum(map(len, sentences)), "vocabulary": len(vocab)}]
    for name, tx in texts.items():
        toks = [w for t in tx for w in t.split() if w != TITLE_MASK]
        known = [t for t in tx if any(w in vocab for w in t.split())]
        rows.append({"set": name, "reviews": len(tx), "tokens": len(toks),
                     "token coverage": round(sum(w in vocab for w in toks) / max(len(toks), 1), 3),
                     "reviews with no known word": len(tx) - len(known)})
    return pd.DataFrame(rows).convert_dtypes()


def neighbours(wv, words, n=6):
    """Nearest words by cosine similarity, as a quick check of embedding quality."""
    rows = {w: [f"{x} ({s:.2f})" for x, s in wv.most_similar(w, topn=n)]
            for w in words if w in wv.key_to_index}
    return pd.DataFrame(rows).T.rename(columns=lambda i: f"#{i + 1}")
