"""Shared evaluation and the sentiment models.

Label convention: 1 = Not Recommended (the minority class), 0 = Recommended.
Scores are oriented so that higher means more likely Not Recommended.
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             confusion_matrix)


# Evaluation

def metrics(y_true, y_pred, score=None):
    """Classification metrics with Not Recommended (1) as the class of interest."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced acc": balanced_accuracy_score(y_true, y_pred),
        "macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "F1 (not rec)": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "precision (not rec)": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall (not rec)": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    }
    if score is not None and len(np.unique(y_true)) == 2:
        out["ROC-AUC"] = roc_auc_score(y_true, score)
    return out


def evaluate(model_name, results):
    """results: {set name: (y_true, y_pred, score)} -> one row per set."""
    rows = [{"model": model_name, "set": name, **metrics(*r)} for name, r in results.items()]
    return pd.DataFrame(rows).round(3)


def by_group(df, y_pred, score, col):
    """Metrics within each value of a column (e.g. band, genre, game)."""
    rows = []
    for value, idx in df.groupby(col).indices.items():
        m = metrics(df["label"].values[idx], np.asarray(y_pred)[idx], np.asarray(score)[idx])
        rows.append({col: value, **m})
    return pd.DataFrame(rows).round(3)


def confusion(y_true, y_pred):
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=[0, 1]),
                        index=["true: recommended", "true: not rec"],
                        columns=["pred: recommended", "pred: not rec"])


def best_threshold(y_true, score, grid=None):
    """Threshold on the score that maximises macro-F1 (fitted on training data only)."""
    grid = np.unique(np.quantile(score, np.linspace(0.02, 0.98, 97))) if grid is None else grid
    f1s = [f1_score(y_true, (score >= t).astype(int), average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def save_predictions(cfg, model_name, frames):
    """Store per-review predictions for later comparison: {set: (df, y_pred, score)}."""
    folder = cfg.processed_dir / "predictions"
    folder.mkdir(exist_ok=True)
    out = pd.concat([
        pd.DataFrame({"review_key": df["review_key"].values, "appid": df["appid"].values,
                      "set": name, "label": df["label"].values,
                      "pred": np.asarray(pred).astype(int), "score": np.asarray(score)})
        for name, (df, pred, score) in frames.items()
    ], ignore_index=True)
    out.to_csv(folder / f"{model_name}.csv", index=False)
    return out


# VADER (lexicon and rules, no training)

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def vader_scores(texts, mode="text"):
    """Negated VADER compound score per review, so higher = more negative.

    mode="text": one compound score for the whole review.
    mode="sentences": mean compound of its sentences (less saturation on long reviews).
    """
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    out = np.empty(len(texts))
    for i, t in enumerate(texts):
        t = str(t)
        if mode == "sentences":
            parts = [s for s in SENT_SPLIT.split(t) if s.strip()] or [t]
            out[i] = np.mean([sia.polarity_scores(s)["compound"] for s in parts])
        else:
            out[i] = sia.polarity_scores(t)["compound"]
    return -out


# Grouped cross-validation (folds hold out whole games)

def param_grid(**options):
    """All combinations of the given option lists, as a list of dicts."""
    from itertools import product
    keys = list(options)
    return [dict(zip(keys, values)) for values in product(*options.values())]


def grouped_cv(df, fit_fn, predict_fn, params_list, fold_col="cv_fold"):
    """Score each parameter set on the game-grouped folds of the training data.

    fit_fn(train_df, **params) -> model; predict_fn(model, df) -> (pred, score).
    Returns one row per parameter set with mean and SD of macro-F1 and ROC-AUC;
    the "params" column holds the original dict for refitting the best set.
    """
    rows = []
    for params in params_list:
        f1s, aucs = [], []
        for k in sorted(df[fold_col].unique()):
            tr, va = df[df[fold_col] != k], df[df[fold_col] == k]
            model = fit_fn(tr, **params)
            pred, score = predict_fn(model, va)
            m = metrics(va["label"].values, pred, score)
            f1s.append(m["macro F1"])
            aucs.append(m.get("ROC-AUC", np.nan))
        rows.append({**{k: str(v) for k, v in params.items()},
                     "macro F1 mean": np.mean(f1s), "macro F1 sd": np.std(f1s),
                     "ROC-AUC mean": np.nanmean(aucs), "folds": len(f1s), "params": params})
    return (pd.DataFrame(rows).sort_values("macro F1 mean", ascending=False, ignore_index=True)
              .round(3))


# TF-IDF + logistic regression

def fit_tfidf_lr(df, C=1.0, ngram_range=(1, 2), min_df=2, min_games=1,
                 class_weight="balanced", seed=5851):
    """Fit TF-IDF on the given reviews, then an L2 logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from .features import fit_tfidf
    vec, X = fit_tfidf(df["text_tokens"], groups=df["appid"], min_games=min_games,
                       ngram_range=ngram_range, min_df=min_df, max_df=0.9)
    clf = LogisticRegression(C=C, class_weight=class_weight, solver="liblinear",
                             max_iter=2000, random_state=seed)
    clf.fit(X, df["label"].values)
    return vec, clf


def predict_tfidf_lr(model, df, threshold=0.5):
    vec, clf = model
    score = clf.predict_proba(vec.transform(df["text_tokens"]))[:, 1]
    return (score >= threshold).astype(int), score


def top_coefficients(model, n=20):
    """Strongest terms for each class from the logistic regression weights."""
    vec, clf = model
    terms, w = vec.get_feature_names_out(), clf.coef_[0]
    order = np.argsort(w)
    return pd.DataFrame({
        "not recommended": terms[order[::-1][:n]], "weight (neg)": w[order[::-1][:n]].round(3),
        "recommended": terms[order[:n]], "weight (pos)": w[order[:n]].round(3),
    })


# Word2Vec + logistic regression

_W2V_CACHE = {}


def fit_w2v_lr(df, by_game, C=1.0, weighting="idf", vector_size=100, window=5,
               epochs=20, seed=5851):
    """Word2Vec trained on unlabelled reviews of the games in df, then logistic regression
    on averaged review vectors.

    by_game: {appid: token lists} from features.sentences_by_game. Embeddings are
    cached per set of games, so each fold trains Word2Vec once.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from .features import train_word2vec, doc_vectors, make_tfidf

    games = tuple(sorted(df["appid"].unique()))
    key = (games, vector_size, window, epochs, seed)
    if key not in _W2V_CACHE:
        sents = [s for a in games for s in by_game.get(a, [])]
        _W2V_CACHE[key] = train_word2vec(sents, vector_size=vector_size, window=window,
                                         epochs=epochs, seed=seed).wv
    wv = _W2V_CACHE[key]

    idf = None
    if weighting == "idf":
        tf = make_tfidf(ngram_range=(1, 1), min_df=1, max_df=1.0).fit(df["text_tokens"])
        idf = dict(zip(tf.get_feature_names_out(), tf.idf_))
    X = doc_vectors(wv, df["text_tokens"].tolist(), idf)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)
    clf.fit(scaler.transform(X), df["label"].values)
    return wv, idf, scaler, clf


def predict_w2v_lr(model, df, threshold=0.5):
    from .features import doc_vectors
    wv, idf, scaler, clf = model
    X = scaler.transform(doc_vectors(wv, df["text_tokens"].tolist(), idf))
    score = clf.predict_proba(X)[:, 1]
    return (score >= threshold).astype(int), score


# Precomputed embeddings (e.g. frozen DistilBERT) + logistic regression

def fit_embedding_lr(df, emb, C=1.0, seed=5851):
    """emb: DataFrame of vectors indexed by review_key."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = emb.loc[df["review_key"]].values
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)
    clf.fit(scaler.transform(X), df["label"].values)
    return emb, scaler, clf


def predict_embedding_lr(model, df, threshold=0.5):
    emb, scaler, clf = model
    score = clf.predict_proba(scaler.transform(emb.loc[df["review_key"]].values))[:, 1]
    return (score >= threshold).astype(int), score


# Out-of-fold predictions: seen-genre (cv_fold) vs unseen-genre (genre_fold)

def out_of_fold(df, fit_fn, predict_fn, params, fold_col, cache=None):
    """Prediction for every review from a model trained without its fold.

    fold_col="cv_fold": other games, all genres seen in training.
    fold_col="genre_fold": leave-one-genre-out, the review's genre unseen.
    cache: optional folder; each finished fold is saved and reused.
    """
    pred, score = np.zeros(len(df), dtype=int), np.zeros(len(df))
    folds = df[fold_col].values
    for k in sorted(pd.unique(folds)):
        held = folds == k
        path = None if cache is None else cache / f"{fold_col}_{k}.npz"
        if path is not None and path.exists():
            with np.load(path) as f:
                pred[held], score[held] = f["pred"], f["score"]
            continue
        model = fit_fn(df[~held], **params)
        p, s = predict_fn(model, df[held])
        pred[held], score[held] = p, s
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, pred=p, score=s)
    return pred, score


def fit_threshold(df, scores):
    """Threshold model for fixed scores (VADER, zero-shot): cut-off tuned on df only.
    scores: Series indexed by review_key."""
    return scores, best_threshold(df["label"].values, scores.loc[df["review_key"]].values)


def predict_threshold(model, df):
    scores, t = model
    s = scores.loc[df["review_key"]].values
    return (s >= t).astype(int), s


def fit_finetune(df, model_name, epochs=2, seed=5851, **kwargs):
    from .bert import fine_tune
    model, tok, _ = fine_tune(df["text_bert"], df["label"], model_name, epochs=epochs,
                              seed=seed, label=f"fold ({df['appid'].nunique()} games)", **kwargs)
    return model, tok


def predict_finetune(model, df):
    import gc
    from .bert import class_scores
    m, tok = model
    s = class_scores(df["text_bert"], None, model=m, tok=tok, label="held-out")
    del m
    gc.collect()
    return (s >= 0.5).astype(int), s


def genre_shift(df, results):
    """Seen-genre vs unseen-genre performance on the same reviews.

    results: {model name: {"seen": (pred, score), "unseen": (pred, score)}}.
    Returns (overall table, per-genre macro-F1 table).
    """
    from scipy.stats import binomtest
    y = df["label"].values
    overall, per_genre = [], []
    for name, r in results.items():
        (ps, ss), (pu, su) = r["seen"], r["unseen"]
        ms, mu = metrics(y, ps, ss), metrics(y, pu, su)
        b, c = int(((ps == y) & (pu != y)).sum()), int(((ps != y) & (pu == y)).sum())
        overall.append({"model": name, "macro F1 seen": ms["macro F1"], "macro F1 unseen": mu["macro F1"],
                        "change": mu["macro F1"] - ms["macro F1"],
                        "AUC seen": ms["ROC-AUC"], "AUC unseen": mu["ROC-AUC"],
                        "only seen right": b, "only unseen right": c,
                        "McNemar p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0})
        for g, idx in df.groupby("genre").indices.items():
            per_genre.append({"model": name, "genre": g,
                              "seen": metrics(y[idx], ps[idx])["macro F1"],
                              "unseen": metrics(y[idx], pu[idx])["macro F1"]})
    pg = pd.DataFrame(per_genre)
    pg["change"] = pg["unseen"] - pg["seen"]
    table = pg.pivot(index="model", columns="genre", values="change").reindex(list(results))
    return pd.DataFrame(overall).round(3), table.round(3)
