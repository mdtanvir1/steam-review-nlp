"""Train/test design, grouped by game so no game appears in both training and test.

main test      6 unseen games: one per popularity band x rating group, all genres
cv folds       5 folds over the training games, grouped by game, label balance kept
genre folds    leave-one-genre-out, for the unseen-genre test
natural test   unused pool reviews of the test games, at Steam's real label ratio
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import clean, preprocess


def game_table(df):
    return df.groupby("appid").agg(game_name=("game_name", "first"), genre=("genre", "first"),
                                   band=("band", "first"), rating_group=("rating_group", "first"),
                                   reviews=("review_key", "size")).reset_index()


def choose_test_games(df, seed=5851, max_tries=5000):
    """One random game per band x rating group (6 games), re-drawn until every genre appears."""
    games = game_table(df)
    rng = np.random.default_rng(seed)
    genres = set(games["genre"])
    for _ in range(max_tries):
        pick = pd.concat([g.sample(1, random_state=int(rng.integers(1e9)))
                          for _, g in games.groupby(["band", "rating_group"])])
        if pick["genre"].nunique() == len(genres):
            return sorted(pick["appid"])
    raise RuntimeError("No test set met the constraints; check the game table.")


def assign_splits(df, test_appids, n_folds=5, seed=5851):
    """Adds split (train/test), cv_fold (0..n-1 for training rows) and genre_fold."""
    out = df.copy()
    out["split"] = np.where(out["appid"].isin(test_appids), "test", "train")
    out["cv_fold"] = -1
    train = out[out["split"] == "train"]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, idx) in enumerate(sgkf.split(train, train["recommended"], groups=train["appid"])):
        out.loc[train.index[idx], "cv_fold"] = fold
    out["genre_fold"] = out["genre"]
    return out


def natural_test_set(pools, used, test_appids, cfg):
    """Unused reviews of the test games from the unfiltered pages, cleaned and preprocessed the same way.

    used: DataFrame or list of DataFrames whose review_key values are excluded
    (the crawled corpus and the cleaned corpus, which includes refills).
    """
    frames = used if isinstance(used, (list, tuple)) else [used]
    used_keys = set().union(*(set(f["review_key"]) for f in frames))
    p = pools[pools["appid"].isin(test_appids) & pools["found_via"].str.contains("all/")
              & pools["recommended"].notna() & ~pools["review_key"].isin(used_keys)]
    p = clean.apply_rules(p.drop_duplicates("review_key"), cfg.min_words)
    p = p[p["exclude_reason"].isna()].drop(columns=["exclude_reason", "review"])
    return preprocess.preprocess(p).assign(split="natural_test")


def split_report(df, natural=None):
    rows = []
    for name, part in [("train", df[df["split"] == "train"]), ("test", df[df["split"] == "test"])] + \
                      ([("natural test", natural)] if natural is not None else []):
        rows.append({"set": name, "games": part["appid"].nunique(), "reviews": len(part),
                     "not recommended": f"{(part['recommended'] == False).mean():.1%}"})
    folds = df[df["split"] == "train"].groupby("cv_fold").agg(games=("appid", "nunique"), reviews=("review_key", "size"),
                                                              not_rec=("recommended", lambda s: f"{(s == False).mean():.0%}"))
    return pd.DataFrame(rows), folds
