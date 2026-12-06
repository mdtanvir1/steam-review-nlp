"""Choose the games from the sampling frame with a documented, repeatable rule.

1. One genre per game: a game listed under several genres is assigned to one of them at random,
   so the genre strata do not overlap.
2. Within each genre x popularity band, candidates are split into k equal rating groups
   (k = games_per_band, by % positive) and ordered at random inside each group.
   pick_rank 1 is the chosen game; 2, 3, ... are replacements if a game fails later.
"""
import pandas as pd

from .discovery import eligible_games


def rank_candidates(frame, cfg):
    """Every eligible game with its stratum (genre, band, rating_group) and pick_rank."""
    elig = eligible_games(frame, cfg)
    elig = elig[elig["band"].isin(cfg.bands_to_use) & elig["pct_positive"].notna()]
    # 1. random single genre for games listed under several genres
    elig = elig.sample(frac=1, random_state=cfg.random_seed).drop_duplicates("appid")
    parts = []
    for (genre, band), pool in elig.groupby(["genre", "band"], sort=False):
        pool = pool.copy()
        k = min(cfg.games_per_band, len(pool))
        if k <= 1:
            pool["rating_group"] = 1
        else:   # 2. equal-sized rating groups, 1 = lowest % positive
            pool["rating_group"] = pd.qcut(pool["pct_positive"].rank(method="first"), k, labels=range(1, k + 1)).astype(int)
        pool = pool.sample(frac=1, random_state=cfg.random_seed)
        pool["pick_rank"] = pool.groupby("rating_group").cumcount() + 1
        parts.append(pool)
    ranked = pd.concat(parts, ignore_index=True)
    return ranked.sort_values(["genre", "band", "rating_group", "pick_rank"]).reset_index(drop=True)


def select_games(ranked):
    """The first choice in every stratum."""
    return ranked[ranked["pick_rank"] == 1].reset_index(drop=True)


def selection_report(ranked, sample, cfg):
    """Stratum sizes and how the chosen games compare with their pools."""
    missing = [(g, b) for g in cfg.genres for b in cfg.bands_to_use
               if ((sample["genre"] == g) & (sample["band"] == b)).sum() < cfg.games_per_band]
    pool = ranked.groupby(["genre", "band"]).agg(candidates=("appid", "size"),
                                                  pool_median_pct=("pct_positive", "median"))
    chosen = sample.groupby(["genre", "band"]).agg(chosen=("appid", "size"),
                                                   chosen_pct=("pct_positive", lambda s: ", ".join(f"{v:.0f}" for v in s)))
    return {"target games": cfg.target_games, "chosen": len(sample),
            "strata short of games": missing, "table": pool.join(chosen)}
