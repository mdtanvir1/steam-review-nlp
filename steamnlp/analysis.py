"""Corpus analysis for the pilot and full corpora:
length, filtering, label balance, vocabulary growth (Heaps), word frequency (Zipf), playtime."""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TOKEN = re.compile(r"[a-z']+")
BLUE, ORANGE, GREY = "#2F6FB3", "#B0561C", "#8C96A3"


def tokens(text):
    return TOKEN.findall(str(text).lower())


def heaps_curve(texts):
    """Distinct words seen as tokens accumulate. Returns (tokens_seen, vocabulary) arrays."""
    seen, n, xs, ys = set(), 0, [], []
    for t in texts:
        toks = tokens(t)
        seen.update(toks)
        n += len(toks)
        xs.append(n)
        ys.append(len(seen))
    return np.array(xs), np.array(ys)


def fit_heaps(xs, ys):
    """V = K * N^beta, fitted on log scales. Returns (K, beta)."""
    keep = (xs > 0) & (ys > 0)
    if keep.sum() < 3 or len(set(ys[keep])) < 2:
        return float("nan"), float("nan")              # too little text to fit
    beta, log_k = np.polyfit(np.log(xs[keep]), np.log(ys[keep]), 1)
    return float(np.exp(log_k)), float(beta)


def zipf_counts(texts):
    return np.array(sorted(Counter(t for x in texts for t in tokens(x)).values(), reverse=True))


def fit_zipf(freqs, max_rank=1000):
    """frequency ~ rank^-s on log scales, over the top max_rank words. Returns s."""
    r = np.arange(1, min(len(freqs), max_rank) + 1)
    if len(r) < 3:
        return float("nan")                            # too few distinct words to fit
    slope, _ = np.polyfit(np.log(r), np.log(freqs[: len(r)]), 1)
    return float(-slope)


def corpus_summary(corpus, pools, cfg):
    """Corpus size and composition measures, as a two-column table."""
    corpus_tokens = [tokens(t) for t in corpus["review"]]
    all_tok = [w for ts in corpus_tokens for w in ts]
    counts = Counter(all_tok)
    labelled = pools[pools["recommended"].notna()]
    long_enough = labelled["n_words"] >= cfg.min_words
    unfiltered = pools[pools["found_via"].str.contains("all/")]
    pool_texts = pools.drop_duplicates("review_key")["review"]
    k, beta = fit_heaps(*heaps_curve(pool_texts))
    s = fit_zipf(zipf_counts(pool_texts))
    usable = labelled[long_enough]
    hrs = usable.groupby("recommended")["hours_on_record"].median()
    under2 = usable.assign(u=usable["hours_on_record"] < 2).groupby("recommended")["u"].mean()
    rows = [
        ("Reviews in corpus", len(corpus)),
        ("Games / genres", f"{corpus['appid'].nunique()} / {corpus['genre'].nunique()}"),
        ("Not recommended in corpus", f"{(corpus['recommended'] == False).mean():.0%}"),
        ("Natural not-recommended share (unfiltered pages)", f"{(unfiltered['recommended'] == False).mean():.1%}"),
        ("Words per review: mean / median", f"{corpus['n_words'].mean():.0f} / {corpus['n_words'].median():.0f}"),
        ("Words per review: Recommended / Not (median)",
         f"{corpus.loc[corpus['recommended'] == True, 'n_words'].median():.0f} / "
         f"{corpus.loc[corpus['recommended'] == False, 'n_words'].median():.0f}"),
        ("Tokens / vocabulary (corpus)", f"{len(all_tok):,} / {len(counts):,}"),
        ("Words used once (share of vocabulary)", f"{sum(c == 1 for c in counts.values()) / max(len(counts), 1):.0%}"),
        ("Reviews loaded (pools)", f"{pools['review_key'].nunique():,}"),
        (f"Kept by the {cfg.min_words}-word filter", f"{long_enough.mean():.0%}"),
        ("Heaps' law fit on pools: V = K * N^beta", f"K = {k:.1f}, beta = {beta:.2f}"),
        ("Zipf's law fit on pools (top 1,000 words)", f"s = {s:.2f}"),
        ("Median hours played: Recommended / Not", f"{hrs.get(True, np.nan):.1f} / {hrs.get(False, np.nan):.1f}"),
        ("Under 2 hours played: Recommended / Not", f"{under2.get(True, np.nan):.0%} / {under2.get(False, np.nan):.0%}"),
    ]
    return pd.DataFrame(rows, columns=["measure", "value"])


def pilot_figure(corpus, pools, cfg, path=None):
    """Four panels: length by label, Heaps, Zipf, playtime by label."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    pos, neg = corpus[corpus["recommended"] == True], corpus[corpus["recommended"] == False]

    bins = np.logspace(np.log10(max(cfg.min_words, 1)), np.log10(max(corpus["n_words"].max(), 30)), 20)
    ax[0, 0].hist([pos["n_words"], neg["n_words"]], bins=bins, color=[BLUE, ORANGE],
                  label=["Recommended", "Not recommended"])
    ax[0, 0].set(xscale="log", title="Review length in the corpus", xlabel="Words per review (log scale)", ylabel="Reviews")
    ax[0, 0].legend()

    pool_texts = pools.drop_duplicates("review_key")["review"]
    for texts, colour, name in [(pool_texts, GREY, "all loaded reviews"), (corpus["review"], BLUE, "corpus")]:
        xs, ys = heaps_curve(texts)
        k, b = fit_heaps(xs, ys)
        ax[0, 1].plot(xs, ys, color=colour, label=f"{name} (beta = {b:.2f})")
    ax[0, 1].set(title="Vocabulary growth (Heaps' law)", xlabel="Tokens seen", ylabel="Distinct words")
    ax[0, 1].legend()

    freqs = zipf_counts(pool_texts)
    ax[1, 0].loglog(np.arange(1, len(freqs) + 1), freqs, color=ORANGE)
    ax[1, 0].set(title=f"Word frequency (Zipf's law, s = {fit_zipf(freqs):.2f})",
                 xlabel="Word rank (log)", ylabel="Frequency (log)")

    usable = pools[pools["recommended"].notna() & (pools["n_words"] >= cfg.min_words)]
    data = [usable.loc[usable["recommended"] == v, "hours_on_record"].dropna().clip(lower=0.1) for v in (True, False)]
    box = ax[1, 1].boxplot(data, patch_artist=True, widths=0.5)
    ax[1, 1].set_xticks([1, 2], ["Recommended", "Not recommended"])
    for patch, colour in zip(box["boxes"], [BLUE, ORANGE]):
        patch.set_facecolor(colour)
        patch.set_alpha(0.6)
    ax[1, 1].axhline(2, color=GREY, linestyle="--", linewidth=1)
    ax[1, 1].text(0.55, 2.3, "2-hour refund window", color=GREY, ha="left", fontsize=9)
    ax[1, 1].set(yscale="log", title="Hours played when reviewed (usable pool)", ylabel="Hours on record (log)")

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig
