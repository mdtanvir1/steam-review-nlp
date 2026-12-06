"""Exploratory data analysis: composition, length, distinctive words, playtime, time, Zipf and Heaps."""
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import fit_heaps, fit_zipf, heaps_curve, zipf_counts
from .preprocess import TITLE_MASK

POS, NEG, GREY = "#2F6FB3", "#C0561C", "#8C96A3"
LABELS = {True: "Recommended", False: "Not recommended"}


def _save(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def composition(df):
    """Reviews per genre x popularity band x label."""
    t = df.pivot_table(index=["genre", "band"], columns="recommended", values="review_key", aggfunc="count", fill_value=0)
    t = t.rename(columns=LABELS).reindex(columns=["Recommended", "Not recommended"])
    t["total"] = t.sum(axis=1)
    t["not recommended share"] = (t["Not recommended"] / t["total"]).round(2)
    return t.reindex(["high", "mid", "low"], level="band")


def plot_composition(df, path=None):
    t = composition(df)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    labels = [f"{g}\n{b}" for g, b in t.index]
    x = np.arange(len(t))
    ax.bar(x, t["Recommended"], color=POS, label="Recommended")
    ax.bar(x, t["Not recommended"], bottom=t["Recommended"], color=NEG, label="Not recommended")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set(ylabel="Reviews", title="Corpus composition by genre and popularity band", ylim=(0, t["total"].max() * 1.15))
    ax.legend(frameon=False, ncol=2, loc="upper center")
    return _save(fig, path)


def log_odds(df, n=15, alpha_scale=0.01):
    """Weighted log-odds ratio with an informative Dirichlet prior (Monroe et al., 2008).
    Positive z = more typical of Recommended, negative z = more typical of Not recommended."""
    pos = Counter(w for t in df.loc[df["recommended"] == True, "text_tokens"] for w in str(t).split() if w != TITLE_MASK)
    neg = Counter(w for t in df.loc[df["recommended"] == False, "text_tokens"] for w in str(t).split() if w != TITLE_MASK)
    prior = pos + neg
    a0 = sum(prior.values()) * alpha_scale
    n_pos, n_neg = sum(pos.values()), sum(neg.values())
    rows = []
    for w, c in prior.items():
        if c < 5:
            continue
        aw = c * alpha_scale
        lp = np.log((pos[w] + aw) / (n_pos + a0 - pos[w] - aw))
        ln = np.log((neg[w] + aw) / (n_neg + a0 - neg[w] - aw))
        var = 1 / (pos[w] + aw) + 1 / (neg[w] + aw)
        rows.append((w, pos[w], neg[w], (lp - ln) / np.sqrt(var)))
    t = pd.DataFrame(rows, columns=["word", "recommended", "not_recommended", "z"]).sort_values("z")
    return pd.concat([t.head(n), t.tail(n)]).reset_index(drop=True)


def plot_log_odds(df, n=15, path=None):
    t = log_odds(df, n)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(t["word"], t["z"], color=[NEG if z < 0 else POS for z in t["z"]])
    ax.axvline(0, color=GREY, linewidth=1)
    ax.set(xlabel="z-score (left: Not recommended, right: Recommended)",
           title="Most distinctive words by label (weighted log-odds)")
    return _save(fig, path)


def plot_length_hours_time(df, path=None):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    data = [df.loc[df["recommended"] == v, "n_tokens"] for v in (True, False)]
    ax[0].boxplot(data, widths=0.5, patch_artist=True, boxprops=dict(facecolor="#DCE6F2"),
                  medianprops=dict(color="#1B2838", linewidth=1.5))
    ax[0].set_xticks([1, 2], ["Recommended", "Not recommended"])
    ax[0].set(yscale="log", ylabel="Tokens per review (log)", title="Review length")

    hrs = [df.loc[df["recommended"] == v, "hours_on_record"].clip(lower=0.1) for v in (True, False)]
    ax[1].boxplot(hrs, widths=0.5, patch_artist=True, boxprops=dict(facecolor="#DCE6F2"),
                  medianprops=dict(color="#1B2838", linewidth=1.5))
    ax[1].axhline(2, color=GREY, linestyle="--", linewidth=1)
    ax[1].text(0.55, 2.3, "2-hour refund window", color=GREY, fontsize=9)
    ax[1].set_xticks([1, 2], ["Recommended", "Not recommended"])
    ax[1].set(yscale="log", ylabel="Hours on record (log)", title="Hours played when reviewed")

    yr = df.assign(year=pd.to_datetime(df["posted_date"]).dt.year)
    t = yr.pivot_table(index="year", columns="recommended", values="review_key", aggfunc="count", fill_value=0)
    ax[2].bar(t.index - 0.2, t.get(True, 0), width=0.4, color=POS, label="Recommended")
    ax[2].bar(t.index + 0.2, t.get(False, 0), width=0.4, color=NEG, label="Not recommended")
    ax[2].set(xlabel="Year posted", ylabel="Reviews", title="Reviews over time")
    ax[2].set_ylim(0, t.values.max() * 1.25)
    ax[2].legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
    return _save(fig, path)


def plot_zipf_heaps(df, path=None):
    texts = df["text_bert"]
    xs, ys = heaps_curve(texts)
    k, beta = fit_heaps(xs, ys)
    freqs = zipf_counts(texts)
    s = fit_zipf(freqs)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(xs, ys, color=POS)
    ax[0].set(xlabel="Tokens seen", ylabel="Distinct words", title=f"Vocabulary growth (Heaps: beta = {beta:.2f})")
    ax[1].loglog(np.arange(1, len(freqs) + 1), freqs, color=NEG)
    ax[1].set(xlabel="Word rank (log)", ylabel="Frequency (log)", title=f"Word frequency (Zipf: s = {s:.2f})")
    return _save(fig, path)


def eda_summary(df):
    """Key numbers for the write-up."""
    by = df.groupby("recommended")
    return pd.DataFrame({
        "measure": ["reviews", "not recommended share", "median tokens: recommended / not",
                    "median hours: recommended / not", "under 2 hours: recommended / not",
                    "posted before listed release year", "refilled from pools"],
        "value": [len(df), f"{(df['recommended'] == False).mean():.1%}",
                  f"{by['n_tokens'].median()[True]:.0f} / {by['n_tokens'].median()[False]:.0f}",
                  f"{by['hours_on_record'].median()[True]:.1f} / {by['hours_on_record'].median()[False]:.1f}",
                  f"{(df.loc[df['recommended'] == True, 'hours_on_record'] < 2).mean():.0%} / "
                  f"{(df.loc[df['recommended'] == False, 'hours_on_record'] < 2).mean():.0%}",
                  int(df["posted_before_release_year"].sum()), int(df["refilled"].sum())]})
