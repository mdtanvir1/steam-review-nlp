"""Error analysis: where the models fail, by review and game characteristics,
with examples of misclassified reviews.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

SLICES = {
    "band": None,
    "rating_group": None,
    "length": ("n_tokens", [0, 20, 40, 80, np.inf], ["<20 tokens", "20-39", "40-79", "80+"]),
    "playtime": ("hours_on_record", [-np.inf, 2, 10, 50, np.inf], ["<2 h", "2-10 h", "10-50 h", "50+ h"]),
}


def add_slices(df, slices=SLICES):
    """Columns for binned characteristics (length, playtime)."""
    out = df.copy()
    if "band" in out:
        out["band"] = pd.Categorical(out["band"], ["high", "mid", "low"], ordered=True)
    for name, spec in slices.items():
        if spec is not None:
            col, bins, labels = spec
            out[name] = pd.cut(out[col], bins=bins, labels=labels, right=False)
    return out


def by_slice(df, preds, slice_col):
    """Macro-F1 of each model within each slice, with size and negative share.
    preds: {model name: predicted labels aligned with df}."""
    rows = []
    y = df["label"].values
    for value, idx in df.groupby(slice_col, observed=True).indices.items():
        row = {slice_col: value, "reviews": len(idx), "not rec %": round(100 * y[idx].mean(), 1)}
        for name, p in preds.items():
            row[name] = round(f1_score(y[idx], np.asarray(p)[idx], average="macro", zero_division=0), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_slices(tables, path=None):
    """Macro-F1 by slice for each model: {slice name: by_slice table}."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(tables), figsize=(5 * len(tables), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, t) in zip(axes, tables.items()):
        models = [c for c in t.columns if c not in (name, "reviews", "not rec %")]
        x = np.arange(len(t))
        for m in models:
            ax.plot(x, t[m], marker="o", label=m)
        ax.set_xticks(x, [f"{v}\n(n={n})" for v, n in zip(t[name], t["reviews"])], fontsize=8)
        ax.set_title(f"Macro-F1 by {name}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro-F1")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def agreement(df, preds):
    """How many models get each review wrong."""
    y = df["label"].values
    wrong = np.column_stack([np.asarray(p) != y for p in preds.values()])
    out = df[["review_key", "game_name", "label"]].copy()
    out["models wrong"] = wrong.sum(axis=1)
    return out


def examples(df, pred, score, kind="false positive", n=5, width=300):
    """Most confident errors of one model.
    false positive: Recommended review predicted Not Recommended; false negative: the reverse."""
    y, pred, score = df["label"].values, np.asarray(pred), np.asarray(score)
    if kind == "false positive":
        mask, order = (y == 0) & (pred == 1), -score
    else:
        mask, order = (y == 1) & (pred == 0), score
    idx = np.where(mask)[0]
    idx = idx[np.argsort(order[idx])][:n]
    return pd.DataFrame({
        "game": df["game_name"].values[idx],
        "hours": df["hours_on_record"].values[idx],
        "score (not rec)": np.round(score[idx], 3),
        "review": [str(t)[:width] for t in df["text_bert"].values[idx]],
    })
