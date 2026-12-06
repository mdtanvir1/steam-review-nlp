"""Model comparison: bootstrap confidence intervals, paired significance tests
and figures, built from the saved per-review predictions.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

MODELS = {
    "vader": "VADER",
    "tfidf_lr": "TF-IDF + LR",
    "w2v_lr": "Word2Vec + LR",
    "bert_frozen_lr": "DistilBERT frozen + LR",
    "bert_zero_shot": "DistilBERT SST-2 zero-shot",
    "bert_ft_base": "DistilBERT fine-tuned (base)",
    "bert_ft_sst2": "DistilBERT fine-tuned (SST-2)",
}


def load_predictions(cfg, models=MODELS):
    """One wide table per set: label plus pred/score columns for every model."""
    folder = cfg.processed_dir / "predictions"
    wide = None
    for key in models:
        p = pd.read_csv(folder / f"{key}.csv")
        p = p.rename(columns={"pred": f"{key}_pred", "score": f"{key}_score"})
        cols = ["review_key", "set", f"{key}_pred", f"{key}_score"]
        wide = p if wide is None else wide.merge(p[cols], on=["review_key", "set"], how="inner",
                                                 validate="one_to_one")
    return wide


def _macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def bootstrap_ci(df, models=MODELS, n_boot=2000, seed=5851, alpha=0.05):
    """Macro-F1 and ROC-AUC with percentile bootstrap intervals (reviews resampled)."""
    rng = np.random.default_rng(seed)
    y = df["label"].values
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    rows = []
    for key, name in models.items():
        pred, score = df[f"{key}_pred"].values, df[f"{key}_score"].values
        f1s = np.array([_macro_f1(y[i], pred[i]) for i in idx])
        aucs = np.array([roc_auc_score(y[i], score[i]) for i in idx if len(np.unique(y[i])) == 2])
        lo, hi = alpha / 2 * 100, (1 - alpha / 2) * 100
        rows.append({"model": name,
                     "macro F1": _macro_f1(y, pred), "F1 low": np.percentile(f1s, lo), "F1 high": np.percentile(f1s, hi),
                     "ROC-AUC": roc_auc_score(y, score), "AUC low": np.percentile(aucs, lo), "AUC high": np.percentile(aucs, hi)})
    return pd.DataFrame(rows).round(3)


def paired_tests(df, reference, models=MODELS, n_boot=2000, seed=5851):
    """Each model against a reference model on the same reviews.

    Paired bootstrap of the macro-F1 difference (reference minus model) and the
    exact McNemar test on the disagreements.
    """
    rng = np.random.default_rng(seed)
    y = df["label"].values
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    ref = df[f"{reference}_pred"].values
    rows = []
    for key, name in models.items():
        if key == reference:
            continue
        other = df[f"{key}_pred"].values
        diffs = np.array([_macro_f1(y[i], ref[i]) - _macro_f1(y[i], other[i]) for i in idx])
        ref_ok, other_ok = ref == y, other == y
        b, c = int((ref_ok & ~other_ok).sum()), int((~ref_ok & other_ok).sum())
        p_mc = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        rows.append({"model": name, "F1 difference": _macro_f1(y, ref) - _macro_f1(y, other),
                     "diff low": np.percentile(diffs, 2.5), "diff high": np.percentile(diffs, 97.5),
                     "only reference right": b, "only model right": c, "McNemar p": p_mc})
    out = pd.DataFrame(rows)
    out["Holm p"] = holm(out["McNemar p"].values)
    out["significant (Holm p<0.05)"] = out["Holm p"] < 0.05
    return out.round(4)


def holm(pvalues):
    """Holm-Bonferroni adjustment for several comparisons against one reference."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def plot_intervals(tables, path=None):
    """Macro-F1 with 95% intervals for each set: {set name: bootstrap_ci table}."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, t) in zip(axes, tables.items()):
        ypos = np.arange(len(t))
        ax.errorbar(t["macro F1"], ypos, xerr=[t["macro F1"] - t["F1 low"], t["F1 high"] - t["macro F1"]],
                    fmt="o", color="#2a6f97", ecolor="#8db3cc", capsize=3)
        ax.set_yticks(ypos, t["model"])
        ax.set_title(f"{name}: macro-F1 (95% bootstrap CI)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].invert_yaxis()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_roc(frames, models=MODELS, path=None):
    """ROC curves per set: {set name: wide prediction table}."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(frames), figsize=(6 * len(frames), 5))
    axes = np.atleast_1d(axes)
    for ax, (name, df) in zip(axes, frames.items()):
        for key, label in models.items():
            fpr, tpr, _ = roc_curve(df["label"], df[f"{key}_score"])
            ax.plot(fpr, tpr, label=f"{label} ({roc_auc_score(df['label'], df[f'{key}_score']):.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
        ax.set(title=f"ROC: {name}", xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
