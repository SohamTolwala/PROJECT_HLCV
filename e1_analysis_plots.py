"""
Reusable analysis layer for the failure-prediction experiments.

Import in the notebook:
    from e1_analysis_plots import *
    sig = compute_signals("e1_cache", layer=30)
    plot_roc_pr(sig)
    plot_score_separation(sig)
    plot_accuracy_coverage(sig)

Every figure compares the activation PROBE against the SOFTMAX baseline on the
held-out TEST split. The probe is re-fit here (CPU, seconds) so we have its
per-sample failure scores, which the saved JSON doesn't keep.

Reuse for later experiments (E3 OOD, E4 corruption, frozen-vs-finetuned):
call compute_signals on a different cache prefix and pass to the same plotters.
"""

import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.format import open_memmap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_curve, roc_auc_score, precision_recall_curve,
                             average_precision_score)

PROBE_C = "#3b6ea5"     # probe — blue
BASE_C = "#c0504d"      # softmax baseline — muted red
GREY = "#888888"


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
        "figure.dpi": 130,
    })


def compute_signals(prefix="e1_cache", layer=30, C=1.0):
    """Refit the probe at `layer`, return all per-test-sample signals."""
    feats = open_memmap(f"{prefix}_features.npy", mode="r")
    meta = np.load(f"{prefix}_meta.npz", allow_pickle=True)
    true, pred, conf, split = (meta["true"], meta["pred"],
                               meta["conf"].astype(float), meta["split"])
    tr, te = (split == "train"), (split == "test")
    y_fail = (pred != true).astype(int)            # 1 = failure

    X = np.asarray(feats[:, layer, :], dtype=np.float32)
    scaler = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=C, class_weight="balanced")
    clf.fit(scaler.transform(X[tr]), y_fail[tr])
    probe_fail = clf.predict_proba(scaler.transform(X[te]))[:, 1]  # P(failure)

    return {
        "layer": layer,
        "y_fail": y_fail[te],                       # 1 = the model was wrong
        "correct": (1 - y_fail[te]),                # 1 = the model was right
        "probe_fail_score": probe_fail,             # higher = more suspicious
        "softmax_fail_score": 1.0 - conf[te],       # higher = more suspicious
        "probe_trust": 1.0 - probe_fail,            # higher = answer it
        "softmax_trust": conf[te],
        "failure_rate": float(y_fail[te].mean()),
        "n_test": int(te.sum()),
    }


def _fpr_at_tpr(fpr, tpr, target=0.95):
    idx = np.searchsorted(tpr, target)
    idx = min(idx, len(fpr) - 1)
    return fpr[idx], tpr[idx]


def plot_roc_pr(sig, save=None):
    """ROC (left) + PR (right), probe vs softmax, on one figure."""
    set_style()
    fig, (axr, axp) = plt.subplots(1, 2, figsize=(11, 4.6))
    y = sig["y_fail"]

    # ---- ROC ----
    for name, score, col in [("Probe", sig["probe_fail_score"], PROBE_C),
                             ("Softmax", sig["softmax_fail_score"], BASE_C)]:
        fpr, tpr, _ = roc_curve(y, score)
        au = roc_auc_score(y, score)
        axr.plot(fpr, tpr, color=col, lw=2, label=f"{name}  (AUROC={au:.3f})")
        if name == "Probe":
            axr.fill_between(fpr, tpr, alpha=0.10, color=col)
            fx, fy = _fpr_at_tpr(fpr, tpr)
            axr.scatter([fx], [fy], color=col, zorder=5, s=45)
            axr.annotate(f"FPR@95%TPR = {fx:.2f}", (fx, fy),
                         textcoords="offset points", xytext=(8, -12), fontsize=9)
    axr.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
    axr.set_xlabel("False positive rate\n(good answers wrongly flagged)")
    axr.set_ylabel("True positive rate\n(failures caught)")
    axr.set_title("ROC — ranking failures above successes")
    axr.legend(frameon=False, loc="lower right")
    axr.set_xlim(0, 1); axr.set_ylim(0, 1.02)

    # ---- PR ----
    for name, score, col in [("Probe", sig["probe_fail_score"], PROBE_C),
                             ("Softmax", sig["softmax_fail_score"], BASE_C)]:
        prec, rec, _ = precision_recall_curve(y, score)
        ap = average_precision_score(y, score)
        axp.plot(rec, prec, color=col, lw=2, label=f"{name}  (AUPR={ap:.3f})")
    axp.axhline(sig["failure_rate"], ls="--", color=GREY, lw=1,
                label=f"No-skill ({sig['failure_rate']:.3f})")
    axp.set_xlabel("Recall (fraction of failures caught)")
    axp.set_ylabel("Precision (flagged that truly failed)")
    axp.set_title("Precision–Recall — flags under an 84% failure rate")
    axp.legend(frameon=False, loc="lower left")
    axp.set_xlim(0, 1); axp.set_ylim(min(sig["failure_rate"] - 0.05, 0.7), 1.01)

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()
    return fig


def plot_score_separation(sig, save=None):
    """Why the probe wins: trust-score distributions split by correctness."""
    set_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    corr = sig["correct"].astype(bool)
    bins = np.linspace(0, 1, 31)
    for ax, trust, title in [(a1, sig["probe_trust"], "Probe trust score"),
                             (a2, sig["softmax_trust"], "Softmax confidence")]:
        ax.hist(trust[corr], bins=bins, color="#4c9f70", alpha=0.7,
                label="Model was right", density=True)
        ax.hist(trust[~corr], bins=bins, color="#c0504d", alpha=0.7,
                label="Model was wrong", density=True)
        ax.set_xlabel(title)
        ax.set_title(title)
        ax.legend(frameon=False)
    a1.set_ylabel("density")
    fig.suptitle("Separation of correct vs. wrong answers by trust score",
                 fontsize=12)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()
    return fig


def plot_probe_defect_confusion(cm, classes, save=None):
    """Row-normalized confusion matrix for the Probe-Defect multiclass task."""
    set_style()
    cm = np.asarray(cm, dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    n = len(classes)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Probe-predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Probe-Defect: true class, read from activations alone")
    for i in range(n):
        for j in range(n):
            if cm_norm[i, j] > 0.03:
                ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center",
                        color="white" if cm_norm[i, j] > 0.5 else "#333", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()
    return fig


def plot_perception_verbalization_split(verb_frac, n_wrong, save=None,
                                         per_class=None):
    """Single summary bar, optionally with a per-true-class breakdown."""
    set_style()
    if per_class is None:
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.barh([0], [verb_frac], color=PROBE_C, height=0.5,
                label="Verbalization failure\n(correct class recoverable)")
        ax.barh([0], [1 - verb_frac], left=[verb_frac], color=BASE_C, height=0.5,
                label="Perception failure\n(correct class absent)")
        ax.set_yticks([]); ax.set_xlim(0, 1)
        ax.set_xlabel(f"Fraction of {n_wrong} model errors")
        ax.set_title("Where do the model's errors come from?")
        ax.legend(frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, -0.35), ncol=1)
        ax.text(verb_frac / 2, 0, f"{verb_frac:.1%}", ha="center", va="center",
                color="white", fontweight="bold")
        ax.text(verb_frac + (1 - verb_frac) / 2, 0, f"{1-verb_frac:.1%}",
                ha="center", va="center", color="white", fontweight="bold")
    else:
        classes = list(per_class.keys())
        fracs = [per_class[c]["verb_frac"] for c in classes]
        ns = [per_class[c]["n_wrong"] for c in classes]
        order = np.argsort(fracs)[::-1]
        classes = [classes[i] for i in order]
        fracs = [fracs[i] for i in order]
        ns = [ns[i] for i in order]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        y = np.arange(len(classes))
        ax.barh(y, fracs, color=PROBE_C,
                label="Verbalization failure (correct class recoverable)")
        ax.barh(y, [1 - f for f in fracs], left=fracs, color=BASE_C,
                label="Perception failure (correct class absent)")
        ax.set_yticks(y); ax.set_yticklabels(classes)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Fraction of that class's wrong answers")
        ax.set_title("Perception vs. verbalization failure, by true defect class")
        for yi, n in zip(y, ns):
            ax.text(1.01, yi, f"n={n}", va="center", fontsize=8, color="#555")
        ax.legend(frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), ncol=1)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()
    return fig
    order = np.argsort(-trust)                      # most-trusted first
    c = correct[order]
    n = np.arange(1, len(c) + 1)
    cov = n / len(c)
    acc = np.cumsum(c) / n
    return cov, acc


def plot_accuracy_coverage(sig, save=None):
    """Practical abstention payoff: accuracy on the answered subset vs coverage."""
    set_style()
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    out = {}
    for name, trust, col in [("Probe", sig["probe_trust"], PROBE_C),
                             ("Softmax", sig["softmax_trust"], BASE_C)]:
        cov, acc = _acc_coverage(trust, sig["correct"])
        _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        aucac = float(_trapz(acc, cov))
        out[name] = aucac
        ax.plot(cov, acc, color=col, lw=2, label=f"{name}  (AUC-AC={aucac:.3f})")
    base_acc = sig["correct"].mean()
    ax.axhline(base_acc, ls="--", color=GREY, lw=1,
               label=f"Answer everything ({base_acc:.3f})")
    ax.set_xlabel("Coverage (fraction of patches answered)")
    ax.set_ylabel("Accuracy on answered patches")
    ax.set_title("Accuracy–coverage: reliability gained by abstaining")
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(0, 1)
    ax.invert_xaxis()                               # left→right = abstain more
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()
    return out