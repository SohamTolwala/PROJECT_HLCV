#!/usr/bin/env python
"""
E1 Phase B — failure-prediction probe (CPU, seconds).

Trains a linear probe (logistic regression) on the cached residual stream to
predict whether the VLM will FAIL on a patch, and compares it to the softmax
confidence baseline. This is the viability gate: if the probe's AUROC clears
the softmax baseline, the residual stream carries a usable failure signal.

    python e1_probe.py --prefix e1_cache --layer -1
    python e1_probe.py --prefix e1_cache --sweep        # all layers (E2 preview)

Positive class = FAILURE (model prediction != ground truth).
"""

import argparse
import json

import numpy as np
from numpy.lib.format import open_memmap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def fpr_at_tpr(y, score, tpr_target=0.95):
    fpr, tpr, _ = roc_curve(y, score)
    idx = np.searchsorted(tpr, tpr_target)
    return float(fpr[min(idx, len(fpr) - 1)])


def metrics(y, score):
    return {"auroc": float(roc_auc_score(y, score)),
            "aupr": float(average_precision_score(y, score)),
            "fpr@95": fpr_at_tpr(y, score)}


def fit_probe(X_tr, y_tr, X_te, C=1.0):
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=2000, C=C, class_weight="balanced")
    clf.fit(sc.transform(X_tr), y_tr)
    return clf.predict_proba(sc.transform(X_te))[:, 1]  # P(failure)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="e1_cache")
    ap.add_argument("--layer", type=int, default=-1,
                    help="layer index into residual stream (-1 = last)")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--sweep", action="store_true", help="evaluate every layer")
    ap.add_argument("--out", default="e1_probe_results.json")
    args = ap.parse_args()

    feats = open_memmap(f"{args.prefix}_features.npy", mode="r")  # (N, L, D)
    meta = np.load(f"{args.prefix}_meta.npz", allow_pickle=True)
    pred, true = meta["pred"], meta["true"]
    conf, split = meta["conf"].astype(float), meta["split"]

    y_fail = (pred != true).astype(int)            # 1 = failure
    tr, te = (split == "train"), (split == "test")
    N, L, D = feats.shape
    print(f"[data] N={N} L={L} D={D} | train={tr.sum()} test={te.sum()} "
          f"| failure rate={y_fail.mean():.3f}")
    if te.sum() == 0 or len(np.unique(y_fail[te])) < 2:
        print("!! test split empty or single-class — check split files.")
        return

    # --- baseline: softmax (high confidence -> predicts success) ---
    base = metrics(y_fail[te], (1.0 - conf)[te])   # failure score = 1 - conf
    print(f"\nsoftmax baseline (test):  AUROC={base['auroc']:.3f}  "
          f"AUPR={base['aupr']:.3f}  FPR@95={base['fpr@95']:.3f}")

    results = {"failure_rate": float(y_fail.mean()), "softmax": base, "probe": {}}

    layers = range(L) if args.sweep else [args.layer % L]
    best = (-1, None)
    for li in layers:
        X = np.asarray(feats[:, li, :], dtype=np.float32)
        p = fit_probe(X[tr], y_fail[tr], X[te], C=args.C)
        m = metrics(y_fail[te], p)
        results["probe"][int(li)] = m
        tag = "  <-- best" if m["auroc"] > best[0] else ""
        if m["auroc"] > best[0]:
            best = (m["auroc"], li)
        if args.sweep:
            print(f"  layer {li:2d}: AUROC={m['auroc']:.3f}  "
                  f"AUPR={m['aupr']:.3f}  FPR@95={m['fpr@95']:.3f}{tag}")
        else:
            print(f"\nprobe layer {li} (test):  AUROC={m['auroc']:.3f}  "
                  f"AUPR={m['aupr']:.3f}  FPR@95={m['fpr@95']:.3f}")

    print(f"\nbest layer = {best[1]}  AUROC = {best[0]:.3f}  "
          f"(softmax baseline {base['auroc']:.3f}, "
          f"delta {best[0]-base['auroc']:+.3f})")
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()