#!/usr/bin/env python
"""
Probe-Defect (Q4) — perception vs. verbalization split.

Reuses the E1 activation cache (no new GPU pass). Trains a multinomial
logistic-regression probe to predict the TRUE defect class directly from
the frozen residual stream, then asks, for every patch the model answered
WRONG:

    did the probe (looking only at activations) get it right?
        yes -> verbalization failure: the correct class was represented
               internally, the model just didn't say it.
        no  -> perception failure: the correct class was never represented.

    python probe_defect.py --prefix e1_cache --layer 30
    python probe_defect.py --prefix e1_cache --sweep   # find probe's own best layer
"""

import argparse
import json

import numpy as np
from numpy.lib.format import open_memmap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def fit_eval(X_tr, y_tr, X_te, y_te, C=1.0):
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=2000, C=C, class_weight="balanced")
    clf.fit(sc.transform(X_tr), y_tr)
    pred = clf.predict(sc.transform(X_te))
    return pred, clf, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="e1_cache")
    ap.add_argument("--layer", type=int, default=30,
                    help="layer to use (default: E1's best layer)")
    ap.add_argument("--sweep", action="store_true",
                    help="find Probe-Defect's own best layer instead of --layer")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--out", default="probe_defect_results.json")
    args = ap.parse_args()

    feats = open_memmap(f"{args.prefix}_features.npy", mode="r")  # (N, L, D)
    meta = np.load(f"{args.prefix}_meta.npz", allow_pickle=True)
    true, pred_model, split = meta["true"], meta["pred"], meta["split"]
    N, L, D = feats.shape
    tr, te = (split == "train"), (split == "test")
    classes = sorted(set(true))
    print(f"[data] N={N} L={L} D={D} | classes={classes}")
    print(f"[data] train={tr.sum()} test={te.sum()}")

    # --- pick layer ---
    if args.sweep:
        print("\n[sweep] Probe-Defect accuracy by layer (multiclass, true label):")
        best_acc, best_layer = -1, None
        for li in range(L):
            X = np.asarray(feats[:, li, :], dtype=np.float32)
            pred, _, _ = fit_eval(X[tr], true[tr], X[te], true[te], C=args.C)
            acc = accuracy_score(true[te], pred)
            tag = "  <-- best" if acc > best_acc else ""
            if acc > best_acc:
                best_acc, best_layer = acc, li
            print(f"  layer {li:2d}: acc={acc:.3f}{tag}")
        layer = best_layer
        print(f"\n[sweep] using layer {layer} (acc={best_acc:.3f}) for the split analysis")
    else:
        layer = args.layer

    # --- train Probe-Defect at the chosen layer ---
    X = np.asarray(feats[:, layer, :], dtype=np.float32)
    pred_probe, clf, sc = fit_eval(X[tr], true[tr], X[te], true[te], C=args.C)
    probe_acc = accuracy_score(true[te], pred_probe)
    probe_f1 = f1_score(true[te], pred_probe, average="macro")
    print(f"\nProbe-Defect @ layer {layer} (test): accuracy={probe_acc:.3f} "
          f"macro-F1={probe_f1:.3f}")
    print(f"(for reference, the VLM's own verbalized accuracy on this same "
          f"test split: {accuracy_score(true[te], pred_model[te]):.3f})")

    cm = confusion_matrix(true[te], pred_probe, labels=classes)
    print("\nProbe-Defect confusion matrix (rows=true, cols=probe-predicted):")
    print("classes:", classes)
    print(cm)

    # --- the centerpiece: perception vs verbalization split, on TEST patches
    #     the model answered wrong ---
    wrong_mask = te & (pred_model != true)
    n_wrong = int(wrong_mask.sum())

    te_idx = np.where(te)[0]
    wrong_in_test = np.isin(te_idx, np.where(wrong_mask)[0])
    n_wrong_test = int(wrong_in_test.sum())
    verbalization_failures = int((pred_probe[wrong_in_test] ==
                                  true[te][wrong_in_test]).sum())
    perception_failures = n_wrong_test - verbalization_failures

    print(f"\n{'='*60}")
    print(f"Perception vs. verbalization split (test, model-wrong patches)")
    print(f"  total wrong (test)      : {n_wrong_test}")
    print(f"  verbalization failures  : {verbalization_failures} "
          f"({verbalization_failures/n_wrong_test:.1%})  "
          f"-- correct class WAS recoverable from activations")
    print(f"  perception failures     : {perception_failures} "
          f"({perception_failures/n_wrong_test:.1%})  "
          f"-- correct class NOT recoverable from activations")
    print(f"{'='*60}")

    # Per-true-class breakdown (for the by-class figure).
    per_class = {}
    true_wrong = true[te][wrong_in_test]
    pred_probe_wrong = pred_probe[wrong_in_test]
    for c in classes:
        cm_mask = (true_wrong == c)
        n_c = int(cm_mask.sum())
        if n_c == 0:
            continue
        verb_c = int((pred_probe_wrong[cm_mask] == c).sum())
        per_class[c] = {"n_wrong": n_c, "verb_frac": verb_c / n_c}

    json.dump({
        "args": vars(args), "layer_used": int(layer),
        "probe_defect_accuracy": float(probe_acc),
        "probe_defect_macro_f1": float(probe_f1),
        "model_verbalized_accuracy_test": float(accuracy_score(true[te], pred_model[te])),
        "n_wrong_test": n_wrong_test,
        "verbalization_failures": verbalization_failures,
        "perception_failures": perception_failures,
        "verbalization_failure_frac": verbalization_failures / n_wrong_test if n_wrong_test else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(), "classes": classes,
    }, open(args.out, "w"), indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()