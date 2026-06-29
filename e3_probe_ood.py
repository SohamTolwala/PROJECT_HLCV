#!/usr/bin/env python
"""
E3/E4 — Probe-OOD and severity-sweep analysis (CPU, no GPU).

Reads the corrupt_caches/ directory written by e3_corrupt_extract.py.

Two analyses:

  E3 — Probe-OOD: can the probe detect from activations alone that the
       input is corrupted (OOD), without seeing any label?
       Binary probe: clean (0) vs corrupted (1) at each severity.

  E4 — Failure-prediction under shift: re-runs Probe-Correct on corrupted
       patches. Does failure-prediction AUROC degrade smoothly with severity,
       or collapse suddenly?

Usage:
    python e3_probe_ood.py --e1_prefix e1_cache --corrupt_dir corrupt_caches
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.format import open_memmap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

CORRUPTIONS  = ["blur", "noise", "brightness", "warp"]
SEVERITIES   = [1, 2, 3, 4, 5]
COLORS       = {"blur": "#3b6ea5", "noise": "#c0504d",
                "brightness": "#4c9f70", "warp": "#e07b39"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444444", "figure.dpi": 130,
})


def fit_binary_probe(X_tr, y_tr, X_te, C=1.0):
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=2000, C=C, class_weight="balanced")
    clf.fit(sc.transform(X_tr), y_tr)
    return clf.predict_proba(sc.transform(X_te))[:, 1]


def load_condition(corrupt_dir, corruption, severity, layer):
    tag  = f"{corruption}_s{severity}"
    feat = open_memmap(os.path.join(corrupt_dir, f"{tag}_features.npy"), mode="r")
    meta = np.load(os.path.join(corrupt_dir, f"{tag}_meta.npz"),
                   allow_pickle=True)
    X = np.asarray(feat[:, layer, :], dtype=np.float32)
    return X, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1_prefix",    default="output/e1_cache")
    ap.add_argument("--corrupt_dir",  default="output/corrupt_caches")
    ap.add_argument("--layer",        type=int, default=30)
    ap.add_argument("--C",            type=float, default=1.0)
    ap.add_argument("--out_dir",      default="output")
    ap.add_argument("--results_json", default="output/e3_e4_results.json")
    args = ap.parse_args()

    # Load clean test-split activations from E1.
    clean_feat = open_memmap(f"{args.e1_prefix}_features.npy", mode="r")
    clean_meta = np.load(f"{args.e1_prefix}_meta.npz", allow_pickle=True)
    te_mask = (clean_meta["split"] == "test")
    X_clean = np.asarray(clean_feat[te_mask, args.layer, :], dtype=np.float32)
    conf_clean = clean_meta["conf"][te_mask].astype(float)
    correct_clean = (clean_meta["pred"][te_mask] ==
                     clean_meta["true"][te_mask]).astype(int)

    results = {"layer": args.layer, "e3_ood": {}, "e4_shift": {}}

    # ── E3: Probe-OOD ────────────────────────────────────────────────────────
    # For each (corruption, severity): train probe to separate clean vs
    # corrupted activations. No labels needed — pure distribution detection.
    print("\n[E3] Probe-OOD — detecting distribution shift from activations")
    for corruption in CORRUPTIONS:
        results["e3_ood"][corruption] = {}
        for severity in SEVERITIES:
            path = os.path.join(args.corrupt_dir,
                                f"{corruption}_s{severity}_meta.npz")
            if not os.path.exists(path):
                print(f"  [skip] {corruption} s{severity} not found")
                continue
            X_c, _ = load_condition(args.corrupt_dir, corruption,
                                    severity, args.layer)
            N = min(len(X_clean), len(X_c))
            X_all = np.vstack([X_clean[:N], X_c[:N]])
            y_all = np.array([0]*N + [1]*N)
            # Split 70/30 within this probe-OOD dataset.
            idx = np.random.permutation(len(X_all))
            cut = int(0.7 * len(idx))
            tr, te = idx[:cut], idx[cut:]
            score = fit_binary_probe(X_all[tr], y_all[tr],
                                     X_all[te], C=args.C)
            auroc = float(roc_auc_score(y_all[te], score))
            results["e3_ood"][corruption][severity] = auroc
            print(f"  {corruption:12s} s{severity}: OOD-AUROC={auroc:.3f}")

    # ── E4: Failure prediction under shift ───────────────────────────────────
    # Probe-Correct trained on CLEAN train split, evaluated on corrupted test.
    print("\n[E4] Failure prediction under shift")
    clean_tr_feat = open_memmap(f"{args.e1_prefix}_features.npy", mode="r")
    tr_mask = (clean_meta["split"] == "train")
    X_tr = np.asarray(clean_tr_feat[tr_mask, args.layer, :], dtype=np.float32)
    y_tr_fail = (clean_meta["pred"][tr_mask] !=
                 clean_meta["true"][tr_mask]).astype(int)
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=2000, C=args.C, class_weight="balanced")
    clf.fit(sc.transform(X_tr), y_tr_fail)

    # Baseline: clean test auroc (already known from E1, but recompute here).
    clean_fail = (1 - correct_clean)
    clean_probe_score = clf.predict_proba(sc.transform(X_clean))[:, 1]
    clean_auroc_probe  = float(roc_auc_score(clean_fail, clean_probe_score))
    clean_auroc_softmax = float(roc_auc_score(clean_fail, 1-conf_clean))
    print(f"  clean baseline: probe={clean_auroc_probe:.3f} "
          f"softmax={clean_auroc_softmax:.3f}")
    results["e4_shift"]["clean"] = {"probe": clean_auroc_probe,
                                    "softmax": clean_auroc_softmax}

    for corruption in CORRUPTIONS:
        results["e4_shift"][corruption] = {}
        for severity in SEVERITIES:
            path = os.path.join(args.corrupt_dir,
                                f"{corruption}_s{severity}_meta.npz")
            if not os.path.exists(path):
                continue
            X_c, meta_c = load_condition(args.corrupt_dir, corruption,
                                         severity, args.layer)
            y_c_fail = (meta_c["pred"] != meta_c["true"]).astype(int)
            if len(np.unique(y_c_fail)) < 2:
                continue
            probe_score = clf.predict_proba(sc.transform(X_c))[:, 1]
            conf_c = meta_c["conf"].astype(float)
            auroc_probe   = float(roc_auc_score(y_c_fail, probe_score))
            auroc_softmax = float(roc_auc_score(y_c_fail, 1-conf_c))
            results["e4_shift"][corruption][severity] = {
                "probe": auroc_probe, "softmax": auroc_softmax,
                "acc": float(meta_c["correct"].mean())}
            print(f"  {corruption:12s} s{severity}: "
                  f"probe={auroc_probe:.3f} softmax={auroc_softmax:.3f} "
                  f"acc={meta_c['correct'].mean():.3f}")

    # ── Figures ──────────────────────────────────────────────────────────────
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # E3: OOD AUROC vs severity per corruption type.
    for corruption in CORRUPTIONS:
        sevs = sorted(results["e3_ood"].get(corruption, {}).keys())
        vals = [results["e3_ood"][corruption][s] for s in sevs]
        if vals:
            a1.plot(sevs, vals, marker="o", ms=5, lw=2,
                    color=COLORS[corruption], label=corruption)
    a1.axhline(0.5, ls="--", color="#888", lw=1, label="Chance")
    a1.set_xlabel("Severity"); a1.set_ylabel("AUROC")
    a1.set_title("E3 — Probe-OOD: detecting corruption\nfrom activations alone")
    a1.legend(frameon=False); a1.set_xlim(0.8, 5.2); a1.set_ylim(0.4, 1.02)

    # E4: failure-prediction AUROC vs severity (probe vs softmax, one line
    # per corruption type; softmax dashed).
    for corruption in CORRUPTIONS:
        sevs = sorted(results["e4_shift"].get(corruption, {}).keys())
        p_vals = [results["e4_shift"][corruption][s]["probe"]  for s in sevs]
        s_vals = [results["e4_shift"][corruption][s]["softmax"] for s in sevs]
        if p_vals:
            a2.plot(sevs, p_vals, marker="o", ms=5, lw=2,
                    color=COLORS[corruption], label=f"{corruption} (probe)")
            a2.plot(sevs, s_vals, marker="o", ms=5, lw=1.5, ls="--",
                    color=COLORS[corruption], alpha=0.55)
    a2.axhline(clean_auroc_probe, ls=":", color="#444", lw=1.2,
               label=f"Clean probe ({clean_auroc_probe:.3f})")
    a2.axhline(clean_auroc_softmax, ls=":", color="#888", lw=1.2,
               label=f"Clean softmax ({clean_auroc_softmax:.3f})")
    a2.set_xlabel("Severity"); a2.set_ylabel("AUROC (failure prediction)")
    a2.set_title("E4 — Failure prediction under shift\n(solid=probe, dashed=softmax)")
    a2.legend(frameon=False, fontsize=9); a2.set_xlim(0.8, 5.2)

    fig.tight_layout()
    out_fig = os.path.join(args.out_dir, "e3_e4_figure.png")
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    fig.savefig(out_fig.replace(".png", ".pdf"), bbox_inches="tight")
    print(f"\nsaved {out_fig}")

    json.dump(results, open(args.results_json, "w"), indent=2)
    print(f"saved {args.results_json}")


if __name__ == "__main__":
    main()