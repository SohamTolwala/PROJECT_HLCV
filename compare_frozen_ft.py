#!/usr/bin/env python
"""
Frozen vs. fine-tuned comparison (proposal §3.1).

Reads the four result JSONs (frozen + fine-tuned, for E1-probe and
Probe-Defect) and produces:
  - a comparison table (printed + saved as markdown)
  - Figure A: the knowledge-expression gap (the centerpiece)
  - Figure B: error composition (verbalization vs perception), frozen vs ft
  - Figure C: Probe-Correct AUROC by layer, frozen vs ft (with caveat)

Usage:
    python compare_frozen_ft.py \
        --frozen_probe  output/e1_probe_results_frozen.json \
        --ft_probe      output/e1_probe_results_ft.json \
        --frozen_defect output/probe_defect_results_frozen.json \
        --ft_defect     output/probe_defect_results_ft.json \
        --out_dir output
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FROZEN_C = "#888888"
FT_C = "#3b6ea5"
SAYS_C = "#c0504d"
KNOWS_C = "#3b6ea5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444444", "figure.dpi": 130,
})


def best_layer(probe_json):
    probe = probe_json["probe"]
    k, v = max(probe.items(), key=lambda kv: kv[1]["auroc"])
    return int(k), v["auroc"]


def load_all(args):
    fp = json.load(open(args.frozen_probe))
    tp = json.load(open(args.ft_probe))
    fd = json.load(open(args.frozen_defect))
    td = json.load(open(args.ft_defect))
    return fp, tp, fd, td


def build_table(fp, tp, fd, td):
    fl, fa = best_layer(fp)
    tl, ta = best_layer(tp)
    rows = [
        ("Model accuracy",                 1 - fp["failure_rate"],          1 - tp["failure_rate"]),
        ("Failure rate",                   fp["failure_rate"],              tp["failure_rate"]),
        ("Probe-Correct AUROC (best layer)", fa,                            ta),
        ("Softmax AUROC",                  fp["softmax"]["auroc"],          tp["softmax"]["auroc"]),
        ("Probe-Defect accuracy",          fd["probe_defect_accuracy"],     td["probe_defect_accuracy"]),
        ("Model verbalized accuracy",      fd["model_verbalized_accuracy_test"], td["model_verbalized_accuracy_test"]),
        ("Knowledge-expression gap",       fd["probe_defect_accuracy"] - fd["model_verbalized_accuracy_test"],
                                           td["probe_defect_accuracy"] - td["model_verbalized_accuracy_test"]),
        ("Verbalization-failure fraction", fd["verbalization_failure_frac"], td["verbalization_failure_frac"]),
        ("Total errors (test)",            fd["n_wrong_test"],              td["n_wrong_test"]),
    ]
    return rows, (fl, tl)


def print_and_save_table(rows, layers, out_dir):
    fl, tl = layers
    lines = ["| Metric | Frozen | Fine-tuned |", "|---|---|---|"]
    print(f"\n{'Metric':<34} {'Frozen':>10} {'Fine-tuned':>12}")
    print("-" * 58)
    for name, f, t in rows:
        if "Total errors" in name:
            fs, ts = f"{int(f)}", f"{int(t)}"
        else:
            fs, ts = f"{f:.3f}", f"{t:.3f}"
        print(f"{name:<34} {fs:>10} {ts:>12}")
        lines.append(f"| {name} | {fs} | {ts} |")
    lines.append(f"\n*(best layer: frozen = {fl}, fine-tuned = {tl})*")
    path = os.path.join(out_dir, "frozen_vs_ft_table.md")
    open(path, "w").write("\n".join(lines))
    print(f"\nsaved {path}")


def fig_knowledge_gap(fd, td, out_dir):
    """Centerpiece: what the model SAYS vs what's DECODABLE, frozen vs ft."""
    says = [fd["model_verbalized_accuracy_test"], td["model_verbalized_accuracy_test"]]
    knows = [fd["probe_defect_accuracy"], td["probe_defect_accuracy"]]
    x = np.arange(2)
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    b1 = ax.bar(x - w/2, says, w, color=SAYS_C, label="Model says (verbalized acc)")
    b2 = ax.bar(x + w/2, knows, w, color=KNOWS_C, label="Decodable from activations (probe)")
    ax.set_xticks(x); ax.set_xticklabels(["Frozen", "Fine-tuned"])
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title("The knowledge–expression gap")
    ax.legend(frameon=False, loc="upper left")
    for i in range(2):
        gap = knows[i] - says[i]
        ax.annotate("", xy=(x[i] + w/2, knows[i]), xytext=(x[i] - w/2, says[i]),
                    arrowprops=dict(arrowstyle="<->", color="#333", lw=1.2))
        ax.text(x[i], max(says[i], knows[i]) + 0.04, f"gap {gap:.2f}",
                ha="center", fontsize=10, fontweight="bold")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                f"{b.get_height():.2f}", ha="center", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ft_knowledge_gap.png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "ft_knowledge_gap.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_error_composition(fd, td, out_dir):
    """Verbalization vs perception fraction, frozen vs fine-tuned (stacked)."""
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    labels = [f"Frozen\n(n={fd['n_wrong_test']} errors)",
              f"Fine-tuned\n(n={td['n_wrong_test']} errors)"]
    verb = [fd["verbalization_failure_frac"], td["verbalization_failure_frac"]]
    perc = [1 - v for v in verb]
    y = np.arange(2)
    ax.barh(y, verb, color=KNOWS_C, label="Verbalization failure (knew it)")
    ax.barh(y, perc, left=verb, color=SAYS_C, label="Perception failure (didn't know it)")
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("Fraction of the model's errors")
    ax.set_title("Error composition flips after fine-tuning")
    for yi, v in zip(y, verb):
        ax.text(v/2, yi, f"{v:.0%}", ha="center", va="center",
                color="white", fontweight="bold", fontsize=9)
        ax.text(v + (1-v)/2, yi, f"{1-v:.0%}", ha="center", va="center",
                color="white", fontweight="bold", fontsize=9)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ft_error_composition.png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "ft_error_composition.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_probe_correct_layers(fp, tp, out_dir):
    """Probe-Correct AUROC by layer, frozen vs ft (with imbalance caveat)."""
    def curve(j):
        layers = sorted(int(k) for k in j["probe"])
        return layers, [j["probe"][str(l)]["auroc"] for l in layers]
    fl, fa = curve(fp)
    tl, ta = curve(tp)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(fl, fa, "-o", ms=3, color=FROZEN_C, label="Frozen probe")
    ax.plot(tl, ta, "-o", ms=3, color=FT_C, label="Fine-tuned probe")
    ax.axhline(fp["softmax"]["auroc"], ls="--", color=FROZEN_C, lw=1,
               label=f"Frozen softmax ({fp['softmax']['auroc']:.2f})")
    ax.axhline(tp["softmax"]["auroc"], ls="--", color=FT_C, lw=1,
               label=f"Fine-tuned softmax ({tp['softmax']['auroc']:.2f})")
    ax.set_xlabel("Layer"); ax.set_ylabel("AUROC (failure prediction)")
    ax.set_title("Probe-Correct by layer: frozen vs fine-tuned\n"
                 f"(fine-tuned failure rate only {tp['failure_rate']:.1%} — "
                 "few positives, AUROC noisy)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ft_probe_correct_layers.png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "ft_probe_correct_layers.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen_probe",  default="output/e1_probe_results_frozen.json")
    ap.add_argument("--ft_probe",      default="output/e1_probe_results_ft.json")
    ap.add_argument("--frozen_defect", default="output/probe_defect_results_frozen.json")
    ap.add_argument("--ft_defect",     default="output/probe_defect_results_ft.json")
    ap.add_argument("--out_dir",       default="output")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fp, tp, fd, td = load_all(args)
    rows, layers = build_table(fp, tp, fd, td)
    print_and_save_table(rows, layers, args.out_dir)
    fig_knowledge_gap(fd, td, args.out_dir)
    fig_error_composition(fd, td, args.out_dir)
    fig_probe_correct_layers(fp, tp, args.out_dir)
    print(f"\nsaved 3 figures (ft_knowledge_gap, ft_error_composition, "
          f"ft_probe_correct_layers) to {args.out_dir}/")


if __name__ == "__main__":
    main()