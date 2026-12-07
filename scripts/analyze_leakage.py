#!/usr/bin/env python
"""Summarise the leakage dose-response (make_leakage_splits.py + probe_inflation.py).

    python scripts/analyze_leakage.py --main-split outputs/splits.csv \
        --splits-dir outputs_leakage/splits --runs-dir outputs_leakage/probe/runs \
        --out-dir outputs_leakage/results

For every run (leak<pct>_seed<k>_<model>) it scores the internal test set as a
whole, its leaked and clean photographs separately (all images and originals
only), and the unseen photographs, using the run's predictions.npz and the
split's `leaked` column. Writes leakage_runs.csv (one row per run),
leakage_summary.csv (mean and SD over seeds per level and model) and
leakage.pdf/.png: (A) the gap between internal-test and unseen accuracy on
originals against the leaked share, each seed a dot; (B) accuracy on leaked vs.
clean originals of the same internal test sets, pooled over the 25-75% levels.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


def score(main_split: pd.DataFrame, split: pd.DataFrame, pred: dict) -> dict:
    classes = sorted(main_split["label"].unique())
    y = main_split["label"].map({c: k for k, c in enumerate(classes)}).to_numpy()
    original = main_split["original"].astype(bool).to_numpy()
    leaked = split["leaked"].astype(bool).to_numpy()
    te, hit = pred["internal_idx"], pred["internal_probs"].argmax(1) == y[pred["internal_idx"]]
    if not np.array_equal(np.sort(te), np.nonzero(split["part"].to_numpy() == "test")[0]):
        raise RuntimeError("predictions do not cover the split's internal test set")
    acc = lambda m: float(hit[m].mean()) if m.any() else float("nan")
    lk, og = leaked[te], original[te]
    unseen = float((pred["unseen_probs"].argmax(1) == y[pred["unseen_idx"]]).mean())
    out = {"acc_internal": acc(np.ones_like(lk)), "acc_internal_originals": acc(og),
           "acc_leaked": acc(lk), "acc_clean": acc(~lk),
           "acc_leaked_originals": acc(lk & og), "acc_clean_originals": acc(~lk & og),
           "acc_unseen": unseen, "n_internal_test": int(len(te)), "n_leaked_images": int(lk.sum())}
    out["gap"] = out["acc_internal"] - unseen
    out["gap_originals"] = out["acc_internal_originals"] - unseen
    return out


METRICS = ("acc_internal", "acc_internal_originals", "acc_leaked", "acc_clean", "acc_leaked_originals",
           "acc_clean_originals", "acc_unseen", "gap", "gap_originals")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--main-split", required=True)
    p.add_argument("--splits-dir", required=True)
    p.add_argument("--runs-dir", nargs="+", required=True, help="runs/ directories (probe or CNN)")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    main_split = pd.read_csv(args.main_split)
    rows = []
    for rd in args.runs_dir:
        for d in sorted(glob.glob(os.path.join(rd, "leak*_seed*_*"))):
            m = re.match(r"leak(\d+)_seed(\d+)_(.+)$", os.path.basename(d))
            if not m or not os.path.exists(os.path.join(d, "predictions.npz")):
                continue
            pct, seed, model = int(m.group(1)), int(m.group(2)), m.group(3)
            split = pd.read_csv(os.path.join(args.splits_dir, f"leak{pct:03d}_seed{seed}.csv"))
            with np.load(os.path.join(d, "predictions.npz")) as pred:
                r = score(main_split, split, dict(pred))
            with open(os.path.join(d, "summary.json")) as fh:
                r["C"] = json.load(fh).get("C")
            rows.append({"model": model, "leak_pct": pct, "seed": seed, **r})
    if not rows:
        raise SystemExit("no runs found")
    runs = pd.DataFrame(rows).sort_values(["model", "leak_pct", "seed"])
    os.makedirs(args.out_dir, exist_ok=True)
    runs.to_csv(os.path.join(args.out_dir, "leakage_runs.csv"), index=False)
    g = runs.groupby(["model", "leak_pct"])[list(METRICS)]
    summary = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).join(
        runs.groupby(["model", "leak_pct"]).size().rename("n_seeds")).reset_index()
    summary.to_csv(os.path.join(args.out_dir, "leakage_summary.csv"), index=False)
    print(summary[["model", "leak_pct", "n_seeds"] + [f"{k}_mean" for k in METRICS]].round(3).to_string(index=False))

    plot(runs, summary, args.out_dir)


# Categorical slots in fixed order (validated palette, see feature_map.py); markers double the encoding.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
LABEL = {"DINOv2probe": "DINOv2 probe", "BiomedCLIPprobe": "BiomedCLIP probe"}


def plot(runs: pd.DataFrame, summary: pd.DataFrame, out_dir: str) -> None:
    """(A) originals gap against the leaked share, seeds as dots; (B) leaked vs clean originals in one test set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [m for m in ("DINOv2probe", "BiomedCLIPprobe", "EfficientNetB0", "ResNet50") if m in set(runs.model)]
    order += sorted(set(runs.model) - set(order))
    # 7.4 in wide with text of 8 pt or more: PLOS allows at most 7.5 in.
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, model in enumerate(order):
        c, mk = SLOTS[i % len(SLOTS)], MARKERS[i % len(MARKERS)]
        r, s = runs[runs.model == model], summary[summary.model == model].sort_values("leak_pct")
        jitter = (i - (len(order) - 1) / 2) * 1.2
        a.scatter(r.leak_pct + jitter, 100 * r.gap_originals, s=12, color=c, marker=mk, alpha=0.35, lw=0)
        a.plot(s.leak_pct + jitter, 100 * s.gap_originals_mean, color=c, marker=mk, ms=6, lw=2,
               mec="white", mew=1, label=LABEL.get(model, model))
        mid = r[(r.leak_pct > 0) & (r.leak_pct < 100)]
        lk, cl = 100 * mid.acc_leaked_originals.mean(), 100 * mid.acc_clean_originals.mean()
        b.plot([cl, lk], [i, i], color=c, lw=2, zorder=1)
        b.scatter([cl], [i], s=46, facecolors="white", edgecolors=c, lw=2, marker=mk, zorder=2)
        b.scatter([lk], [i], s=46, color=c, marker=mk, edgecolors="white", lw=1, zorder=3)
    a.axhline(0, color="#999999", lw=0.8, zorder=0)
    a.set_xticks(sorted(runs.leak_pct.unique()))
    a.set_xlabel("Internal-test photographs with copies in training (%)", fontsize=8)
    a.set_ylabel("Internal-test minus unseen accuracy,\noriginal images (points)", fontsize=8)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    a.set_title("(A) Overstatement grows with leakage", fontsize=9, loc="left")
    b.set_yticks(range(len(order)), [LABEL.get(m, m) for m in order], fontsize=8)
    b.set_ylim(len(order) + 0.2, -0.6)  # an empty row at the bottom holds the legend
    b.set_xlabel("Accuracy on internal-test originals (%)", fontsize=8)
    b.set_title("(B) Same test set, 25-75% leaked", fontsize=9, loc="left")
    b.scatter([], [], s=46, facecolors="white", edgecolors="#555555", lw=2, label="clean photographs")
    b.scatter([], [], s=46, color="#555555", label="leaked photographs")
    b.legend(fontsize=8, frameon=False, loc="lower left")
    for ax in (a, b):
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is b else "y", color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"leakage.{ext}"), dpi=220)

if __name__ == "__main__":
    main()
