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
leakage.pdf/.png (internal and unseen accuracy against the leaked share).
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

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for model, s in summary.groupby("model"):
        for metric, style, lab in (("acc_internal_originals", "-o", "internal test"),
                                   ("acc_unseen", "--s", "unseen photographs")):
            ax.errorbar(s.leak_pct, 100 * s[f"{metric}_mean"], yerr=100 * s[f"{metric}_sd"].fillna(0),
                        fmt=style, capsize=2, ms=4, label=f"{model}, {lab}")
    ax.set_xlabel("Internal-test photographs with copies in training (%)")
    ax.set_ylabel("Accuracy on original images (%)")
    ax.set_xticks(sorted(summary.leak_pct.unique()))
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"leakage.{ext}"), dpi=200)


if __name__ == "__main__":
    main()
