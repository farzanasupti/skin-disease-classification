#!/usr/bin/env python
"""Does adding a foundation-model probe to the CNN ensemble help on the held-out test set?

    python scripts/hybrid_ensemble.py --out-dir outputs --images images.csv \
        --features DINOv2=features_dinov2.npz BiomedCLIP=features_biomedclip.npz --results-dir outputs_hybrid

For each frozen feature space, a linear probe (multinomial logistic regression,
balanced class weights) is fitted once per development fold, on the same
training folds as the main experiment's fold models, with C chosen by log-loss
on that fold's validation originals. Its five test predictions are averaged,
like an architecture's fold models. The hybrid is fixed in advance: the mean of
the main experiment's three-model ensemble and the probe, weighted 1:1. Nothing
here is tuned on the test set. Every metric counts the test originals only,
with group-bootstrap 95% CIs (2,000 resamples, seed 0) as in analyze.py, and an
exact McNemar test of each probe and hybrid against the ensemble.
Writes hybrid.csv and hybrid_probs.npz.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from analyze import load_runs  # noqa: E402
from probe_inflation import align  # noqa: E402
from skinclf import metrics as M  # noqa: E402
from skinclf import stats as S  # noqa: E402

C_GRID = [10.0 ** k for k in range(-2, 5)]


def fit_probe(X, y, tr, va, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    best = None
    for c in C_GRID:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=seed).fit(X[tr], y[tr])
        loss = log_loss(y[va], clf.predict_proba(X[va]), labels=np.arange(len(np.unique(y))))
        if best is None or loss < best[0]:
            best = (loss, c, clf)
    return best[1], best[2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out-dir", required=True, help="main experiment outputs (splits.csv, runs/)")
    p.add_argument("--images", required=True)
    p.add_argument("--features", nargs="+", required=True, help="Name=path.npz")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--ensemble-size", type=int, default=3)
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args()

    with open(os.path.join(args.out_dir, "config.json")) as f:
        n_folds = json.load(f)["n_folds"]
    with open(os.path.join(args.out_dir, "classes.json")) as f:
        classes = json.load(f)
    split = pd.read_csv(os.path.join(args.out_dir, "splits.csv"))
    y = split["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups, fold = split["group"].to_numpy(), split["fold"].to_numpy()
    original = split["original"].astype(bool).to_numpy()

    runs = load_runs(args.out_dir, n_folds)
    runs = {m: r for m, r in runs.items() if len(r) == n_folds}
    test_all = next(iter(runs.values()))[0]["test_idx"]
    keep = original[test_all]
    test_idx = test_all[keep]
    y_test, g_test = y[test_idx], groups[test_idx]

    # The main experiment's ensemble: top architectures by mean validation macro-F1 on originals.
    cv = {}
    for m, per_fold in runs.items():
        f1 = []
        for r in per_fold.values():
            k = original[r["val_idx"]]
            f1.append(M.classification_metrics(y[r["val_idx"][k]], r["val_probs"][k])["f1_macro"])
        cv[m] = float(np.mean(f1))
    members = sorted(cv, key=cv.get, reverse=True)[: args.ensemble_size]
    det = {m: np.mean([r["test_probs"][keep].astype(np.float64) for r in per_fold.values()], 0)
           for m, per_fold in runs.items()}
    preds = {"Ensemble": np.mean([det[m] / det[m].sum(1, keepdims=True) for m in members], 0)}

    chosen_c = {}
    for spec in args.features:
        name, path = spec.split("=", 1)
        X = align(path, args.images, split["file"]).astype(np.float64)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        fold_probs = []
        for k in range(n_folds):
            va_all = runs[members[0]][k]["val_idx"]
            tr = np.nonzero((fold != -1) & ~np.isin(np.arange(len(y)), va_all))[0]
            va = va_all[original[va_all]]
            c, clf = fit_probe(X, y, tr, va)
            chosen_c.setdefault(name, []).append(c)
            fold_probs.append(clf.predict_proba(X[test_idx]))
        preds[f"{name} probe"] = np.mean(fold_probs, 0)
        preds[f"Ensemble + {name} probe"] = (preds["Ensemble"] + preds[f"{name} probe"]) / 2

    rows = []
    ens_ok = preds["Ensemble"].argmax(1) == y_test
    for name, pr in preds.items():
        met = M.classification_metrics(y_test, pr)
        ci = M.group_bootstrap_ci(y_test, pr, g_test, metric_names=("accuracy", "f1_macro"),
                                  n_boot=args.n_boot, seed=0)
        ok = pr.argmax(1) == y_test
        b, c, pval = S.mcnemar_exact(ok, ens_ok)
        rows.append({"model": name, "n_correct": int(ok.sum()), "n_test": int(len(ok)),
                     "accuracy": met["accuracy"], "accuracy_lo": ci["accuracy"][0], "accuracy_hi": ci["accuracy"][1],
                     "f1_macro": met["f1_macro"], "f1_macro_lo": ci["f1_macro"][0], "f1_macro_hi": ci["f1_macro"][1],
                     "nll": float(-np.mean(np.log(np.clip(pr[np.arange(len(y_test)), y_test], 1e-12, None)))),
                     "brier": M.brier(y_test, pr), "ece": M.ece(y_test, pr),
                     "vs_ensemble_only_this_right": b, "vs_ensemble_only_ensemble_right": c,
                     "vs_ensemble_mcnemar_p": pval})
    os.makedirs(args.results_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.results_dir, "hybrid.csv"), index=False)
    np.savez_compressed(os.path.join(args.results_dir, "hybrid_probs.npz"), test_idx=test_idx,
                        **{k.replace(" ", "_").replace("+", "and"): v for k, v in preds.items()})
    print("ensemble members:", members, "| probe C per fold:", chosen_c)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
