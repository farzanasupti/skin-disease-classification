#!/usr/bin/env python
"""Cross-validation rescored without photographs split across development folds.

    python scripts/cv_without_duplicate.py --outputs outputs --out cv_without_duplicate.csv

The main split keeps every filename family together, but one pair of originals
that are the same photograph under two names (scripts/same_photo_originals.csv)
was not merged by the hash rule and landed in two development folds. This script
finds every such photograph (filename families + the known same-photo pairs) and
recomputes each model's per-fold validation accuracy and macro-F1 without its
images, next to the published numbers. The held-out test set is not affected.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(__file__))
from threshold_sensitivity import true_photos  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from skinclf.data import augmentation_families, source_stem  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--outputs", required=True, help="outputs/ of the main experiment (splits.csv, runs/)")
    p.add_argument("--out", required=True)
    p.add_argument("--same-photo", default=os.path.join(os.path.dirname(__file__), "same_photo_originals.csv"))
    args = p.parse_args()

    sp = pd.read_csv(os.path.join(args.outputs, "splits.csv"))
    classes = sorted(sp["label"].unique())
    y = sp["label"].map({c: k for k, c in enumerate(classes)}).to_numpy()
    names = [os.path.basename(f) for f in sp["file"]]
    family, _ = augmentation_families([source_stem(n) for n in names], list(sp["label"]))
    photo = true_photos(list(family), names, pd.read_csv(args.same_photo))
    fold = sp["fold"].to_numpy()
    dev = fold != -1
    split_photos = [q for q in np.unique(photo[dev]) if len(np.unique(fold[dev & (photo == q)])) > 1]
    drop = np.isin(photo, split_photos)
    print(f"photographs in more than one development fold: {len(split_photos)} "
          f"({int(drop.sum())} images; folds {sorted(set(fold[drop]))})")

    rows = []
    for d in sorted(glob.glob(os.path.join(args.outputs, "runs", "*_fold*"))):
        model, k = os.path.basename(d).rsplit("_fold", 1)
        with np.load(os.path.join(d, "predictions.npz")) as pr:
            idx, probs = pr["val_idx"], pr["val_probs"]
        keep = ~drop[idx]
        pred = probs.argmax(1)
        for tag, m in (("published", np.ones_like(keep)), ("without", keep)):
            rows.append({"model": model, "fold": int(k), "version": tag, "n": int(m.sum()),
                         "accuracy": float((pred[m] == y[idx][m]).mean()),
                         "f1_macro": float(f1_score(y[idx][m], pred[m], average="macro"))})
    df = pd.DataFrame(rows)
    summ = df.groupby(["model", "version"])[["accuracy", "f1_macro"]].mean().unstack("version")
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["f1_change"] = summ["f1_macro_without"] - summ["f1_macro_published"]
    summ["acc_change"] = summ["accuracy_without"] - summ["accuracy_published"]
    summ = summ.sort_values("f1_macro_published", ascending=False)
    summ.to_csv(args.out)
    print((100 * summ).round(2).to_string())
    print("rank order unchanged:", list(summ.index) == list(summ.sort_values("f1_macro_without", ascending=False).index))


if __name__ == "__main__":
    main()
