#!/usr/bin/env python
"""How often is a test image's nearest training image a copy of the same photograph?

    python scripts/nn_same_photo.py --main-split outputs/splits.csv --images images.csv \
        --features dinov2=features_dinov2.npz sscd=features_sscd.npz \
        --splits-dir outputs_inflation/splits outputs_leakage/splits \
        --runs-dir outputs_inflation/runs outputs_leakage/cnn/runs --out-dir outputs_nn

Direct evidence for the leakage mechanism. For every split CSV (columns file,
part; from run_inflation.py or make_leakage_splits.py) and every frozen feature
space, each internal-test image (and each original photograph of the unseen
set) gets its nearest training image by cosine similarity. Reported per split:

  nn_same_photo         share of internal-test images whose nearest training
                        image comes from the same source photograph
  knn1_acc              accuracy of a 1-nearest-neighbour classifier
  knn1_acc_unseen       the same on the unseen photographs

and, for every run in --runs-dir trained on that split (predictions.npz from
run_inflation.py or probe_inflation.py), the model's internal-test accuracy on
images whose nearest training image is a same-photo copy vs. one that is not.
Writes nn_splits.csv, nn_models.csv and a summary over seeds (nn_summary.csv).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from probe_inflation import align  # noqa: E402


def nearest(X: np.ndarray, query: np.ndarray, ref: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Index (into ``ref``) of each query row's most cosine-similar reference row."""
    out = np.empty(len(query), dtype=np.int64)
    R = X[ref]
    for i in range(0, len(query), chunk):
        out[i:i + chunk] = ref[np.argmax(X[query[i:i + chunk]] @ R.T, axis=1)]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--main-split", required=True)
    p.add_argument("--images", required=True, help="images.csv giving the feature rows' paths")
    p.add_argument("--features", nargs="+", required=True, help="name=path.npz")
    p.add_argument("--splits-dir", nargs="+", required=True)
    p.add_argument("--runs-dir", nargs="*", default=[])
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    main_split = pd.read_csv(args.main_split)
    files = main_split["file"]
    classes = sorted(main_split["label"].unique())
    y = main_split["label"].map({c: k for k, c in enumerate(classes)}).to_numpy()
    photo = main_split["group"].to_numpy()
    original = main_split["original"].astype(bool).to_numpy()
    feats = {}
    for spec in args.features:
        name, path = spec.split("=", 1)
        X = align(path, args.images, files).astype(np.float32)
        feats[name] = X / np.linalg.norm(X, axis=1, keepdims=True)

    runs = {}  # split name -> [(model, predictions dir)]
    for rd in args.runs_dir:
        for d in sorted(glob.glob(os.path.join(rd, "*_seed*_*"))):
            m = re.match(r"(\w+?_seed\d+)_(.+)$", os.path.basename(d))
            if m and os.path.exists(os.path.join(d, "predictions.npz")):
                runs.setdefault(m.group(1), []).append((m.group(2), d))

    split_rows, model_rows = [], []
    for sd in args.splits_dir:
        for sf in sorted(glob.glob(os.path.join(sd, "*_seed*.csv"))):
            split = os.path.basename(sf)[:-4]
            scheme, seed = re.match(r"(\w+?)_seed(\d+)$", split).groups()
            sp = pd.read_csv(sf)
            if list(sp["file"]) != list(files):
                raise RuntimeError(f"{sf} does not list the images of {args.main_split} in order")
            part = sp["part"].to_numpy()
            tr, te = np.nonzero(part == "train")[0], np.nonzero(part == "test")[0]
            unseen = np.nonzero((part == "unseen") & original)[0]
            for fname, X in feats.items():
                nn_te, nn_un = nearest(X, te, tr), nearest(X, unseen, tr)
                same = photo[nn_te] == photo[te]
                og = original[te]
                split_rows.append({
                    "split": split, "scheme": scheme, "seed": int(seed), "features": fname,
                    "n_test": int(len(te)), "nn_same_photo": float(same.mean()),
                    "nn_same_photo_originals": float(same[og].mean()),
                    "knn1_acc": float((y[nn_te] == y[te]).mean()),
                    "knn1_acc_originals": float((y[nn_te] == y[te])[og].mean()),
                    "knn1_acc_unseen": float((y[nn_un] == y[unseen]).mean()),
                    "unseen_nn_same_photo": float((photo[nn_un] == photo[unseen]).mean()),
                })
                for model, d in runs.get(split, []):
                    with np.load(os.path.join(d, "predictions.npz")) as pr:
                        idx, probs = pr["internal_idx"], pr["internal_probs"]
                    if not np.array_equal(idx, te):
                        raise RuntimeError(f"{d}: predictions do not match the split's test set")
                    hit = probs.argmax(1) == y[te]
                    model_rows.append({
                        "split": split, "scheme": scheme, "seed": int(seed), "features": fname,
                        "model": model, "acc": float(hit.mean()),
                        "acc_nn_same_photo": float(hit[same].mean()) if same.any() else np.nan,
                        "acc_nn_other_photo": float(hit[~same].mean()) if (~same).any() else np.nan,
                        "n_nn_same_photo": int(same.sum()), "n_nn_other_photo": int((~same).sum()),
                    })
    os.makedirs(args.out_dir, exist_ok=True)
    s = pd.DataFrame(split_rows)
    s.to_csv(os.path.join(args.out_dir, "nn_splits.csv"), index=False)
    cols = ["nn_same_photo", "nn_same_photo_originals", "knn1_acc", "knn1_acc_originals",
            "knn1_acc_unseen", "unseen_nn_same_photo"]
    summ = s.groupby(["features", "scheme"])[cols].mean()
    summ.to_csv(os.path.join(args.out_dir, "nn_summary.csv"))
    print(summ.round(3).to_string())
    if model_rows:
        m = pd.DataFrame(model_rows)
        m.to_csv(os.path.join(args.out_dir, "nn_models.csv"), index=False)
        ms = m.groupby(["features", "model", "scheme"])[
            ["acc", "acc_nn_same_photo", "acc_nn_other_photo", "n_nn_same_photo", "n_nn_other_photo"]].mean()
        ms.to_csv(os.path.join(args.out_dir, "nn_models_summary.csv"))
        print(ms.round(3).to_string())


if __name__ == "__main__":
    main()
