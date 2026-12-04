#!/usr/bin/env python
"""How much does the duplicate grouping depend on the perceptual-hash threshold?

    python scripts/threshold_sensitivity.py --data-roots <dataset dir> --out-dir outputs_threshold

The main experiment groups images by filename family and then merges any two
images whose difference hash AND DCT hash are within --hash-threshold bits
(8 by default, under the eight flips/rotations). This script regroups the data
at each threshold in --thresholds (-1 = filenames only, no hash merging), with
and without the filename families, reruns the main experiment's split
(make_splits, same test fraction, folds and seed) and reports:

  n_groups, max_group_size, groups_with_several_classes, hash_links
  same_photo_pairs_merged     of the known same-photograph original pairs
                              (scripts/same_photo_originals.csv)
  test_images_photo_in_dev    share of held-out test images whose source
                              photograph (filename family + known same-photo
                              pairs) also has an image in the development folds
  dev_images_photo_in_other_fold   the same across development folds
  n_test_images, n_test_photos

Writes threshold_sensitivity.csv and a LaTeX table (threshold_sensitivity.tex).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from skinclf.data import build_groups, load_folder_dataset, make_splits  # noqa: E402


def true_photos(families, files, pairs: pd.DataFrame) -> np.ndarray:
    """Photograph id per image: filename family, with the known same-photo originals merged."""
    fam_ids = {f: i for i, f in enumerate(dict.fromkeys(families))}
    parent = list(range(len(fam_ids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    fam_of_file = {os.path.basename(f): fam_ids[fm] for f, fm in zip(files, families)}
    for a, b in zip(pairs.file_a, pairs.file_b):
        if a in fam_of_file and b in fam_of_file:
            parent[find(fam_of_file[a])] = find(fam_of_file[b])
    return np.array([find(fam_ids[fm]) for fm in families])


def cross_share(fold: np.ndarray, photo: np.ndarray, sel: np.ndarray, other) -> float:
    """Share of images in ``sel`` whose photograph also appears in images where other(fold_i, fold_j)."""
    hits = 0
    for i in np.nonzero(sel)[0]:
        same = photo == photo[i]
        hits += bool(np.any(same & other(fold, fold[i])))
    return hits / max(1, int(sel.sum()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-roots", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--thresholds", nargs="+", type=int, default=[-1, 0, 2, 4, 6, 8, 10, 12, 16])
    p.add_argument("--same-photo", default=os.path.join(os.path.dirname(__file__), "same_photo_originals.csv"))
    p.add_argument("--main-split", default=None,
                   help="also score the main experiment's actual splits.csv (its file order may differ "
                        "from the local one, so the regrouped splits above need not reproduce it)")
    p.add_argument("--test-fraction", type=float, default=0.15, help="as skinclf.train.Config")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ds = load_folder_dataset(list(args.data_roots), 32)  # hashes do not depend on img_size
    pairs = pd.read_csv(args.same_photo)
    photo = true_photos(list(ds.family), list(ds.files), pairs)
    pair_idx = []
    base = {os.path.basename(f): i for i, f in enumerate(ds.files)}
    for a, b in zip(pairs.file_a, pairs.file_b):
        if a in base and b in base:
            pair_idx.append((base[a], base[b]))

    rows = []
    for use_names in (True, False):
        for t in args.thresholds:
            if t < 0 and not use_names:
                continue
            t0 = time.time()
            groups, stats = build_groups(ds, t, use_filenames=use_names)
            row = {
                "grouping": "filenames + hashes" if use_names else "hashes only",
                "threshold": t,
                "n_groups": stats["n_groups"], "max_group_size": stats["max_group_size"],
                "groups_with_several_classes": stats["groups_with_conflicting_labels"],
                "hash_links": stats["links_from_hashes"],
                "same_photo_pairs_merged": int(sum(groups[a] == groups[b] for a, b in pair_idx)),
                "n_same_photo_pairs": len(pair_idx),
            }
            try:
                fold = make_splits(ds.labels, groups, args.test_fraction, args.n_folds, args.seed)
            except ValueError as e:  # too few groups left to split
                print(f"threshold {t}: no split possible ({e})", flush=True)
                rows.append({**row, "split_possible": False, "seconds": round(time.time() - t0, 1)})
                continue
            test, dev = fold == -1, fold != -1
            rows.append({**row, "split_possible": True,
                "test_images_photo_in_dev": cross_share(fold, photo, test, lambda f, fi: f != -1),
                "test_originals_photo_in_dev": cross_share(fold, photo, test & ds.is_original, lambda f, fi: f != -1),
                "dev_images_photo_in_other_fold": cross_share(fold, photo, dev, lambda f, fi: (f != -1) & (f != fi)),
                "n_test_images": int(test.sum()), "n_test_photos": int(len(np.unique(photo[test]))),
                "seconds": round(time.time() - t0, 1),
            })
            print(rows[-1], flush=True)

    if args.main_split:
        ms = pd.read_csv(args.main_split)
        pos = {f: i for i, f in enumerate(ds.files)}
        order = np.array([pos[f] for f in ms["file"]])
        fold, ph = ms["fold"].to_numpy(), photo[order]
        test, dev = fold == -1, fold != -1
        orig = ds.is_original[order]
        rows.append({
            "grouping": "main experiment split", "threshold": 8, "n_groups": int(ms["group"].nunique()),
            "max_group_size": int(ms["group"].value_counts().max()), "groups_with_several_classes": int(
                (ms.groupby("group")["label"].nunique() > 1).sum()),
            "hash_links": np.nan, "same_photo_pairs_merged": int(sum(
                ms["group"].iloc[np.nonzero(order == a)[0][0]] == ms["group"].iloc[np.nonzero(order == b)[0][0]]
                for a, b in pair_idx)),
            "n_same_photo_pairs": len(pair_idx), "split_possible": True,
            "test_images_photo_in_dev": cross_share(fold, ph, test, lambda f, fi: f != -1),
            "test_originals_photo_in_dev": cross_share(fold, ph, test & orig, lambda f, fi: f != -1),
            "dev_images_photo_in_other_fold": cross_share(fold, ph, dev, lambda f, fi: (f != -1) & (f != fi)),
            "n_test_images": int(test.sum()), "n_test_photos": int(len(np.unique(ph[test]))), "seconds": 0,
        })
        print(rows[-1], flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "threshold_sensitivity.csv"), index=False)
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    lines = [r"\begin{tabular}{llrrrcrr}", r"\toprule",
             r"Grouping & Threshold (bits) & Groups & Largest & Mixed-class & Same-photo pairs & "
             r"Test in dev (\%) & Dev across folds (\%) \\", r"\midrule"]
    for r in df.itertuples():
        th = "--" if r.threshold < 0 else str(r.threshold)
        leak = (f"{pct(r.test_images_photo_in_dev)} & {pct(r.dev_images_photo_in_other_fold)}"
                if r.split_possible else r"\multicolumn{2}{c}{no split possible}")
        lines.append(f"{r.grouping} & {th} & {r.n_groups} & {r.max_group_size} & {r.groups_with_several_classes} & "
                     f"{r.same_photo_pairs_merged}/{r.n_same_photo_pairs} & {leak} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(args.out_dir, "threshold_sensitivity.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(df.drop(columns="seconds").to_string(index=False))


if __name__ == "__main__":
    main()
