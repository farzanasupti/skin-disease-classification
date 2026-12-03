#!/usr/bin/env python
"""Splits with a controlled share of leaked test photographs (leakage dose-response).

    python scripts/make_leakage_splits.py --main-split outputs/splits.csv \
        --photo-splits outputs_inflation/splits --out-dir outputs_leakage/splits

The split-inflation experiment compares two extremes: every internal-test
photograph has copies in training (image split) or none has (photo split).
This script fills in the levels between them. It starts from each seed's
photo-grouped split of run_inflation.py (photo_seed<k>.csv, no leakage) and,
for a fraction f of the internal-test photographs, moves a share
(--copy-share, default 0.7, the training share of an image-level split) of
that photograph's augmented copies from test into train. The original image
and the remaining copies stay in test, so every internal-test photograph is
still scored, and validation and the unseen set are untouched.

Leaked photographs are chosen per class, in one random order per seed, and the
levels are nested: the photographs leaked at 25% are also leaked at 50%. Output:
leak<pct>_seed<k>.csv (columns file, part, leaked), in the format of the
run_inflation.py splits, so probe_inflation.py scores them unchanged; the
`leaked` column marks the internal-test images whose photograph was leaked.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


def leak_split(part: np.ndarray, photo: np.ndarray, label: np.ndarray, original: np.ndarray,
               fractions: list[float], copy_share: float, seed: int) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """{fraction: (part, leaked)} built from a photo-grouped ``part`` with no leakage."""
    rng = np.random.default_rng(seed)
    te = part == "test"
    test_photos = np.unique(photo[te])
    if set(test_photos) & set(photo[part == "train"]):
        raise ValueError("the base split already leaks test photographs into train")
    photo_label = {p: label[photo == p][0] for p in test_photos}
    order = {}  # class -> test photographs in random order
    for c in sorted(set(photo_label.values())):
        ps = np.array([p for p in test_photos if photo_label[p] == c])
        order[c] = ps[rng.permutation(len(ps))]
    # Which copies of each photograph would move, fixed per seed so levels are nested.
    moved = {}
    for p in test_photos:
        copies = np.nonzero(te & (photo == p) & ~original)[0]
        moved[p] = rng.permutation(copies)[: int(round(copy_share * len(copies)))]

    out = {}
    for f in fractions:
        new = part.copy()
        leaked_photos = np.concatenate([ps[: int(round(f * len(ps)))] for ps in order.values()])
        for p in leaked_photos:
            new[moved[p]] = "train"
        leaked = (new == "test") & np.isin(photo, leaked_photos)
        out[f] = (new, leaked)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--main-split", required=True, help="splits.csv of the main experiment")
    p.add_argument("--photo-splits", required=True, help="splits/ of run_inflation.py (photo_seed<k>.csv)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--fractions", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--copy-share", type=float, default=0.7)
    args = p.parse_args()

    main_split = pd.read_csv(args.main_split)
    files = main_split["file"]
    photo = main_split["group"].to_numpy()
    label = main_split["label"].to_numpy()
    original = main_split["original"].astype(bool).to_numpy()
    os.makedirs(args.out_dir, exist_ok=True)

    bases = sorted(glob.glob(os.path.join(args.photo_splits, "photo_seed*.csv")))
    if not bases:
        raise SystemExit(f"no photo_seed*.csv in {args.photo_splits}")
    stats = []
    for b in bases:
        seed = int(re.search(r"photo_seed(\d+)\.csv$", b).group(1))
        sp = pd.read_csv(b)
        if list(sp["file"]) != list(files):
            raise RuntimeError(f"{b} does not list the images of {args.main_split} in order")
        part = sp["part"].to_numpy()
        for f, (new, leaked) in leak_split(part, photo, label, original, args.fractions,
                                           args.copy_share, 1000 * seed + 99).items():
            name = f"leak{int(round(100 * f)):03d}_seed{seed}.csv"
            pd.DataFrame({"file": files, "part": new, "leaked": leaked}).to_csv(
                os.path.join(args.out_dir, name), index=False)
            te = new == "test"
            stats.append({"split": name, "fraction": f, "seed": seed, "n_train": int((new == "train").sum()),
                          "n_test": int(te.sum()), "n_test_photos": int(len(np.unique(photo[te]))),
                          "n_test_leaked_images": int(leaked.sum()),
                          "n_test_leaked_photos": int(len(np.unique(photo[leaked])))})
    pd.DataFrame(stats).to_csv(os.path.join(args.out_dir, "..", "leakage_splits.csv"), index=False)
    with open(os.path.join(args.out_dir, "..", "leakage_config.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    main()
