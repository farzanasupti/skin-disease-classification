#!/usr/bin/env python
"""UMAP of frozen features, coloured by class and by source photograph.

    python scripts/feature_map.py --main-split outputs/splits.csv --images images.csv \
        --features DINOv2=features_dinov2.npz BiomedCLIP=features_biomedclip.npz --out-dir outputs_map

Shows why an image-level split leaks: the 28 augmented copies of a photograph sit
together in feature space, closer to each other than to other photographs of the
same disease. One row per feature space: (a) every image coloured by class,
(b) the same map in grey with a few photographs (one or two per class, fixed by
--seed) coloured individually, their original image ringed, and (c) for every
augmented copy, its cosine similarity to its own original vs. to the most
similar original of another photograph of the same class. Writes
feature_map.pdf/.png and feature_similarity.csv, the quantitative counterpart:
mean cosine similarity within a photograph, between photographs of the same
class and between classes, and the cosine silhouette score of the photograph
and class labels (computed on a random sample of --n-silhouette images).
Needs umap-learn.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from probe_inflation import align  # noqa: E402

# Categorical slots in fixed order (validated: CVD and normal-vision separation pass on white).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#d4d4d4"


def similarity_stats(X: np.ndarray, photo: np.ndarray, label: np.ndarray, n_sil: int, seed: int) -> dict:
    from sklearn.metrics import silhouette_score

    S = X @ X.T
    same_photo = photo[:, None] == photo[None, :]
    same_class = label[:, None] == label[None, :]
    off = ~np.eye(len(X), dtype=bool)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=min(n_sil, len(X)), replace=False))
    return {
        "cos_within_photo": float(S[same_photo & off].mean()),
        "cos_same_class_other_photo": float(S[same_class & ~same_photo].mean()),
        "cos_other_class": float(S[~same_class].mean()),
        "silhouette_photo": float(silhouette_score(X[idx], photo[idx], metric="cosine")),
        "silhouette_class": float(silhouette_score(X[idx], label[idx], metric="cosine")),
    }


def own_vs_other(X: np.ndarray, photo: np.ndarray, label: np.ndarray, original: np.ndarray):
    """Per augmented copy: max cosine to its own original(s), and to other same-class photographs' originals."""
    orig = np.nonzero(original)[0]
    S = X[~original] @ X[orig].T
    cp, cl = photo[~original], label[~original]
    own_mask = cp[:, None] == photo[orig][None, :]
    other_mask = (cl[:, None] == label[orig][None, :]) & ~own_mask
    own = np.where(own_mask, S, -np.inf).max(1)
    other = np.where(other_mask, S, -np.inf).max(1)
    return own, other


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--main-split", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--features", nargs="+", required=True, help="Name=path.npz")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-photos", type=int, default=8)
    p.add_argument("--n-silhouette", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import umap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ms = pd.read_csv(args.main_split)
    classes = sorted(ms["label"].unique())
    label = ms["label"].map({c: k for k, c in enumerate(classes)}).to_numpy()
    photo = ms["group"].to_numpy()
    original = ms["original"].astype(bool).to_numpy()
    pretty = {c: c.replace("_", " ")[:1].upper() + c.replace("_", " ")[1:] for c in classes}

    # Highlighted photographs: round-robin over classes, random within a class.
    rng = np.random.default_rng(args.seed)
    per_class = [rng.permutation(np.unique(photo[label == k])) for k in range(len(classes))]
    chosen = [per_class[i % len(classes)][i // len(classes)] for i in range(args.n_photos)]

    os.makedirs(args.out_dir, exist_ok=True)
    rows, stats = len(args.features), []
    # 7.4 in wide with text of 8 pt or more (PLOS allows at most 7.5 in); the legends,
    # shared by all rows, sit in a strip below the panels.
    fig = plt.figure(figsize=(7.4, 2.45 * rows + 1.2))
    gs = fig.add_gridspec(rows + 1, 3, height_ratios=[2.45] * rows + [1.2], width_ratios=[1, 1, 0.9])
    axes = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(rows)]
    for r, spec in enumerate(args.features):
        name, path = spec.split("=", 1)
        X = align(path, args.images, ms["file"]).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        own, other = own_vs_other(X, photo, label, original)
        stats.append({"features": name, **similarity_stats(X, photo, label, args.n_silhouette, args.seed),
                      "copies_closer_to_own_original": float((own > other).mean())})
        emb = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=args.seed).fit_transform(X)
        np.save(os.path.join(args.out_dir, f"umap_{name}.npy"), emb)

        a, b, c3 = axes[r]
        for k, c in enumerate(classes):
            m = label == k
            a.scatter(emb[m, 0], emb[m, 1], s=1.5, c=SLOTS[k], lw=0, alpha=0.6, rasterized=True)
        a.set_title(f"({'ABCDEFGHI'[3 * r]}) {name}: by class", fontsize=8.5, loc="left")

        b.scatter(emb[:, 0], emb[:, 1], s=1.5, c=GREY, lw=0, rasterized=True)
        for i, g in enumerate(chosen):
            m = photo == g
            b.scatter(emb[m, 0], emb[m, 1], s=7, c=SLOTS[i], lw=0.3, edgecolors="white", zorder=3)
            o = m & original
            b.scatter(emb[o, 0], emb[o, 1], s=34, facecolors="none", edgecolors="#222222", lw=1.0, zorder=4)
        b.set_title(f"({'ABCDEFGHI'[3 * r + 1]}) {name}: {len(chosen)} photographs", fontsize=8.5, loc="left")
        for ax in (a, b):
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("UMAP 1", fontsize=8), ax.set_ylabel("UMAP 2", fontsize=8)
        bins = np.linspace(min(own.min(), other.min()), 1, 50)
        c3.hist(own, bins=bins, histtype="step", lw=1.6, color=SLOTS[0], label="own original")
        c3.hist(other, bins=bins, histtype="step", lw=1.6, color=SLOTS[1], label="other original,\nsame class")
        c3.set_xlabel("Cosine similarity of a copy to", fontsize=8)
        c3.set_ylabel("Augmented copies", fontsize=8)
        c3.tick_params(labelsize=8)
        c3.spines[["top", "right"]].set_visible(False)
        if r == 0:
            c3.legend(fontsize=8, frameon=False, loc="upper left")
        c3.set_title(f"({'ABCDEFGHI'[3 * r + 2]}) Own original closer: {100 * (own > other).mean():.0f}%",
                     fontsize=8.5, loc="left")

    # Legend strip: highlighted photographs (columns A-B) and classes (column C).
    lp, lc = fig.add_subplot(gs[rows, :2]), fig.add_subplot(gs[rows, 2])
    for ax in (lp, lc):
        ax.axis("off")
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=SLOTS[i], mec="none",
                      label=f"{i + 1}: {pretty[classes[label[photo == g][0]]]}") for i, g in enumerate(chosen)]
    handles.append(Line2D([], [], ls="", marker="o", ms=6, mfc="none", mec="#222222", label="original image"))
    lp.legend(handles=handles, ncol=3, fontsize=8, frameon=False, loc="center left",
              title=f"Highlighted photographs (B, E) with their copies", title_fontsize=8, alignment="left")
    lc.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=SLOTS[k], mec="none", label=pretty[c])
                       for k, c in enumerate(classes)], ncol=1, fontsize=8, frameon=False, loc="center left",
              title="Class (A, D)", title_fontsize=8, alignment="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"feature_map.{ext}"), dpi=220)
    s = pd.DataFrame(stats)
    s.to_csv(os.path.join(args.out_dir, "feature_similarity.csv"), index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
