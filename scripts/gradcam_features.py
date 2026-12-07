#!/usr/bin/env python
"""Grad-CAM and learned features of a network trained under a leaky and a clean split.

    python scripts/gradcam_features.py --data-roots <dataset dir> --main-split outputs/splits.csv \\
        --runs "Image split=outputs_gradcam/runs/image_seed0_ResNet50" \\
               "Photograph split=outputs_gradcam/runs/photo_seed0_ResNet50" \\
        --model ResNet50 --out-dir outputs_gradcam/analysis

Each run directory must hold model.weights.h5 (run_inflation.py --save-weights).
For every run this writes:

  features_<k>.npz + images.csv   the penultimate-layer activations (input to the
                                  softmax layer) of every image, in the format
                                  feature_map.py reads, so the learned feature space
                                  can be mapped and scored like the frozen ones;

and, across runs, gradcam.pdf/.png: Grad-CAM (on the logit of the predicted class,
at --layer) for one unseen test photograph per class, chosen at random with --seed
before looking at any map, one column per run; plus gradcam_stats.csv: per unseen
original, each run's prediction and the Pearson correlation between the runs' maps.
Images are shown as the network saw them (--img-size pixels).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def split_model(model, backbone_name: str, layer: str):
    """(prep, inner, head_layers, W, b): input -> prep -> inner -> [conv map, backbone out] -> head -> logits."""
    names = [l.name for l in model.layers]
    i = names.index(backbone_name)
    base = model.layers[i]
    import keras

    inner = keras.Model(base.inputs, [base.get_layer(layer).output, base.output])
    prep = [l for l in model.layers[:i] if l.name == "preprocess"]
    head = model.layers[i + 1:-1]
    W, b = model.layers[-1].kernel, model.layers[-1].bias
    return prep, inner, head, W, b


def forward(parts, x, keep_map=False):
    prep, inner, head, W, b = parts
    for l in prep:
        x = l(x)
    fmap, h = inner(x, training=False)
    for l in head:
        h = l(h, training=False)
    import keras.ops as ops

    logits = ops.matmul(h, W) + b
    return (fmap, h, logits) if keep_map else (h, logits)


def gradcam(parts, images: np.ndarray):
    """Grad-CAM maps (N, h, w) in [0, 1] for the predicted class, and the softmax probabilities."""
    import torch

    import keras.ops as ops

    x = ops.convert_to_tensor(images.astype("float32")).requires_grad_(True)  # on Keras's device
    fmap, _, logits = forward(parts, x, keep_map=True)
    fmap.retain_grad()
    pred = logits.argmax(1)
    logits[torch.arange(len(pred)), pred].sum().backward()
    w = fmap.grad.mean(dim=(1, 2), keepdim=True)  # channels_last: (N, h, w, C)
    cam = torch.relu((w * fmap).sum(-1)).detach().cpu().numpy()
    cam /= np.maximum(cam.reshape(len(cam), -1).max(1), 1e-12)[:, None, None]
    return cam, torch.softmax(logits, 1).detach().cpu().numpy()


def features(parts, images: np.ndarray, batch: int = 64) -> np.ndarray:
    import keras.ops as ops
    import torch

    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            h, _ = forward(parts, ops.convert_to_tensor(images[s:s + batch].astype("float32")))
            out.append(h.cpu().numpy())
    return np.concatenate(out)


def upsample(cam: np.ndarray, size: int) -> np.ndarray:
    import cv2

    return cv2.resize(cam, (size, size), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-roots", nargs="+", required=True)
    p.add_argument("--main-split", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="Label=run_dir")
    p.add_argument("--model", default="ResNet50")
    p.add_argument("--backbone-layer", default="resnet50", help="name of the backbone sub-model")
    p.add_argument("--layer", default="conv4_block6_out", help="backbone layer for Grad-CAM")
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import keras
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skinclf.data import load_folder_dataset
    from skinclf.models import build_model, set_mc_dropout

    ds = load_folder_dataset(list(args.data_roots), args.img_size)
    ms = pd.read_csv(args.main_split)
    if list(ms["file"]) != list(ds.files):
        raise RuntimeError(f"{args.main_split} does not match the images on disk")
    unseen = np.nonzero((ms["fold"].to_numpy() == -1) & ds.is_original)[0]
    rng = np.random.default_rng(args.seed)
    shown = [int(rng.choice(unseen[ds.labels[unseen] == k])) for k in range(len(ds.classes))]

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame({"path": ds.files}).to_csv(os.path.join(args.out_dir, "images.csv"), index=False)
    runs = [r.split("=", 1) for r in args.runs]
    cams, probs = {}, {}
    for k, (label, run_dir) in enumerate(runs):
        model = build_model(args.model, len(ds.classes), img_size=args.img_size, augment=True)
        model.load_weights(os.path.join(run_dir, "model.weights.h5"))
        set_mc_dropout(model, False)
        parts = split_model(model, args.backbone_layer, args.layer)
        np.savez_compressed(os.path.join(args.out_dir, f"features_{k}.npz"),
                            features=features(parts, ds.images))
        cams[label], probs[label] = gradcam(parts, ds.images[unseen])
        acc = (probs[label].argmax(1) == ds.labels[unseen]).mean()
        print(f"{label}: features_{k}.npz; unseen accuracy {100 * acc:.1f}% (n={len(unseen)})", flush=True)
        keras.backend.clear_session()

    labels = [r[0] for r in runs]
    rows = []
    for j, i in enumerate(unseen):
        row = {"file": ds.files[i], "true": ds.classes[ds.labels[i]]}
        for lab in labels:
            row[f"pred[{lab}]"] = ds.classes[probs[lab][j].argmax()]
            row[f"p[{lab}]"] = float(probs[lab][j].max())
        if len(labels) == 2:
            a, b = (cams[lab][j].ravel() for lab in labels)
            row["cam_corr"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
        rows.append(row)
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(args.out_dir, "gradcam_stats.csv"), index=False)
    if "cam_corr" in st:
        print(f"Grad-CAM correlation between runs on the unseen originals: median {st.cam_corr.median():.2f}, "
              f"IQR {st.cam_corr.quantile(.25):.2f}-{st.cam_corr.quantile(.75):.2f}", flush=True)

    pretty = lambda c: c.replace("_", " ")[:1].upper() + c.replace("_", " ")[1:]
    # One column per photograph, one row for the image and one per run, sized for a
    # journal page (PLOS: at most 7.5 x 8.75 inches).
    n, nr = len(shown), 1 + len(labels)
    fig, axes = plt.subplots(nr, n, figsize=(1.46 * n, 1.62 * nr), squeeze=False)
    pos = {int(i): j for j, i in enumerate(unseen)}
    for c, i in enumerate(shown):
        img = ds.images[i].astype(np.uint8)
        axes[0, c].imshow(img)
        axes[0, c].set_title(pretty(ds.classes[ds.labels[i]]), fontsize=7.5)
        for r, lab in enumerate(labels, start=1):
            j = pos[i]
            axes[r, c].imshow(img)
            axes[r, c].imshow(upsample(cams[lab][j], args.img_size), cmap="magma", alpha=0.5, vmin=0, vmax=1)
            pr = probs[lab][j]
            mark = "" if pr.argmax() == ds.labels[i] else " (wrong)"
            axes[r, c].set_title(f"{pretty(ds.classes[pr.argmax()])} {pr.max():.2f}{mark}", fontsize=6)
    axes[0, 0].set_ylabel("Unseen photo", fontsize=7.5)
    for r, lab in enumerate(labels, start=1):
        axes[r, 0].set_ylabel(lab, fontsize=7.5)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"gradcam.{ext}"), dpi=220)


if __name__ == "__main__":
    main()
