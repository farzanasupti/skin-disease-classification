#!/usr/bin/env python
"""Frozen image embeddings from an open_clip model, for probe_inflation.py.

    python scripts/extract_features.py --images images.csv --out features_biomedclip.npz

--images is the images.csv written by dedup_benchmark.py (a `path` column); the
output .npz holds one array (--name) of shape (n_images, d), L2-normalised, rows
in the order of --images, the format probe_inflation.py reads. The default model
is BiomedCLIP (ViT-B/16 image tower trained on PMC-15M figure-caption pairs),
with its own preprocessing (short side 224, bicubic, centre crop, CLIP
normalisation). Needs open_clip_torch; runs on CPU unless --device is given.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=BIOMEDCLIP)
    p.add_argument("--name", default="biomedclip", help="array name in the .npz")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args()

    import open_clip
    import torch
    from PIL import Image

    if args.threads:
        torch.set_num_threads(args.threads)
    model, preprocess = open_clip.create_model_from_pretrained(args.model)
    model.eval().to(args.device)
    paths = pd.read_csv(args.images)["path"].tolist()
    feats, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(paths), args.batch_size):
            x = torch.stack([preprocess(Image.open(q).convert("RGB")) for q in paths[i:i + args.batch_size]])
            feats.append(model.encode_image(x.to(args.device)).float().cpu().numpy())
            if (i // args.batch_size) % 20 == 0:
                print(f"{i + len(x)}/{len(paths)} images, {(time.time() - t0) / 60:.1f} min", flush=True)
    out = np.concatenate(feats).astype(np.float32)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    np.savez_compressed(args.out, **{args.name: out})
    print(f"wrote {args.out}: {out.shape}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
