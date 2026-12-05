#!/usr/bin/env python
"""Partially fine-tuned DINOv2 ViT-S/14 on ready-made splits (resumable, PyTorch).

    python scripts/finetune_vit.py --data-roots <dataset dir> --main-split outputs/splits.csv \
        --splits-dir outputs_inflation/splits --schemes image photo --seeds 0 1 2 \
        --out-dir outputs_vit

The transformer counterpart of run_inflation.py --finetune-fraction. keras.applications
has no ViT, so this is plain PyTorch, kept as close to the Keras recipe as possible:

  * images squashed to --img-size (224, a multiple of the 14-pixel patch), ImageNet
    normalisation; augmentation as in skinclf.models.augmentation (flips, rotation
    +-20 deg, shift +-20 %, zoom +-20 %, edge padding), applied on the GPU;
  * class-balanced cross-entropy, Adam, batch 32, ReduceLROnPlateau (factor 0.5,
    patience 10 / 5), early stopping on validation loss;
  * stage 1: frozen backbone, linear head on the CLS token (+ mean patch token),
    lr 1e-3, up to --epochs-head epochs; stage 2: the last round(fraction * 12)
    transformer blocks and the final norm unfrozen, lr --finetune-lr, up to
    --finetune-epochs epochs. Stage 2 starts from the stage-1 weights with the
    lowest validation loss, and the stage-2 weights with the lowest validation
    loss are kept, so the evaluated model is always a fine-tuned one (selecting
    over both stages could fall back to a head-only stage-1 checkpoint).

Reads <splits-dir>/<scheme>_seed<k>.csv (columns file, part) and writes
<out-dir>/runs/<scheme>_seed<k>_<name>/{history.csv, predictions.npz, summary.json}
with the keys of run_inflation.py, so analyze_inflation.py, analyze_leakage.py and
nn_same_photo.py read them unchanged.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from skinclf.data import load_folder_dataset  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def augment(x, gen):
    """Random flips, rotation, shift and zoom of a (B, 3, H, W) batch, edge-padded."""
    import torch
    import torch.nn.functional as F

    b = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(b, generator=gen, device=x.device)  # noqa: E731
    ang = u(-20, 20) * math.pi / 180
    zoom = u(0.8, 1.2)
    sx = torch.where(torch.rand(b, generator=gen, device=x.device) < 0.5, -1.0, 1.0)
    sy = torch.where(torch.rand(b, generator=gen, device=x.device) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / zoom, torch.sin(ang) / zoom
    theta = torch.stack([
        torch.stack([cos * sx, -sin * sy, u(-0.4, 0.4)], 1),  # shift 20 % of the size = 0.4 in [-1, 1]
        torch.stack([sin * sx, cos * sy, u(-0.4, 0.4)], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


class ViTClassifier:
    """DINOv2 backbone + linear head on [CLS, mean patch]; wrapper to keep torch imports lazy."""

    def __new__(cls, n_classes: int, hub_model: str):
        import torch
        import torch.nn as nn

        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.hub.load("facebookresearch/dinov2", hub_model)
                d = self.backbone.embed_dim
                self.head = nn.Linear(2 * d, n_classes)

            def forward(self, x):
                f = self.backbone.forward_features(x)
                z = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1)
                return self.head(z)

        return _M()


def set_stage(model, n_blocks: int) -> int:
    """Freeze the backbone except its last ``n_blocks`` blocks (and final norm when > 0)."""
    for p in model.backbone.parameters():
        p.requires_grad = False
    blocks = list(model.backbone.blocks)
    for blk in blocks[len(blocks) - n_blocks:] if n_blocks else []:
        for p in blk.parameters():
            p.requires_grad = True
    if n_blocks:
        for p in model.backbone.norm.parameters():
            p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_epochs(model, stage, x_tr, y_tr, x_va, y_va, w, lr, epochs, patience, lr_patience,
               batch, device, gen, best, log, amp):
    import torch
    import torch.nn.functional as F

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=lr_patience, min_lr=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    prep = lambda xb: (xb.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255 - mean) / std  # noqa: E731
    since = 0
    for ep in range(epochs):
        model.train()
        model.backbone.eval() if stage == 1 else None  # frozen backbone: no dropout/drop-path noise
        perm = torch.randperm(len(x_tr), generator=torch.Generator().manual_seed(int(gen.initial_seed()) + ep))
        tl, tc, n = 0.0, 0, 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb, yb = augment(prep(x_tr[idx]), gen), y_tr[idx].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = model(xb)
                loss = F.cross_entropy(out.float(), yb, weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(idx)
            tc += (out.argmax(1) == yb).sum().item()
            n += len(idx)
        vp = predict(model, x_va, batch, device, amp)
        vl = F.cross_entropy(torch.log(torch.from_numpy(vp).clamp_min(1e-12)), y_va, weight=w.cpu()).item()
        va = float((vp.argmax(1) == y_va.numpy()).mean())
        sched.step(vl)
        epoch_no = len(log) + 1
        log.append({"epoch": epoch_no, "stage": stage, "loss": tl / n, "accuracy": tc / n,
                    "val_loss": vl, "val_accuracy": va, "lr": opt.param_groups[0]["lr"]})
        print(json.dumps(log[-1]), flush=True)
        if vl < best["loss"]:
            best.update(loss=vl, epoch=epoch_no, state=copy.deepcopy(model.state_dict()))
            since = 0
        else:
            since += 1
            if since >= patience:
                break


def predict(model, x, batch, device, amp):
    import torch

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for i in range(0, len(x), batch):
            xb = (x[i:i + batch].to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std
            out.append(torch.softmax(model(xb).float(), 1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-roots", nargs="+", required=True)
    p.add_argument("--main-split", required=True)
    p.add_argument("--splits-dir", required=True)
    p.add_argument("--schemes", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--hub-model", default="dinov2_vits14")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--finetune-fraction", type=float, default=0.3)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--finetune-lr", type=float, default=1e-5)
    p.add_argument("--epochs-head", type=int, default=50)
    p.add_argument("--finetune-epochs", type=int, default=30)
    p.add_argument("--patience-head", type=int, default=20)
    p.add_argument("--patience-finetune", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--max-train", type=int, default=None, help="subsample train (smoke tests)")
    args = p.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = device == "cuda"
    name = f"DINOv2ViTS-ft{int(round(100 * args.finetune_fraction))}"
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"config_{name}.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    ds = load_folder_dataset(list(args.data_roots), args.img_size)
    ms = pd.read_csv(args.main_split)
    if list(ms["file"]) != list(ds.files):
        raise RuntimeError(f"{args.main_split} does not match the images on disk")
    unseen = ms["fold"].to_numpy() == -1
    unseen_orig = np.nonzero(unseen & ds.is_original)[0]
    photo = ms["group"].to_numpy()
    images = torch.from_numpy(np.ascontiguousarray(ds.images))  # (N, H, W, 3) uint8
    labels = torch.from_numpy(ds.labels.astype(np.int64))
    n_classes = len(ds.classes)

    for seed in args.seeds:
        for scheme in args.schemes:
            out = os.path.join(args.out_dir, "runs", f"{scheme}_seed{seed}_{name}")
            if os.path.exists(os.path.join(out, "summary.json")):
                continue
            sp = pd.read_csv(os.path.join(args.splits_dir, f"{scheme}_seed{seed}.csv"))
            if list(sp["file"]) != list(ds.files):
                raise RuntimeError(f"split {scheme}_seed{seed} does not match the images on disk")
            part = sp["part"].to_numpy()
            if not (part[unseen] == "unseen").all():
                raise RuntimeError(f"split {scheme}_seed{seed} uses unseen test images")
            tr, va, te = (np.nonzero(part == k)[0] for k in ("train", "val", "test"))
            if args.max_train:
                tr = np.random.default_rng(seed).choice(tr, min(args.max_train, len(tr)), replace=False)
            te_orig = te[ds.is_original[te]]
            print(f"\n=== {scheme} | seed {seed} | {name} | train {len(tr)} ===", flush=True)
            os.makedirs(out, exist_ok=True)

            torch.manual_seed(1000 * seed + 42)
            gen = torch.Generator(device=device).manual_seed(1000 * seed + 43)
            model = ViTClassifier(n_classes, args.hub_model).to(device)
            counts = np.bincount(ds.labels[tr], minlength=n_classes)
            w = torch.tensor(len(tr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
            x_tr, y_tr = images[tr], labels[tr]
            x_va, y_va = images[va], labels[va]
            best, log, t0 = {"loss": math.inf, "epoch": 0, "state": None}, [], time.time()

            set_stage(model, 0)
            run_epochs(model, 1, x_tr, y_tr, x_va, y_va, w, args.head_lr, args.epochs_head,
                       args.patience_head, 10, args.batch_size, device, gen, best, log, amp)
            stage1 = len(log)
            n_blocks = int(round(args.finetune_fraction * len(model.backbone.blocks)))
            model.load_state_dict(best["state"])
            best = {"loss": math.inf, "epoch": 0, "state": None}  # select within stage 2 only
            n_train_params = set_stage(model, n_blocks)
            print(f"Fine-tuning the last {n_blocks} blocks ({n_train_params} parameters)", flush=True)
            run_epochs(model, 2, x_tr, y_tr, x_va, y_va, w, args.finetune_lr, args.finetune_epochs,
                       args.patience_finetune, 5, args.batch_size, device, gen, best, log, amp)
            model.load_state_dict(best["state"])
            minutes = (time.time() - t0) / 60

            with open(os.path.join(out, "history.csv"), "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(log[0]))
                wr.writeheader()
                wr.writerows(log)
            probs = {"internal": predict(model, images[te], args.batch_size, device, amp),
                     "unseen": predict(model, images[unseen_orig], args.batch_size, device, amp)}
            np.savez_compressed(os.path.join(out, "predictions.npz"), internal_idx=te,
                                internal_probs=probs["internal"], unseen_idx=unseen_orig,
                                unseen_probs=probs["unseen"])
            acc = lambda pr, idx: float((pr.argmax(1) == ds.labels[idx]).mean())  # noqa: E731
            train_photos = set(photo[part == "train"])
            summary = {
                "scheme": scheme, "seed": seed, "model": name,
                "n_train": int(len(tr)), "n_val": int(len(va)), "n_internal_test": int(len(te)),
                "n_internal_test_originals": int(len(te_orig)), "n_unseen_photos": int(len(unseen_orig)),
                "internal_test_images_with_photo_in_train": float(np.mean([q in train_photos for q in photo[te]])),
                "acc_internal": acc(probs["internal"], te),
                "acc_internal_originals": acc(probs["internal"][ds.is_original[te]], te_orig),
                "acc_unseen": acc(probs["unseen"], unseen_orig),
                "epochs_run": len(log), "stage1_epochs": stage1, "best_epoch": best["epoch"],
                "finetuned_blocks": n_blocks, "train_minutes": minutes,
            }
            with open(os.path.join(out, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(json.dumps(summary), flush=True)
            del model, best
            if device == "cuda":
                torch.cuda.empty_cache()
    print("All requested runs finished.", flush=True)


if __name__ == "__main__":
    main()
