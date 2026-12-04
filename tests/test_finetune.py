"""Partial fine-tuning in skinclf.train.fit (tiny random data, CPU)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_finetune_updates_only_top_non_bn_layers(tmp_path):
    keras = pytest.importorskip("keras")
    from skinclf.train import Config, fit

    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, size=(40, 32, 32, 3)).astype(np.uint8)
    labels = np.repeat(np.arange(4), 10)
    tr, va = np.arange(0, 40, 2), np.arange(1, 40, 2)
    cfg = Config(img_size=32, epochs_transfer=1, pretrained=False, batch_size=8,
                 finetune_fraction=0.3, finetune_epochs=2, finetune_lr=1e-2)

    keras.utils.set_random_seed(1)
    ref, *_ = fit(Config(img_size=32, epochs_transfer=1, pretrained=False, batch_size=8),
                  "MobileNetV2", 1, images, labels, tr, va, 4, str(tmp_path / "h0.csv"))
    model, history, best, _ = fit(cfg, "MobileNetV2", 1, images, labels, tr, va, 4, str(tmp_path / "h.csv"))
    assert len(history.history["loss"]) == 1 + len(history.history["loss"][1:])
    assert history.history["stage1_epochs"] == [1]

    base = next(l for l in model.layers if isinstance(l, keras.Model) and not isinstance(l, keras.Sequential))
    ref_base = next(l for l in ref.layers if isinstance(l, keras.Model) and not isinstance(l, keras.Sequential))
    cut = int(round(len(base.layers) * 0.7))
    for i, (l, r) in enumerate(zip(base.layers, ref_base.layers)):
        if isinstance(l, keras.layers.BatchNormalization) or i < cut:
            assert not l.trainable
    # Stage 1 is identical with the same seed, so any difference below the cut would be a leak.
    lower_same = all(np.array_equal(a, b) for l, r in zip(base.layers[:cut], ref_base.layers[:cut])
                     for a, b in zip(l.get_weights(), r.get_weights()))
    assert lower_same
    if best.best_epoch >= 1:  # a fine-tuning epoch was kept: top weights moved
        assert any(not np.array_equal(a, b) for l, r in zip(base.layers[cut:], ref_base.layers[cut:])
                   if not isinstance(l, keras.layers.BatchNormalization)
                   for a, b in zip(l.get_weights(), r.get_weights()))
    rows = open(tmp_path / "h.csv").read().strip().splitlines()
    assert len(rows) == 1 + len(history.history["loss"])


def test_vit_stage_freezing_and_augment_shapes():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from finetune_vit import augment, set_stage

    class Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.patch = nn.Linear(4, 4)
            self.backbone.blocks = nn.ModuleList(nn.Linear(4, 4) for _ in range(12))
            self.backbone.norm = nn.LayerNorm(4)
            self.head = nn.Linear(4, 3)

    m = Fake()
    assert set_stage(m, 0) == 4 * 3 + 3
    n = set_stage(m, 4)
    assert n == 4 * 3 + 3 + 4 * 20 + 8
    assert not m.backbone.patch.weight.requires_grad and not m.backbone.blocks[7].weight.requires_grad
    assert m.backbone.blocks[8].weight.requires_grad and m.backbone.norm.weight.requires_grad

    x = torch.rand(5, 3, 28, 28)
    y = augment(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert y.min() >= x.min() - 1e-5 and y.max() <= x.max() + 1e-5  # interpolation, edge padding
