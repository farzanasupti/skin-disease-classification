"""Tests for scripts/analyze_finetune.py on synthetic summary.json files."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "scripts", "analyze_finetune.py")


def _run(root, name, scheme, seed, model, internal, unseen, **extra):
    d = root / name / "runs" / f"{scheme}_seed{seed}_{model}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(
        {"scheme": scheme, "seed": seed, "model": model, "acc_internal_originals": internal,
         "acc_unseen": unseen, **extra}))


def test_pairs_and_writes_paper(tmp_path):
    for seed in (0, 1):
        for scheme in ("image", "photo"):
            _run(tmp_path, "frozen", scheme, seed, "ResNet50", 1.0 if scheme == "image" else 0.8, 0.85)
            _run(tmp_path, "frozen", scheme, seed, "EfficientNetB0", 0.9, 0.80)
            _run(tmp_path, "probe", scheme, seed, "DINOv2probe", 1.0, 0.90)
            _run(tmp_path, "ft", scheme, seed, "ResNet50-ft30", 1.0, 0.90, best_epoch=40, stage1_epochs=30)
            _run(tmp_path, "ft", scheme, seed, "EfficientNetB0-ft30", 0.9, 0.84, best_epoch=40, stage1_epochs=30)
            _run(tmp_path, "vit", scheme, seed, "DINOv2ViTS-ft30", 1.0, 0.92, best_epoch=12, stage1_epochs=10)
    paper = tmp_path / "paper"
    subprocess.run([sys.executable, SCRIPT, "--frozen", str(tmp_path / "frozen"), str(tmp_path / "probe"),
                    "--finetuned", str(tmp_path / "ft"), str(tmp_path / "vit"), "--paper-dir", str(paper)],
                   check=True, capture_output=True)
    nums = (paper / "numbers_finetune.tex").read_text()
    assert "res@ft-image-ResNet50@d_acc_unseen\\endcsname{5.0}" in nums
    assert "res@ft-photo-DINOv2ViTS@acc_unseen_frozen\\endcsname{90.0}" in nums
    # pooled CNNs: unseen (0.90 + 0.84) / 2 = 87.0; gap on image: (10 + 6) / 2 = 8.0
    assert "res@ft-image-cnn@acc_unseen\\endcsname{87.0}" in nums
    assert "res@ft-image-cnn@gap_originals\\endcsname{8.0}" in nums
    assert "res@ft@d_unseen_cnn_min\\endcsname{4.0}" in nums
    assert "res@ft@n_stage2\\endcsname{12}" in nums
    table = (paper / "tables" / "finetune.tex").read_text()
    assert table.count("\\\\\n") == 2 + 6  # two header rows, 3 models x 2 splits


def test_missing_frozen_counterpart_fails(tmp_path):
    _run(tmp_path, "frozen", "image", 0, "ResNet50", 1.0, 0.85)
    _run(tmp_path, "ft", "image", 1, "ResNet50-ft30", 1.0, 0.90)
    r = subprocess.run([sys.executable, SCRIPT, "--frozen", str(tmp_path / "frozen"),
                        "--finetuned", str(tmp_path / "ft")], capture_output=True, text=True)
    assert r.returncode != 0 and "image/seed1/ResNet50-ft30" in r.stderr
