"""Tests for scripts/gradcam_features.py: Grad-CAM and penultimate features of a small random ResNet50."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("KERAS_BACKEND", "torch")
keras = pytest.importorskip("keras")
if keras.backend.backend() != "torch":
    pytest.skip("gradcam_features.py uses torch autograd", allow_module_level=True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gradcam_features import features, forward, gradcam, split_model  # noqa: E402
from skinclf.models import build_model, set_mc_dropout  # noqa: E402


def test_gradcam_and_features_match_the_model():
    keras.utils.set_random_seed(0)
    model = build_model("ResNet50", 5, img_size=64, pretrained=False, augment=True)
    set_mc_dropout(model, False)
    x = np.random.default_rng(0).uniform(0, 255, size=(3, 64, 64, 3)).astype("float32")
    parts = split_model(model, "resnet50", "conv4_block6_out")

    cam, prob = gradcam(parts, x)
    assert cam.shape == (3, 4, 4)  # conv4 is stride 16
    assert (cam >= 0).all() and (cam <= 1 + 1e-6).all()
    # The split model reproduces the full model's (inference-mode) output.
    np.testing.assert_allclose(prob, keras.ops.convert_to_numpy(model(x, training=False)), atol=1e-5)

    h = features(parts, x, batch=2)
    assert h.shape == (3, 256)  # ResNet50 head: 512 -> 256 -> softmax
    _, logits = forward(parts, x)
    assert np.isfinite(keras.ops.convert_to_numpy(logits)).all()
