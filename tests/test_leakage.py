"""Tests for scripts/make_leakage_splits.py (synthetic, no images)."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_leakage_splits import leak_split  # noqa: E402


def _base(n_classes=3, n_photos=10, copies=10):
    photo = np.repeat(np.arange(n_classes * n_photos), copies + 1)
    label = photo // n_photos
    original = np.tile([True] + [False] * copies, n_classes * n_photos)
    part = np.where(photo % n_photos < 6, "train", np.where(photo % n_photos < 8, "val", "test")).astype(object)
    return part, photo, label, original


def test_levels_nested_and_originals_kept():
    part, photo, label, original = _base()
    out = leak_split(part, photo, label, original, [0.0, 0.5, 1.0], 0.7, seed=3)
    test_photos = set(photo[part == "test"])
    prev = set()
    for f in (0.0, 0.5, 1.0):
        new, leaked = out[f]
        # val and non-test images untouched; only test copies move, and only to train
        assert (new[part != "test"] == part[part != "test"]).all()
        assert set(new[part == "test"]) <= {"test", "train"}
        # every original stays in test, so every test photograph is still scored
        assert (new[(part == "test") & original] == "test").all()
        assert set(photo[new == "test"]) == test_photos
        lp = set(photo[(new == "train") & (part == "test")])
        assert lp == set(photo[leaked])
        assert len(lp) == round(f * 2) * 3  # per class: round(f * 2 test photographs)
        assert prev <= lp
        prev = lp
        for p in lp:  # 70% of 10 copies move
            assert ((new == "train") & (photo == p)).sum() == 7
    assert not out[0.0][1].any()


def test_rejects_leaky_base():
    part, photo, label, original = _base()
    part[np.nonzero((part == "test") & ~original)[0][0]] = "train"
    try:
        leak_split(part, photo, label, original, [0.5], 0.7, seed=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_nearest_matches_brute_force():
    from nn_same_photo import nearest

    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 8)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    q, ref = np.arange(0, 20), np.arange(20, 50)
    expect = ref[np.argmax(X[q] @ X[ref].T, axis=1)]
    assert np.array_equal(nearest(X, q, ref, chunk=7), expect)


def test_true_photos_merges_known_pairs():
    import pandas as pd
    from threshold_sensitivity import cross_share, true_photos

    fam = ["a", "a", "b", "b", "c"]
    files = ["x/a1.jpg", "x/a2.jpg", "x/b1.jpg", "x/b2.jpg", "x/c1.jpg"]
    ph = true_photos(fam, files, pd.DataFrame({"file_a": ["a1.jpg"], "file_b": ["b1.jpg"]}))
    assert ph[0] == ph[2] and ph[0] != ph[4]
    fold = np.array([-1, -1, 0, 0, 1])
    assert cross_share(fold, ph, fold == -1, lambda f, fi: f != -1) == 1.0
