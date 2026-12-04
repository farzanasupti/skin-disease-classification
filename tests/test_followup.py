"""followup_numbers.py: macros and tables from small synthetic analysis outputs."""

import os
import subprocess
import sys

import pandas as pd

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "followup_numbers.py")


def _write_inputs(tmp):
    thr = tmp / "thr"
    thr.mkdir()
    base = dict(hash_links=0, n_same_photo_pairs=7, test_originals_photo_in_dev=0.0, n_test_images=100,
                seconds=0)
    pd.DataFrame([
        dict(base, grouping="filenames + hashes", threshold=-1, n_groups=341, max_group_size=28,
             groups_with_several_classes=0, same_photo_pairs_merged=0, split_possible=True,
             test_images_photo_in_dev=0.02, dev_images_photo_in_other_fold=0.03, n_test_photos=49),
        dict(base, grouping="filenames + hashes", threshold=16, n_groups=1, max_group_size=9548,
             groups_with_several_classes=1, same_photo_pairs_merged=7, split_possible=False,
             test_images_photo_in_dev=None, dev_images_photo_in_other_fold=None, n_test_photos=None),
        dict(base, grouping="hashes only", threshold=8, n_groups=5381, max_group_size=28,
             groups_with_several_classes=1, same_photo_pairs_merged=6, split_possible=True,
             test_images_photo_in_dev=1.0, dev_images_photo_in_other_fold=1.0, n_test_photos=315),
    ]).to_csv(thr / "threshold_sensitivity.csv", index=False)
    pd.DataFrame({"model": ["A", "B"], "accuracy_published": [0.8, 0.7], "accuracy_without": [0.79, 0.69],
                  "f1_macro_published": [0.8, 0.7], "f1_macro_without": [0.795, 0.69],
                  "f1_change": [-0.005, -0.01], "acc_change": [-0.01, -0.01]}).to_csv(
        thr / "cv_without_duplicate.csv", index=False)

    hyb = tmp / "hyb"
    hyb.mkdir()
    pd.DataFrame({"model": ["Ensemble", "DINOv2 probe", "Ensemble + DINOv2 probe"], "n_correct": [40, 41, 41],
                  "n_test": 45, "accuracy": [40 / 45, 41 / 45, 41 / 45], "accuracy_lo": 0.8, "accuracy_hi": 0.97,
                  "f1_macro": 0.9, "f1_macro_lo": 0.8, "f1_macro_hi": 0.95, "nll": 0.3, "brier": 0.15,
                  "ece": 0.05, "vs_ensemble_only_this_right": [0, 2, 1],
                  "vs_ensemble_only_ensemble_right": [0, 1, 0], "vs_ensemble_mcnemar_p": [1.0, 1.0, 1.0]}).to_csv(
        hyb / "hybrid.csv", index=False)
    return thr, hyb


def test_followup_numbers(tmp_path):
    thr, hyb = _write_inputs(tmp_path)
    out = tmp_path / "gen"
    subprocess.run([sys.executable, SCRIPT, "--paper-dir", str(out), "--threshold", str(thr),
                    "--hybrid", str(hyb)], check=True)
    tex = (out / "numbers_followup.tex").read_text()
    assert r"\csname res@thr-names-none@test_leak\endcsname{2.0}" in tex
    assert r"\csname res@thr-names-16@max_group_size\endcsname{9{,}548}" in tex
    assert "thr-names-16@test_leak" not in tex  # no split possible: no leak macros
    assert r"\csname res@thr-hashes@min_test_leak\endcsname{100.0}" in tex
    assert r"\csname res@cvdup@f1_drop_max\endcsname{1.0}" in tex
    assert r"\csname res@cvdup@ranking_unchanged\endcsname{unchanged}" in tex
    assert r"\csname res@hyb-EnsembleandDINOv2probe@n_correct\endcsname{41}" in tex
    table = (out / "tables" / "threshold.tex").read_text()
    assert "5{,}381" in table and "no split possible" in table and "filenames only" in table
    assert r"\label{tab:hybrid}" in (out / "tables" / "hybrid.tex").read_text()
