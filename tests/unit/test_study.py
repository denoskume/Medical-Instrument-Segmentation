"""Verify the additional measures and paired evaluation conventions."""

import numpy as np
import pandas as pd
import pytest

from fluoroscopy.learning.feature_catalog import FEATURE_NAMES, FEATURE_GROUPS
from fluoroscopy.evaluation.structural_metrics import measure_structure
from fluoroscopy.evaluation.study import StudyReport


def test_exact_and_displaced_centerlines():
    """Check overlap and distances for identical lines and a two-pixel shift."""
    target = np.ones((16, 16), dtype=np.uint8)
    target[3:12, 6] = 0
    identical = measure_structure(target, target)
    for key in ("precision", "recall", "clDice", "centerline_coverage"):
        assert identical[key] == 1
    assert identical["HD95_px"] == identical["ASSD_px"] == 0
    shifted = np.roll(target, 2, axis=1)
    result = measure_structure(shifted, target)
    assert result["clDice"] == 0
    assert result["HD95_px"] == pytest.approx(2)
    assert result["ASSD_px"] == pytest.approx(2)
    assert result["false_negative_pixels"] == 9


def test_empty_mask_policy():
    """Distinguish a missed instrument from agreement on two empty masks."""
    empty = np.ones((16, 16), dtype=np.uint8)
    target = empty.copy()
    target[5:10, 4] = 0
    missed = measure_structure(empty, target)
    assert missed["recall"] == missed["clDice"] == 0
    assert np.isnan(missed["HD95_px"])
    assert missed["empty_prediction"]
    assert measure_structure(empty, empty)["clDice"] == 1


def test_feature_catalog():
    """Keep all 44 feature names unique and the ablation indices aligned."""
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 44
    assert FEATURE_GROUPS["all_44"] == list(range(44))
    assert FEATURE_GROUPS["without_coordinates"] == list(range(2, 44))
    assert set(FEATURE_GROUPS["appearance"]).issubset(FEATURE_GROUPS["appearance_coordinates"])


def test_paired_study_uses_common_frames(tmp_path):
    """Exclude the reference frame from paired scores and record its fold role."""
    target = np.ones((3, 12, 12), dtype=np.uint8)
    target[:, 2:10, 4] = 0
    baseline = target.copy()
    baseline[0] = 1
    report = StudyReport([201, 211, 221], target)
    report.record_trial("Classical", baseline)
    report.record_span(22, baseline)
    report.export(tmp_path, baseline, target, 1 - target,
                  [{"test_frames": [201], "training_frames": [221]}])
    summary = pd.read_csv(tmp_path / "tables" / "paired_method_analysis.csv")
    assert (summary.frames == 2).all()
    assert (summary.mean_dice == 1).all()
    assert pd.read_csv(tmp_path / "tables" / "trial_frame_metrics.csv").frame.tolist() == [211, 221]
    folds = pd.read_csv(tmp_path / "tables" / "validation_folds.csv")
    assert folds.role.tolist() == ["test", "temporal_guard", "train"]
