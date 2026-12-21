"""Protect mask polarity, filter inputs and guarded sampling assumptions."""

import numpy as np
import pytest

from fluoroscopy.config import FIXED_THRESHOLD
from fluoroscopy.learning.model import predict_held_out_pairs
from fluoroscopy.processing.preprocessing import filter_in_frequency_domain
from fluoroscopy.segmentation.classical import (
    compute_otsu_threshold,
    segment_with_gaussian_mixture,
    threshold_masks,
)


@pytest.mark.parametrize("cutoff", [0, -0.1, np.inf, np.nan])
def test_invalid_cutoff(cutoff):
    """Reject invalid frequency scales before computing the filter gain."""
    with pytest.raises(ValueError, match="cutoff"):
        filter_in_frequency_domain(np.ones((4, 4)), cutoff)


@pytest.mark.parametrize("values", [[], [np.nan], [0, np.inf]])
@pytest.mark.parametrize("method, label", [
    (compute_otsu_threshold, "Otsu"),
    (segment_with_gaussian_mixture, "Gaussian mixture"),
])
def test_invalid_motion_input(values, method, label):
    """Detect missing and nonfinite intensities before threshold estimation."""
    with pytest.raises(ValueError, match=label):
        method(np.array(values))


def test_threshold_conventions():
    """A fixed-threshold tie stays background and a constant map has one level."""
    assert compute_otsu_threshold(np.full((3, 3), 0.4)) == 0.4
    (mask,) = threshold_masks([np.array([[0., FIXED_THRESHOLD, 1.]])])
    np.testing.assert_array_equal(mask, [[1, 1, 0]])
    assert mask.dtype == np.uint8


def test_fold_size_and_alignment():
    """Guarded validation needs training data beyond a pair and its neighbor."""
    with pytest.raises(ValueError, match="four frames"):
        predict_held_out_pairs([None] * 3, [None] * 3, [None] * 3, range(3))
    with pytest.raises(ValueError, match="per feature map"):
        predict_held_out_pairs([], [], [], [201])


@pytest.mark.parametrize("pool", ["instrument", "nearby_tissue", "dark_tissue"])
def test_missing_training_pixels(pool):
    """Identify the first training frame and pool instead of changing the draw."""
    features = np.zeros((4, 8, 8, 2))
    targets = np.zeros((4, 8, 8), dtype=bool)
    targets[:, 4, 4] = True
    ridges = np.zeros(targets.shape)
    if pool != "dark_tissue":
        targets[3] = pool == "nearby_tissue"
    with pytest.raises(ValueError, match=f"Frame 231 has no {pool}"):
        predict_held_out_pairs(features, targets, ridges, [201, 211, 221, 231])
