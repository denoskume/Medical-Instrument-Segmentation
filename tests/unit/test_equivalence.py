"""Check that image operators preserve mask geometry and feature values."""

from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image

from fluoroscopy.evaluation.benchmark import operator_benchmark
from fluoroscopy.evaluation.analysis import METRICS, summarize_metrics
from fluoroscopy.backends import opencv_backend, scipy_backend, use_backend
from fluoroscopy.config import disk_footprint
from fluoroscopy.learning.features import extract_pixel_features


def test_operators_exact():
    """Require pixelwise agreement for every benchmarked operator."""
    assert operator_benchmark(2).exact_match.all()


def test_border_and_polarity():
    """Compare border values, connected spans and strict threshold ties."""
    generator = np.random.default_rng(3)
    masks = [np.zeros((16, 21), bool), np.ones((16, 21), bool), generator.random((16, 21)) > 0.4]
    for mask in masks:
        for border in [0, 1]:
            np.testing.assert_array_equal(
                scipy_backend.binary_opening(mask, disk_footprint, border),
                opencv_backend.binary_opening(mask, disk_footprint, border),
            )
        for span in [0, 1, 22]:
            np.testing.assert_array_equal(
                scipy_backend.retain_components(mask, span),
                opencv_backend.retain_components(mask, span),
            )
        assert scipy_backend.count_components(mask) == opencv_backend.count_components(mask)
    # Values immediately below and above the threshold must retain strict > semantics.
    intensities = np.array([[0.1, np.nextafter(0.1, 0), np.nextafter(0.1, 1)]])
    np.testing.assert_array_equal(scipy_backend.threshold(intensities, 0.1),
                                  opencv_backend.threshold(intensities, 0.1))


def test_decode_rgb_and_gray():
    """Match grayscale, RGB and RGBA decoding for both PNG and TIFF."""
    generator = np.random.default_rng(1)
    for shape in [(12, 13), (12, 13, 3), (12, 13, 4)]:
        image = generator.integers(0, 256, shape, dtype=np.uint8)
        for file_format in ["PNG", "TIFF"]:
            buffer = BytesIO()
            Image.fromarray(image).save(buffer, format=file_format)
            filename = "test." + file_format.lower()
            np.testing.assert_array_equal(
                scipy_backend.decode_image(buffer.getvalue(), filename),
                opencv_backend.decode_image(buffer.getvalue(), filename),
            )


def test_features_exact():
    """Check all 44 feature channels against the reference implementation."""
    image = np.random.default_rng(5).integers(0, 256, (32, 32)).astype(float)
    temporal_background = image + 2
    with use_backend("reference"):
        expected = extract_pixel_features(image, temporal_background)
    with use_backend("opencv"):
        observed = extract_pixel_features(image, temporal_background)
    assert expected.shape == (32, 32, 44)
    np.testing.assert_array_equal(expected, observed)


def test_population_standard_deviation():
    """Distinguish population from sample deviation on two known values."""
    metrics = pd.DataFrame({name: [1.0, 3.0] for name in METRICS})
    assert (summarize_metrics(metrics).population_sd == 1).all()
