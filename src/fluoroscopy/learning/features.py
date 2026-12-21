"""Multi-scale pixel descriptors for slender instrument detection.

Problem
-------
Tissue and instrument intensities overlap, so a single gray value is not a
reliable discriminator. Combine local line shape, intensity derivatives,
position and change relative to a retrospective temporal background.

Approach
--------
Build 44 ordered channels using directional convolutions, Gaussian responses
and local maxima. SciPy supplies the derivative definitions; OpenCV
accelerates compatible local maximum operations.

Workflow
--------
Estimate the image-only background, compute directional responses, assemble
appearance and temporal channels, return float32 feature maps. The temporal
estimate uses the full acquisition and is not prospective.
"""
import numpy as np
from fluoroscopy.config import FEATURES
from scipy import ndimage
from fluoroscopy.backends import backend


def dark_line_response(image: np.ndarray) -> np.ndarray:
    """Estimate contrast of narrow dark lines in 16 orientations.

    For each orientation, average intensities along a short tangent and compare
    with two displaced parallel lines. The weaker side contrast suppresses
    single step edges. The maximum over orientations is a nonnegative ridge map.

    Parameters
    ----------
    image : ndarray
        Two-dimensional intensity or signed change image.

    Returns
    -------
    ndarray
        Maximum directional line response at each pixel.
    """
    # Scan half a rotation because a line has no intrinsic forward direction.
    maximum_response = np.zeros_like(image)
    for angle in np.linspace(0, np.pi, FEATURES["line_directions"], endpoint=False):
        tangent = np.array([np.sin(angle), np.cos(angle)])
        tangent_offsets = np.rint(np.outer(np.arange(-FEATURES["line_half_length_px"], FEATURES["line_half_length_px"] + 1), tangent)).astype(int)
        kernel = np.zeros((2 * FEATURES["line_kernel_radius_px"] + 1,) * 2)
        # Rounded tangent offsets can coincide; accumulate weights rather than overwrite them.
        np.add.at(kernel, tuple((tangent_offsets + FEATURES["line_kernel_radius_px"]).T), 1 / len(tangent_offsets))
        center_intensity = ndimage.convolve(image, kernel, mode="nearest")
        # Offset the comparison lines across the tangent to measure local contrast.
        normal_offset = np.rint(FEATURES["flank_offset_px"] * np.array([tangent[1], -tangent[0]])).astype(int)
        left_intensity = ndimage.shift(center_intensity, normal_offset, order=0, mode="nearest")
        right_intensity = ndimage.shift(center_intensity, -normal_offset, order=0, mode="nearest")
        # Both flanks must be brighter; a one-sided anatomical edge is less convincing.
        maximum_response = np.maximum(maximum_response, np.minimum(left_intensity, right_intensity) - center_intensity)
    return maximum_response


def extract_pixel_features(image: np.ndarray, temporal_background: np.ndarray) -> np.ndarray:
    """Construct the ordered 44-channel descriptor for one frame.

    Parameters
    ----------
    image : ndarray
        Two-dimensional image in the 8-bit intensity scale, represented numerically.
    temporal_background : ndarray
        Pixelwise background estimate in the same scale and shape.

    Returns
    -------
    ndarray
        Float32 array of shape (height, width, 44), ordered according to the
        feature catalog. Coordinates are normalized by the image dimensions.
    """
    # Dark arrivals produce positive change relative to the temporal tissue estimate.
    difference = temporal_background - image
    line_response = dark_line_response(image)
    row, column = np.indices(image.shape)
    # Coordinates are dimensionless location priors; their contribution is tested separately.
    # The first eight channels combine location, intensity, change and line evidence.
    channels = [row / image.shape[0], column / image.shape[1], image, difference, line_response,
                backend().maximum_filter(line_response, FEATURES["ridge_max_window"]), ndimage.gaussian_filter(line_response, FEATURES["ridge_smoothing_scales"][0]),
                ndimage.gaussian_filter(line_response, FEATURES["ridge_smoothing_scales"][1])]
    # Multiple scales distinguish thin structures from broad anatomical variation.
    # Scale-squared normalization makes Laplacian responses more comparable across scales.
    for scale in FEATURES["analysis_scales"]:
        channels.extend([image - ndimage.gaussian_filter(image, scale),
                         -ndimage.gaussian_laplace(image, scale) * scale**2,
                         ndimage.gaussian_filter(difference, scale)])
    # First derivatives encode local slopes; second and mixed derivatives encode curvature.
    derivatives = [tuple(order) for order in FEATURES["derivative_orders"]]
    for scale in FEATURES["derivative_scales"]:
        channels.extend(ndimage.gaussian_filter(image, scale, order=order) for order in derivatives)
    # Reverse the signed change so the dark-line operator detects positive motion ridges.
    temporal_line_response = dark_line_response(-difference)
    channels.extend([temporal_line_response, backend().maximum_filter(temporal_line_response, FEATURES["ridge_max_window"]),
                     ndimage.gaussian_filter(temporal_line_response, FEATURES["ridge_smoothing_scales"][0]), ndimage.gaussian_filter(temporal_line_response, FEATURES["ridge_smoothing_scales"][1])])
    for scale in FEATURES["derivative_scales"]:
        channels.extend(ndimage.gaussian_filter(difference, scale, order=order) for order in derivatives)
    # The catalog and ablation indices depend on this channel order. Float32 limits storage.
    return np.stack(channels, axis=-1).astype(np.float32)


def build_feature_maps(frames: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Estimate the 80th-percentile image-only temporal background and build aligned descriptors and ridge maps for each frame. Retrospective use of all image intensities is intentional and must be disclosed.

    Parameters
    ----------
    frames : ndarray
        Normalized grayscale stack (frames, height, width) in time order.

    Returns
    -------
    tuple
        Per-frame float32 arrays of shape (height, width, 44) and ridge maps for
        sampling.
    """
    # Estimate a retrospective tissue background from all frames; no annotations enter this estimate.
    # Ridge sampling thresholds are calibrated to the 8-bit intensity scale.
    images_8bit = np.rint(frames * 255)
    # A high temporal percentile favors bright tissue when a dark tool changes position.
    temporal_background = np.percentile(images_8bit, FEATURES["temporal_background_percentile"], axis=0)
    feature_maps = [extract_pixel_features(image, temporal_background) for image in images_8bit]
    training_ridges = [dark_line_response(image) for image in images_8bit]
    return feature_maps, training_ridges
