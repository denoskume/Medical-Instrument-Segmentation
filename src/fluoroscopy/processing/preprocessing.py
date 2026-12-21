"""Spatial and frequency-domain intensity preparation.

Need: accentuate dark, slender instruments without amplifying unrelated
anatomical structures or introducing intensity-scale differences.
Approach: use percentile stretching, Gaussian smoothing and a Butterworth
low-pass response for the classical motion detector. Review enhancement is
kept separate from numerical segmentation inputs.
Workflow: normalize intensity ranges, filter spatial frequencies, estimate
motion responses or prepare a common display window as required.
"""
import numpy as np
from fluoroscopy.config import PROCESSING, REVIEW
from scipy import ndimage


def prepare_review_image(frame: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Enhance a normalized frame for visual inspection using the supplied common intensity window. The returned array is not a model input."""
    lower, upper = window
    if upper <= lower:
        return frame.copy()
    # Boost local detail after light smoothing to limit amplification of pixel noise.
    smoothed = ndimage.gaussian_filter(frame, sigma=REVIEW["light_smoothing_sigma"])
    local_background = ndimage.gaussian_filter(smoothed, sigma=REVIEW["local_background_sigma"])
    detailed = smoothed + REVIEW["detail_gain"] * (smoothed - local_background)
    windowed = np.clip((detailed - lower) / (upper - lower), 0, 1)
    return windowed ** REVIEW["gamma"]


def stretch_contrast(image: np.ndarray, lower_percentile: float, upper_percentile: float) -> np.ndarray:
    """Map the selected percentile interval to [0, 1], clipping outliers. A constant range returns zeros rather than dividing by zero."""
    lower_bound, upper_bound = np.percentile(image, [lower_percentile, upper_percentile])
    # A constant intensity range contains no contrast to enhance.
    if upper_bound == lower_bound:
        return np.zeros_like(image)
    # Clip values outside the percentile bounds so rare extremes do not set the contrast scale.
    return np.clip((image - lower_bound) / (upper_bound - lower_bound), 0, 1)


def compute_normalized_differences(prepared_frames: list[np.ndarray]) -> list[np.ndarray]:
    """Subtract each prepared frame from the first and normalize the response using a common percentile rule. Positive values indicate newly dark structures."""
    return [stretch_contrast(prepared_frames[0] - current, *PROCESSING["difference_percentiles"])
            for current in prepared_frames]


def filter_in_frequency_domain(image: np.ndarray, cutoff: float = PROCESSING["butterworth_cutoff"]) -> np.ndarray:
    """Apply a second-order Butterworth low-pass filter to an image. Cutoff is in cycles per pixel; return the real part of the inverse FFT without intensity rescaling."""
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Butterworth cutoff must be finite and positive in cycles per pixel.")
    vertical = np.fft.fftfreq(image.shape[0])[:, None]
    horizontal = np.fft.fftfreq(image.shape[1])[None, :]
    squared_frequency = vertical**2 + horizontal**2
    # Second-order Butterworth low-pass response in unshifted FFT coordinates.
    gain = 1 / (1 + (squared_frequency / cutoff**2)**2)
    return np.fft.ifft2(np.fft.fft2(image) * gain).real
