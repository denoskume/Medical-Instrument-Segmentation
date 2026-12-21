"""Classical motion-based instrument segmentation.

Problem
-------
Establish an interpretable baseline before using supervised learning.

Hypothesis
----------
Newly visible dark instruments cause a positive background-minus-current
intensity difference. Noise reduction and local morphology should improve its
spatial coherence.

Approach
--------
Evaluate successive preprocessing stages, fixed/Otsu/mixture thresholds and
component extents on the nine subsequent frames. A 22-pixel span retains
nonzero Dice on all nine while reducing spurious pixels.

Workflow
--------
Prepare motion maps, segment, sweep the component span, then reconstruct the
selected baseline. Frame 201 is not a motion test frame.

Conventions
-----------
Boolean True marks instrument pixels. Exported uint8 masks encode the
instrument as 0 and background as 1. A fixed threshold selects responses
strictly above the cutoff, so a tie remains background.
"""
import numpy as np
from scipy import ndimage
from sklearn.mixture import GaussianMixture

from fluoroscopy.config import FIXED_THRESHOLD, GAUSSIAN_SIGMA, RANDOM_SEED, MINIMUM_SPAN, disk_footprint, PROCESSING, SPAN_CANDIDATES
from fluoroscopy.processing.preprocessing import stretch_contrast, compute_normalized_differences, filter_in_frequency_domain
from fluoroscopy.evaluation.metrics import measure_mask_errors
from fluoroscopy.backends import backend


def threshold_masks(motion_maps: list[np.ndarray]) -> list[np.ndarray]:
    """Convert normalized motion evidence to exported binary masks. Evidence above the fixed threshold becomes instrument label 0.

    Parameters
    ----------
    motion_maps : list
        Normalized motion responses in acquisition order.

    Returns
    -------
    list
        uint8 masks with 0 above the threshold and 1 elsewhere.
    """
    return [(~backend().threshold(motion_map, FIXED_THRESHOLD)).astype(np.uint8) for motion_map in motion_maps]


def compute_otsu_threshold(motion_map: np.ndarray) -> float:
    """Return the threshold maximizing between-class variance over 256 bins of the floating-point motion response. Constant inputs return their sole intensity.

    Parameters
    ----------
    motion_map : ndarray
        Finite two-dimensional response with higher values indicating movement.

    Returns
    -------
    float
        Selected bin center, or the sole intensity for a constant map.

    Raises
    ------
    ValueError
        The map is empty or contains nonfinite intensities.
    """
    if not motion_map.size or not np.isfinite(motion_map).all():
        raise ValueError("Otsu requires a nonempty, finite motion map.")
    if motion_map.min() == motion_map.max():
        return motion_map.min()
    counts, edges = np.histogram(motion_map, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    # Each histogram boundary is a candidate threshold; cumulative sums score all splits in one pass.
    lower_count = np.cumsum(counts)[:-1]
    upper_count = motion_map.size - lower_count
    lower_sum = np.cumsum(counts * centers)[:-1]
    # Both endpoint bins are occupied because the histogram spans the observed range.
    lower_mean = lower_sum / lower_count
    upper_mean = (np.dot(counts, centers) - lower_sum) / upper_count
    between_class_variance = lower_count.astype(float) * upper_count * (lower_mean - upper_mean) ** 2
    return centers[np.argmax(between_class_variance)]


def segment_with_gaussian_mixture(motion_map: np.ndarray) -> np.ndarray:
    """Fit two intensity components and return the Boolean mask belonging to the brighter motion-response component.

    Parameters
    ----------
    motion_map : ndarray
        Finite two-dimensional response with higher values indicating movement.

    Returns
    -------
    ndarray
        Boolean membership of the higher-mean component. Constant maps yield all
        False.

    Raises
    ------
    ValueError
        The map is empty or contains nonfinite intensities.
    """
    if not motion_map.size or not np.isfinite(motion_map).all():
        raise ValueError("Gaussian mixture requires a nonempty, finite motion map.")
    if motion_map.min() == motion_map.max():
        return np.zeros_like(motion_map, dtype=bool)
    # Scikit-learn expects one row per pixel and one column for its motion intensity.
    intensities = motion_map.reshape(-1, 1)
    model = GaussianMixture(n_components=2, random_state=RANDOM_SEED).fit(intensities)
    # Component IDs are arbitrary. The brighter mean identifies the movement response.
    foreground_component = np.argmax(model.means_[:, 0])
    return model.predict(intensities).reshape(motion_map.shape) == foreground_component


def segment_motion_map(motion_map: np.ndarray) -> dict[str, np.ndarray]:
    """Compare three segmentation rules after the configured morphological cleanup. Each returned mask uses True for instrument.

    Parameters
    ----------
    motion_map : ndarray
        Finite two-dimensional response with higher values indicating movement.

    Returns
    -------
    dict
        Boolean masks by method. Fixed and Otsu open the foreground. The mixture
        method opens the background before inversion.
    """
    fixed_mask = backend().threshold(motion_map, FIXED_THRESHOLD)
    otsu_mask = backend().threshold(motion_map, compute_otsu_threshold(motion_map))
    mixture_mask = segment_with_gaussian_mixture(motion_map)
    # Opening the complement fills small gaps in the mixture foreground.
    return {
        "Fixed threshold": backend().binary_opening(fixed_mask, structure=disk_footprint),
        "Otsu": backend().binary_opening(otsu_mask, structure=disk_footprint),
        "Gaussian mixture": ~backend().binary_opening(~mixture_mask, structure=disk_footprint,
                                                     border_value=1),
    }


def enhance_difference(prepared_reference: np.ndarray, prepared_frame: np.ndarray) -> np.ndarray:
    """Strengthen local positive motion responses using a circular grayscale dilation and percentile normalization.

    Parameters
    ----------
    prepared_reference : ndarray
        Filtered and contrast-stretched background image.
    prepared_frame : ndarray
        Current frame prepared using the same settings as the reference.

    Returns
    -------
    ndarray
        Dilated and normalized reference-minus-current response.
    """
    difference = prepared_reference - prepared_frame
    local_maxima = backend().grey_dilation(difference, footprint=disk_footprint)
    return stretch_contrast(local_maxima, *PROCESSING["difference_percentiles"])


def retain_extended_components(instrument_mask: np.ndarray, minimum_span: int) -> np.ndarray:
    """Keep components whose horizontal or vertical extent meets the pixel-span criterion. Area alone would penalize slender instruments.

    Parameters
    ----------
    instrument_mask : ndarray
        Boolean foreground before component selection.
    minimum_span : int
        Minimum bounding width or height in pixels, inclusive.

    Returns
    -------
    ndarray
        Boolean foreground remaining after the bounding-span test.
    """
    return backend().retain_components(instrument_mask, minimum_span)


def prepare_fluoroscopy_frame(frame: np.ndarray) -> np.ndarray:
    """Apply the selected spatial, frequency and contrast processing in the evaluated order.

    Parameters
    ----------
    frame : ndarray
        One grayscale frame with intensities in [0, 1].

    Returns
    -------
    ndarray
        Smoothed, low-pass filtered intensities stretched to [0, 1].
    """
    # Smooth local noise and attenuate high spatial frequencies before enhancing contrast.
    smoothed = ndimage.gaussian_filter(frame, sigma=GAUSSIAN_SIGMA, mode="nearest")
    band_limited = filter_in_frequency_domain(smoothed, cutoff=PROCESSING["butterworth_cutoff"])
    return stretch_contrast(band_limited, *PROCESSING["intensity_percentiles"])


def detect_moving_instruments(current_frame: np.ndarray, prepared_reference: np.ndarray) -> np.ndarray:
    """Segment a current frame against a prepared background and return a uint8 mask with 0 for instrument.

    Parameters
    ----------
    current_frame : ndarray
        Normalized image before smoothing and contrast adjustment.
    prepared_reference : ndarray
        Filtered and contrast-stretched background image.

    Returns
    -------
    ndarray
        uint8 mask with 0 for retained instrument pixels and 1 for background.
    """
    prepared_current = prepare_fluoroscopy_frame(current_frame)
    # Background minus current highlights a newly arrived dark instrument.
    # Dilation links neighboring responses; the percentile stretch sets their common scale.
    motion_response = enhance_difference(prepared_reference, prepared_current)
    above_threshold = backend().threshold(motion_response, FIXED_THRESHOLD)
    # Opening removes small isolated responses. Save tools as 0 and background as 1.
    instrument_pixels = backend().binary_opening(above_threshold, structure=disk_footprint)
    return (~retain_extended_components(instrument_pixels, MINIMUM_SPAN)).astype(np.uint8)


def run_classical_experiments(frames, manual_masks, report_trial, report_span=None):
    """Evaluate the controlled classical processing sequence.

    Purpose
    -------
    Measure which preprocessing and component filters preserve the instrument.

    Experimental Design
    -------------------
    Build the motion response cumulatively, then compare three thresholds on the
    same maps. Sweep component spans on fixed-threshold masks. Use the
    configured span for the final output. Frame 201 supplies the background and
    is excluded from paired scoring.

    Parameters
    ----------
    frames : ndarray
        Normalized acquisition images in temporal order.
    manual_masks : ndarray
        Binary scoring masks, with 0 denoting instrument.
    report_trial : callable
        Receives the name and complete prediction sequence for each experiment.
    report_span : callable, optional
        Receives each tested extent and corresponding masks.

    Returns
    -------
    ndarray
        Selected classical baseline. The first frame has no relative motion.
    """
    # Establish the simplest motion baseline before adding any enhancement.
    raw_differences = [frames[0] - frame for frame in frames]
    report_trial("Difference only", threshold_masks(raw_differences))

    # Contrast normalization tests whether acquisition intensity spread hides motion.
    contrast_frames = [stretch_contrast(frame, *PROCESSING["intensity_percentiles"]) for frame in frames]
    report_trial("Contrast stretching", threshold_masks(compute_normalized_differences(contrast_frames)))

    # Evaluate Gaussian smoothing in isolation before introducing the frequency filter.
    spatial_frames = [ndimage.gaussian_filter(frame, sigma=GAUSSIAN_SIGMA, mode="nearest")
                      for frame in frames]
    spatial_contrast = [stretch_contrast(frame, *PROCESSING["intensity_percentiles"]) for frame in spatial_frames]
    report_trial("Spatial Gaussian", threshold_masks(compute_normalized_differences(spatial_contrast)))

    filtered_frames = [stretch_contrast(filter_in_frequency_domain(frame, cutoff=PROCESSING["butterworth_cutoff"]), *PROCESSING["intensity_percentiles"])
                       for frame in spatial_frames]
    report_trial("FFT low-pass", threshold_masks(compute_normalized_differences(filtered_frames)))

    # Give all three thresholding alternatives the same prepared motion maps.
    candidate_masks = {}
    for prepared_frame in filtered_frames:
        motion_map = enhance_difference(filtered_frames[0], prepared_frame)
        for method, tool_pixels in segment_motion_map(motion_map).items():
            candidate_masks.setdefault(method, []).append((~tool_pixels).astype(np.uint8))
    for method, predictions in candidate_masks.items():
        report_trial(method, predictions)

    # Fixed threshold has the strongest observed Dice among the three threshold rules.
    # Span filtering then evaluates removal of isolated responses without rejecting thin tools.
    baseline_masks = candidate_masks["Fixed threshold"]
    print("Span (px) | False-positive pixels | True-positive pixels | Mean Dice | Lowest Dice")
    for span in SPAN_CANDIDATES:
        filtered = [(~retain_extended_components(mask == 0, span)).astype(np.uint8)
                    for mask in baseline_masks]
        detected = np.stack(filtered[1:]) == 0
        target = manual_masks[1:] == 0
        dice = [measure_mask_errors(mask, reference)["Dice"]
                for mask, reference in zip(filtered[1:], manual_masks[1:])]
        print(f"{span:9d} | {np.sum(detected & ~target):21d} | {np.sum(detected & target):20d} | "
              f"{np.mean(dice):9.3f} | {min(dice):11.3f}")
        if report_span is not None:
            report_span(span, filtered)
        if span == MINIMUM_SPAN:
            cleaned_masks = filtered

    report_trial("Fixed threshold + component filtering", cleaned_masks)

    # Independently apply the selected operational path and verify it reproduces the sweep.
    prepared_reference = prepare_fluoroscopy_frame(frames[0])
    classical_masks = np.stack([detect_moving_instruments(frame, prepared_reference) for frame in frames])
    assert classical_masks.shape == frames.shape and np.isin(classical_masks, [0, 1]).all()
    assert np.array_equal(classical_masks, cleaned_masks)
    assert classical_masks[0].all()

    return classical_masks
