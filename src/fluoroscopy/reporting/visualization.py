"""Scientific figures for image and segmentation review.

Problem
-------
Quantitative scores require spatial context to reveal missing instrument
segments, false positives and preparation artifacts.

Approach
--------
Use consistent grayscale limits and error-overlay colors, retain frame
identifiers and use Matplotlib for reproducible static figures.

Workflow
--------
Render preparation, per-method galleries, paired predictions and sequence
metrics. Display enhancement never modifies evaluated masks.
"""
import matplotlib.pyplot as plt
import numpy as np


def finish_figure(figure, path, show=False):
    """Persist and close the figure to avoid accumulating memory across the sequence.

    Parameters
    ----------
    figure : Figure
        Matplotlib figure to save and close.
    path : Path
        Destination filename for the encoded output.
    show : bool, optional
        Display figures in addition to saving them when True.
    """
    figure.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(figure)


def show_preparation(frames, display_frames, frame_numbers, figure_dir, show=False):
    """Compare the unmodified final frame with its review-enhanced rendering.

    Parameters
    ----------
    frames : ndarray
        Normalized grayscale stack (frames, height, width) in time order.
    display_frames : ndarray
        Contrast-enhanced images for inspection only.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    figure_dir : Path
        Destination for generated figures.
    show : bool, optional
        Display figures in addition to saving them when True.
    """
    figure, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    for axis, image, title in zip(axes, [frames[-1], display_frames[-1]], ["Original", "Enhanced for review"]):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.set_axis_off()
    figure.suptitle(f"Grayscale preparation · frame {frame_numbers[-1]}")
    finish_figure(figure, figure_dir / "01_grayscale_preparation.png", show)


def show_trial(label, predictions, display_frames, frame_numbers, reference_masks, figure_dir, show=False):
    """Render a gallery of error overlays with stable colors and frame IDs for one classical experiment.

    Parameters
    ----------
    label : str
        Trial label used to identify the figure.
    predictions : sequence
        Trial masks aligned with frame IDs, 0 for instrument.
    display_frames : ndarray
        Contrast-enhanced images for inspection only.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    reference_masks : ndarray
        Manual annotations with True for instrument pixels.
    figure_dir : Path
        Destination for generated figures.
    show : bool, optional
        Display figures in addition to saving them when True.
    """
    # Keep the reference visible in the gallery even though it has no relative motion.
    columns = min(5, len(predictions))
    rows = (len(predictions) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(2.3 * columns, 2.4 * rows),
                                squeeze=False, constrained_layout=True)
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, frame, number, prediction, target in zip(
        axes.flat, display_frames, frame_numbers, predictions, reference_masks
    ):
        tool = prediction == 0
        overlay = np.repeat(frame[:, :, None], 3, axis=2)
        overlay[tool & target] = [0.3, 1, 0.3]
        overlay[tool & ~target] = [1, 0.55, 0.1]
        overlay[~tool & target] = [0.1, 0.75, 1]
        axis.imshow(overlay)
        axis.set_title(f"Frame {number}", fontsize=10)
    figure.suptitle(f"{label} · error overlays for all {len(predictions)} frames")
    finish_figure(figure, figure_dir / ("trial_" + label.lower().replace(" ", "_").replace("+", "plus") + ".png"), show)


def show_paired_comparison(frame_numbers, classical_masks, output_masks, manual_masks, figure_dir, show=False):
    """Compare the two segmentation methods and annotation on the same final frame.

    Parameters
    ----------
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    classical_masks : ndarray
        Motion-based predictions in scoring format and acquisition order.
    output_masks : ndarray
        Predictions in acquisition order, 0 for instrument and 1 for background.
    manual_masks : ndarray
        Reference masks in scoring format, 0 for instrument and 1 for
        background.
    figure_dir : Path
        Destination for generated figures.
    show : bool, optional
        Display figures in addition to saving them when True.
    """
    comparison_index = -1
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.7), constrained_layout=True)
    for axis, view, title in zip(axes, [classical_masks[comparison_index], output_masks[comparison_index],
                                       manual_masks[comparison_index]], ["Previous prediction", "Continuous trace", "Manual tracing"]):
        axis.imshow(view, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.set_axis_off()
    figure.suptitle(f"Held-out prediction · frame {frame_numbers[comparison_index]}")
    finish_figure(figure, figure_dir / "02_paired_comparison.png", show)


def show_frame_comparisons(first_index, last_index, display_frames, output_masks, manual_masks, frame_numbers, figure_dir, show=False):
    """Render a bounded group of frames with masks and guidance overlays.

    Parameters
    ----------
    first_index : int
        Zero-based first frame position to include.
    last_index : int
        Exclusive stop position in the frame sequence.
    display_frames : ndarray
        Contrast-enhanced images for inspection only.
    output_masks : ndarray
        Predictions in acquisition order, 0 for instrument and 1 for background.
    manual_masks : ndarray
        Reference masks in scoring format, 0 for instrument and 1 for
        background.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    figure_dir : Path
        Destination for generated figures.
    show : bool, optional
        Display figures in addition to saving them when True.
    """
    count = last_index - first_index
    figure, axes = plt.subplots(count, 3, figsize=(8, 2.4 * count), squeeze=False,
                                constrained_layout=True)
    for row, index in enumerate(range(first_index, last_index)):
        enhanced = display_frames[index]
        guidance = np.repeat(enhanced[:, :, None], 3, axis=2)
        guidance[:, :, 1][output_masks[index] == 0] = 1
        for axis, view, title in zip(axes[row], [output_masks[index], manual_masks[index], guidance],
                                     ["Prediction", "Manual mask", "Green-channel guidance"]):
            axis.imshow(view, cmap="gray", vmin=0, vmax=1)
            axis.set_title(f"{title} · {frame_numbers[index]}", fontsize=9)
            axis.set_axis_off()
    finish_figure(figure, figure_dir / f"03_frames_{frame_numbers[first_index]}_{frame_numbers[last_index - 1]}.png", show)


def show_temporal_metrics(frame_numbers, frame_results, figure_dir, show=False):
    """Plot complementary binary-mask errors against acquisition frame offsets.

    Parameters
    ----------
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    frame_results : list
        Unrounded per-frame measurements in acquisition order.
    figure_dir : Path
        Destination for generated figures.
    show : bool, optional
        Display figures in addition to saving them when True.
    """
    elapsed_frames = np.array(frame_numbers) - frame_numbers[0]
    figure, axes = plt.subplots(2, 2, figsize=(9, 5.5), constrained_layout=True)
    for axis, metric in zip(axes.flat, ["SAD", "MSE", "SNR (dB)", "PSNR (dB)"]):
        axis.plot(elapsed_frames, [result[metric] for result in frame_results], marker="o")
        axis.set(xlabel="Elapsed acquisition frames", ylabel=metric)
        axis.grid(alpha=0.25)
    finish_figure(figure, figure_dir / "04_temporal_metrics.png", show)
