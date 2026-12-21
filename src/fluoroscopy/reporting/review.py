"""Offline frame review and acquisition provenance.

Problem
-------
Support inspection of every predicted instrument and document the inputs,
parameters and output hashes for reproducible review.

Approach
--------
Render image, annotation, prediction and error overlay together; provide a
reader worksheet and bind saved review state to the run manifest.

Workflow
--------
Produce frame galleries, collect quantitative descriptors, hash masks, write
metadata and generate the self-contained HTML reader interface. Review
findings are human-entered observations, not clinical validation.
"""
import csv
import hashlib
import json
from pathlib import Path
from string import Template
import cv2
import platform
from importlib.metadata import version
import matplotlib.pyplot as plt
import numpy as np

from fluoroscopy.config import (FIXED_THRESHOLD, GAUSSIAN_SIGMA, RADIUS_PIXELS,
                                 MINIMUM_SPAN, PIPELINE_SETTINGS, MODEL_SETTINGS, REVIEW,
                                 CLASSIFIER, FEATURES, TRACING, PROCESSING, EXPERIMENT_SETTINGS)


def export_review(output_dir, frame_numbers, frames, display_frames, manual_masks, output_masks, frame_results, mask_directory, validation_folds, display_window, archive_digest):
    """Produce local frame review panels, a human-review worksheet and a manifest containing acquisition identity, model settings and output hashes.

    Parameters
    ----------
    output_dir : Path
        Run directory for tables and generated artifacts.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    frames : ndarray
        Normalized grayscale stack (frames, height, width) in time order.
    display_frames : ndarray
        Contrast-enhanced images for inspection only.
    manual_masks : ndarray
        Reference masks in scoring format, 0 for instrument and 1 for
        background.
    output_masks : ndarray
        Predictions in acquisition order, 0 for instrument and 1 for background.
    frame_results : list
        Unrounded per-frame measurements in acquisition order.
    mask_directory : Path
        Directory containing the verified binary PNG files.
    validation_folds : list
        Training and test frame IDs for each held-out split.
    display_window : array_like
        Common intensity bounds used to prepare the review images.
    archive_digest : str
        SHA-256 identifying the source archive.
    """
    review_directory = output_dir / "review"
    review_directory.mkdir(exist_ok=True)
    review_rows = []
    html_sections = []
    mask_digests = {}
    for index, number in enumerate(frame_numbers):
        target = manual_masks[index] == 0
        detected = output_masks[index] == 0
        enhanced = display_frames[index]
        # Distinguish foreground agreement, false positives and missed pixels at their actual positions.
        errors = np.repeat(enhanced[:, :, None], 3, axis=2)
        errors[target & detected] = [0.3, 1, 0.3]
        errors[~target & detected] = [1, 0.55, 0.1]
        errors[target & ~detected] = [0.1, 0.75, 1]
        role = "Background reference" if index == 0 else "Subsequent frame"
        figure, axes = plt.subplots(1, 5, figsize=(15, 3), constrained_layout=True)
        for axis, view, title in zip(axes, [frames[index], enhanced, manual_masks[index], output_masks[index], errors],
                                     ["Original", "Enhanced", "Manual tracing", "Predicted mask", "Error overlay"]):
            axis.imshow(view, cmap="gray", vmin=0, vmax=1)
            axis.set_title(title)
            axis.set_axis_off()
        image_name = f"frame_{number}_review.png"
        figure.savefig(review_directory / image_name, dpi=120, bbox_inches="tight")
        plt.close(figure)
        missed = np.count_nonzero(target & ~detected)
        spurious = np.count_nonzero(detected & ~target)
        score = frame_results[index]["Dice"]
        review_rows.append({"frame": number, "role": role, "dice": round(score, 4),
                            "missed_pixels": missed, "false_positive_pixels": spurious,
                            "review_status": "Pending human review", "visibility": "",
                            "reviewer_findings": "", "reviewer": "", "review_date": ""})
        html_sections.append(f'<section id="f{number}"><h2>Frame {number} · {role}</h2>'
                             f'<img src="{image_name}" alt="Original, enhanced, manual tracing, prediction and error overlay">'
                             f'<p>Dice {score:.3f} · Missed {missed:,} pixels · False positives {spurious:,} pixels</p></section>')
        mask_path = mask_directory / f"mask_{number}.png"
        # Link each exported file to the manifest so later review can verify its integrity.
        mask_digests[mask_path.name] = hashlib.sha256(mask_path.read_bytes()).hexdigest()

    with (review_directory / "reader_template.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=review_rows[0].keys())
        writer.writeheader()
        writer.writerows(review_rows)
    # Record the values consumed by the numerical pipeline, not a second parameter list.
    manifest = {
        "prediction_method": "ExtraTrees + continuous path",
        "validation_folds": validation_folds,
        "temporal_background_percentile": FEATURES["temporal_background_percentile"],
        "tree_count": CLASSIFIER["n_estimators"],
        "prediction_jobs": CLASSIFIER["prediction_jobs"],
        "model_seed": CLASSIFIER["random_state"],
        "beam_width": TRACING["beam_width"],
        "path_score_offset": TRACING["score_offset"],
        "entry_assumption": "lower image edge",
        "classical_baseline_min_span": MINIMUM_SPAN,
        "minimum_component_span_px": MINIMUM_SPAN,
        "component_connectivity": 8,
        "display_window": display_window.tolist(),
        "display_gamma": REVIEW["gamma"],
        "display_local_contrast_gain": REVIEW["detail_gain"],
        "display_local_sigma_px": REVIEW["local_background_sigma"],
        "task": "Offline retrospective technical evaluation",
        "input_sha256": archive_digest,
        "frame_numbers": frame_numbers,
        "reference_frame": frame_numbers[0],
        "shape": list(frames.shape),
        "threshold": FIXED_THRESHOLD,
        "gaussian_sigma_px": GAUSSIAN_SIGMA,
        "butterworth_cutoff_cycles_per_pixel": PROCESSING["butterworth_cutoff"],
        "morphology_radius_px": RADIUS_PIXELS,
        "intensity_percentiles": PROCESSING["intensity_percentiles"],
        "difference_percentiles": PROCESSING["difference_percentiles"],
        "tool_label": 0,
        "background_label": 1,
        "mask_sha256": mask_digests,
        "settings": {"pipeline": PIPELINE_SETTINGS, "model": MODEL_SETTINGS,
                     "experiments": EXPERIMENT_SETTINGS},
        "software": {package: version(package) for package in
                     ["numpy", "scipy", "matplotlib", "scikit-learn", "pandas", "scikit-image"]},
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
    }
    (review_directory / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Keep the worksheet completely offline: embed the static presentation assets.
    # The draft key binds observations to both the source and the actual predictions.
    navigation = " · ".join(f'<a href="#f{number}">{number}</a>' for number in frame_numbers)
    run_key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    case_data = json.dumps({"rows": review_rows, "run": run_key}, default=int)
    template_directory = Path(__file__).with_name("templates")
    template = Template((template_directory / "reader.html").read_text(encoding="utf-8"))
    page = template.substitute(
        styles=(template_directory / "reader.css").read_text(encoding="utf-8"),
        script=(template_directory / "reader.js").read_text(encoding="utf-8"),
        navigation=navigation,
        sections="\n".join(html_sections),
        case_data=case_data,
    )
    (review_directory / "index.html").write_text(page, encoding="utf-8")
    print(f"Prepared {len(review_rows)} review entries and verified mask hashes for the run manifest.")
