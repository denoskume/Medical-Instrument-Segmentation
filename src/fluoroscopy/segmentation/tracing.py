"""Continuous instrument reconstruction from held-out probabilities.

Problem
-------
Independent pixel decisions can form fragmented lines and isolated false
positives, even when the instrument follows a continuous trajectory.

Approach
--------
Search from the lower image edge using a bounded beam of paths. Reward
instrument evidence and penalize weak responses, sharp turns and repeated
traversal. This imposes a geometry prior specific to the acquisition.

Workflow
--------
Smooth probability evidence, select an entry column, expand and prune
hypotheses, rasterize the strongest path and apply a circular dilation. A path
with no positive accumulated evidence yields an empty instrument mask.
"""
import numpy as np
from scipy import ndimage

from fluoroscopy.config import disk_footprint, TRACING
from fluoroscopy.backends import backend


def trace_instrument(score_map: np.ndarray) -> np.ndarray:
    """Decode a continuous instrument from a probability map.

    Parameters
    ----------
    score_map : ndarray
        Two-dimensional held-out probability of the instrument class.

    Returns
    -------
    ndarray
        Boolean instrument mask obtained by rasterizing and dilating the
        best path. An empty path produces an all-False mask.

    Notes
    -----
    The lower-edge entry, limited heading changes and finite beam width are
    geometry and computational assumptions specific to this acquisition.
    """
    height, width = score_map.shape
    # A light blur suppresses isolated probability peaks before path expansion.
    evidence = ndimage.gaussian_filter(score_map, TRACING["evidence_sigma"])
    # The acquisition has a lower-border entry; average a band to avoid a single noisy pixel.
    start_column = np.argmax(evidence[-TRACING["entry_band"]:].mean(axis=0))
    entry_point = np.array([height - float(TRACING["entry_margin_px"]), float(start_column)])
    # Quantize heading at 10-degree intervals and advance three pixels per step.
    angles = np.arange(TRACING["headings"]) * 2 * np.pi / TRACING["headings"]
    step_vectors = TRACING["step_pixels"] * np.column_stack([np.sin(angles), np.cos(angles)])
    # Each hypothesis records accumulated evidence, position, heading and point history.
    hypotheses = [(0., entry_point, TRACING["initial_heading"], [entry_point])]
    best_score, best_path = 0., []
    for _ in range(TRACING["max_steps"]):
        successor_states = {}
        for cumulative_score, position, heading, path_history in hypotheses:
            candidates = position + step_vectors
            # Limit direction changes to 20 degrees per step; abrupt turns are less plausible.
            for turn_offset in TRACING["allowed_turns"]:
                next_heading = (heading + turn_offset) % len(angles)
                candidate_point = candidates[next_heading]
                row, column = np.rint(candidate_point).astype(int)
                if not (0 <= row < height and 0 <= column < width):
                    continue
                # Allow crossing the loop, but avoid scoring the same segment repeatedly.
                if len(path_history) > TRACING["min_history_for_overlap"]:
                    earlier_points = np.asarray(path_history[:-TRACING["recent_points_to_ignore"]])
                    overlaps = np.flatnonzero(
                        np.sum((earlier_points - candidate_point)**2, axis=1)
                        < TRACING["overlap_radius_px"]**2
                    )
                    if any(
                        abs(np.dot(
                            earlier_points[overlap_index] - earlier_points[overlap_index - 1],
                            step_vectors[next_heading],
                        )) > TRACING["overlap_alignment_threshold"]
                        for overlap_index in overlaps if overlap_index > 0
                    ):
                        continue
                # The offset discourages paths through weak evidence. Linear and quadratic
                # turning penalties favor smooth curvature while permitting bends.
                next_score = (
                    cumulative_score + evidence[row, column]
                    - TRACING["score_offset"]
                    - TRACING["turn_penalty"] * abs(turn_offset)
                    - TRACING["quadratic_turn_penalty"] * turn_offset**2
                )
                if next_score < best_score - TRACING["pruning_margin"]:
                    continue
                # Coarse state keys merge near-equivalent positions/headings, limiting redundancy.
                state_key = (
                    row // TRACING["state_position_bin_px"],
                    column // TRACING["state_position_bin_px"],
                    next_heading // TRACING["state_heading_bin"],
                )
                if state_key not in successor_states or successor_states[state_key][0] < next_score:
                    successor_states[state_key] = (
                        next_score, candidate_point, next_heading,
                        path_history + [candidate_point],
                    )
        if not successor_states:
            break
        # Retain only the most promising paths at each expansion, not every possible path.
        hypotheses = sorted(successor_states.values(), key=lambda item: -item[0])[:TRACING["beam_width"]]
        if hypotheses[0][0] > best_score:
            best_score, best_path = hypotheses[0][0], hypotheses[0][3]

    # Track the strongest path at any depth, so weak continuation does not force extra pixels.
    centerline = np.zeros_like(score_map, dtype=bool)
    for start_point, end_point in zip(best_path, best_path[1:]):
        pixels = np.rint(np.linspace(start_point, end_point, TRACING["raster_samples_per_step"])).astype(int)
        centerline[pixels[:, 0], pixels[:, 1]] = True
    # A circular footprint turns the one-pixel trajectory into the scoring-width mask.
    return backend().binary_dilation(centerline, structure=disk_footprint)


def decode_masks(tool_scores: list[np.ndarray], frame_numbers: tuple[int, ...]) -> np.ndarray:
    """Apply the same decoder to every held-out probability map. Export labels as uint8 (0 instrument, 1 background) and record connected component counts.

    Parameters
    ----------
    tool_scores : list
        Held-out probability maps with high values indicating instrument pixels.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.

    Returns
    -------
    ndarray
        Stack of traced uint8 masks in input order, 0 for instrument and 1 for
        background.
    """
    output_masks = np.stack([(~trace_instrument(scores)).astype(np.uint8) for scores in tool_scores])
    for number, encoded_mask in zip(frame_numbers, output_masks):
        components = backend().count_components(encoded_mask == 0)
        print(f"Frame {number}: {components} predicted instrument component(s)")
    return output_masks
