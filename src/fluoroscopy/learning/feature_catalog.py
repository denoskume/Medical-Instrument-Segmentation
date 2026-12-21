"""Feature channel contract and controlled ablation families.

Problem
-------
The meaning of each model column must remain traceable across training,
validation and feature-family comparisons.

Approach
--------
Mirror the exact extraction order, then define fixed channel subsets that
isolate appearance, coordinates and temporal information.

Workflow
--------
Name all 44 channels, group their indices, use the same groups in experimental
training and tabular reports.
"""

from fluoroscopy.config import FEATURES

FEATURE_NAMES = ["row_fraction", "column_fraction", "intensity", "temporal_difference",
                 "dark_line", "dark_line_local_max", *[f"dark_line_gaussian_{scale}" for scale in FEATURES["ridge_smoothing_scales"]]]
for scale in FEATURES["analysis_scales"]:
    FEATURE_NAMES.extend([f"high_pass_{scale}", f"negative_log_{scale}", f"temporal_gaussian_{scale}"])
for scale in FEATURES["derivative_scales"]:
    FEATURE_NAMES.extend(f"intensity_derivative_{row}_{column}_{scale}" for row, column in FEATURES["derivative_orders"])
FEATURE_NAMES.extend(["temporal_dark_line", "temporal_dark_line_local_max", *[f"temporal_dark_line_gaussian_{scale}" for scale in FEATURES["ridge_smoothing_scales"]]])
for scale in FEATURES["derivative_scales"]:
    FEATURE_NAMES.extend(f"temporal_derivative_{row}_{column}_{scale}" for row, column in FEATURES["derivative_orders"])

# Nested families isolate coordinate, appearance and retrospective temporal information.
SPATIAL = [2, 4, 5, 6, 7] + [index for index in range(8, 20) if (index - 8) % 3 != 2] + list(range(20, 30))
FEATURE_GROUPS = {"intensity": [2], "appearance": sorted(SPATIAL), "appearance_coordinates": sorted([0, 1] + SPATIAL), "all_44": list(range(44)), "without_coordinates": list(range(2, 44))}
