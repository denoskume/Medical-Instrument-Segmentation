"""Scientific settings and spatial conventions.

Problem
-------
Use one parameter contract for experiments and deployment.

Approach
--------
Keep fixed acquisition settings in YAML and derive the circular footprint
once. A radius has equal meaning along both pixel axes.

Workflow
--------
Load settings, expose named constants, construct the footprint.
"""
from pathlib import Path
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_settings(filename: str) -> dict:
    """Read a workspace configuration; missing files are configuration errors.

    Parameters
    ----------
    filename : str
        YAML filename relative to the project configs directory.

    Returns
    -------
    dict
        Settings parsed from the YAML mapping.
    """
    with (PROJECT_ROOT / "configs" / filename).open(encoding="utf-8") as source:
        return yaml.safe_load(source)

PIPELINE_SETTINGS = read_settings("pipeline.yaml")
MODEL_SETTINGS = read_settings("model.yaml")
EXPERIMENT_SETTINGS = read_settings("experiments.yaml")
DEFAULT_ARCHIVE = PROJECT_ROOT / PIPELINE_SETTINGS["dataset"]
PROCESSING = PIPELINE_SETTINGS["processing"]
CLASSIFIER = MODEL_SETTINGS["classifier"]
SAMPLING = MODEL_SETTINGS["sampling"]
TRACING = MODEL_SETTINGS["tracing"]
FEATURES = MODEL_SETTINGS["features"]
REVIEW = PIPELINE_SETTINGS["review"]
FIXED_THRESHOLD = PROCESSING["fixed_threshold"]
GAUSSIAN_SIGMA = PROCESSING["gaussian_sigma"]
RADIUS_PIXELS = PROCESSING["morphology_radius_px"]
RANDOM_SEED = PROCESSING["mixture_seed"]
# A 22-pixel span is the strongest tested mean Dice with no zero-Dice frame.
MINIMUM_SPAN = PROCESSING["minimum_component_span"]
SPAN_CANDIDATES = PROCESSING["component_span_candidates"]
# A disk rather than a square avoids preferential expansion along diagonals.
offsets = np.arange(-RADIUS_PIXELS, RADIUS_PIXELS + 1)
disk_footprint = offsets[:, None] ** 2 + offsets[None, :] ** 2 <= RADIUS_PIXELS ** 2

# A selected span must be included in the documented experimental sweep.
if MINIMUM_SPAN not in SPAN_CANDIDATES:
    raise ValueError("The selected component span must occur in the experiment candidates.")
if CLASSIFIER["prediction_jobs"] != 1:
    raise ValueError("Sequential probability reduction is required for exact reproducibility.")
if not 0 <= TRACING["probability_threshold"] <= 1:
    raise ValueError("The probability threshold must be between zero and one.")
# The channel catalog and the ablation indices define a fixed 44-channel schema.
if (len(FEATURES["ridge_smoothing_scales"]) != 2 or
        len(FEATURES["analysis_scales"]) != 4 or
        len(FEATURES["derivative_scales"]) != 2 or
        len(FEATURES["derivative_orders"]) != 5):
    raise ValueError("The feature settings must retain the 44-channel schema.")
