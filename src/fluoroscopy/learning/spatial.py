"""Single-image instrument segmentation with reusable spatial features.

Need: infer a mask without an annotated sequence or a temporal background.
Approach: train Extra Trees on appearance descriptors only, excluding location
and temporal channels; use a rotation-augmented training set.
Workflow: normalize intensity, extract 23 appearance features, estimate pixel
scores in bounded chunks and filter small isolated foreground components.
The model is experimental and does not assume a particular entry direction.
"""
from pathlib import Path
from hashlib import sha256
import json

import cv2
import joblib
import numpy as np
from scipy import ndimage
from sklearn.ensemble import ExtraTreesClassifier
import sklearn

from fluoroscopy.backends import backend, use_backend
from fluoroscopy.config import PROJECT_ROOT, FEATURES
from fluoroscopy.learning.features import dark_line_response
from fluoroscopy.learning.feature_catalog import FEATURE_NAMES, FEATURE_GROUPS

MODEL_DIR = PROJECT_ROOT / "models" / "spatial"
INDICES = FEATURE_GROUPS["appearance"]
CHANNELS = [FEATURE_NAMES[i] for i in INDICES]
THRESHOLD = .5
MIN_COMPONENT = 12


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Stretch finite grayscale intensities to the 8-bit analysis scale."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite grayscale image.")
    low, high = np.percentile(image, [1, 99])
    if high <= low:
        low, high = image.min(), image.max()
    if high <= low:
        return np.zeros_like(image)
    return np.clip((image-low)*255/(high-low), 0, 255)


def appearance_features(image: np.ndarray) -> np.ndarray:
    """Reuse the established appearance channels without temporal or position inputs."""
    image = normalize_image(image)
    # Allocate only the appearance channels, in the established catalog order.
    result = np.empty((*image.shape, len(CHANNELS)), dtype=np.float32)
    with use_backend("opencv"):
        ridge = dark_line_response(image)
        result[..., 0] = image
        result[..., 1] = ridge
        result[..., 2] = backend().maximum_filter(ridge, FEATURES["ridge_max_window"])
        result[..., 3] = ndimage.gaussian_filter(ridge, FEATURES["ridge_smoothing_scales"][0])
        result[..., 4] = ndimage.gaussian_filter(ridge, FEATURES["ridge_smoothing_scales"][1])
        index = 5
        for scale in FEATURES["analysis_scales"]:
            result[..., index] = image - ndimage.gaussian_filter(image, scale)
            result[..., index+1] = -ndimage.gaussian_laplace(image, scale)*scale**2
            index += 2
        for scale in FEATURES["derivative_scales"]:
            for order in FEATURES["derivative_orders"]:
                result[..., index] = ndimage.gaussian_filter(image, scale, order=tuple(order))
                index += 1
    assert index == len(CHANNELS)
    return result


def fit_spatial_model(pairs, *, rotations=(0, 1, 2, 3)) -> ExtraTreesClassifier:
    """Fit a bounded, deterministic pixel classifier from image and Boolean-mask pairs.

    Foreground labels are True; rotation augmentation applies to training only.
    Empty foreground images contribute background examples.
    """
    rng = np.random.default_rng(626)
    features, targets = [], []
    for image, mask in pairs:
        mask = np.asarray(mask, dtype=bool)
        if image.shape != mask.shape:
            raise ValueError("Training image and annotation dimensions differ.")
        for turn in rotations:
            rotated, label = np.rot90(image, turn), np.rot90(mask, turn)
            data = appearance_features(rotated).reshape(-1, len(CHANNELS))
            positive = np.flatnonzero(label.ravel())
            negative = np.flatnonzero(~label.ravel())
            nearby = cv2.dilate(label.astype(np.uint8), np.ones((21,21), np.uint8)).astype(bool) & ~label
            hard = np.flatnonzero(nearby.ravel())
            pools = [(positive, 1500), (hard, 1500), (negative, 3500)]
            indices = np.concatenate([rng.choice(pool, min(len(pool), size), replace=False)
                                      for pool, size in pools if len(pool)])
            features.append(data[indices])
            targets.append(label.ravel()[indices])
    if not features or np.unique(np.concatenate(targets)).size != 2:
        raise ValueError("Training requires both foreground and background pixels.")
    model = ExtraTreesClassifier(n_estimators=32, max_depth=18, min_samples_leaf=4,
                                 random_state=626, n_jobs=2)
    model.fit(np.concatenate(features), np.concatenate(targets))
    model.n_jobs = 1
    return model


def predict_image(model: ExtraTreesClassifier, image: np.ndarray,
                  threshold: float = THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """Return foreground scores and an orientation-independent Boolean mask.

    Scores are not calibrated clinical confidence. No annotation is consumed.
    """
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between zero and one.")
    if np.ptp(image) == 0:
        return np.zeros(image.shape, np.float32), np.zeros(image.shape, bool)
    data = appearance_features(image).reshape(-1, len(CHANNELS))
    probability = np.concatenate([model.predict_proba(data[i:i+32768])[:, 1]
                                  for i in range(0, len(data), 32768)]).reshape(image.shape)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (probability >= threshold).astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_COMPONENT
    keep[0] = False
    return probability.astype(np.float32), keep[labels]


def save_model(model: ExtraTreesClassifier, directory: Path, report: dict) -> None:
    """Persist the trained estimator with its immutable feature and version contract."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.joblib"
    joblib.dump(model, path, compress=3)
    metadata = {**report, "channels": CHANNELS, "sklearn_version": sklearn.__version__,
                "threshold": THRESHOLD, "sha256": sha256(path.read_bytes()).hexdigest()}
    (directory / "manifest.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


def load_spatial_model(directory: Path = MODEL_DIR) -> tuple[ExtraTreesClassifier, dict]:
    """Load only the repository-controlled model after checking its integrity."""
    metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / "model.joblib"
    if (metadata["channels"] != CHANNELS or metadata["sklearn_version"] != sklearn.__version__
            or sha256(path.read_bytes()).hexdigest() != metadata["sha256"]):
        raise ValueError("Model version, feature contract or checksum does not match.")
    # Never deserialize an uploaded model; this file is supplied by the project.
    model = joblib.load(path)
    if not isinstance(model, ExtraTreesClassifier) or model.n_features_in_ != len(CHANNELS):
        raise ValueError("Unexpected model type or feature count.")
    return model, metadata
