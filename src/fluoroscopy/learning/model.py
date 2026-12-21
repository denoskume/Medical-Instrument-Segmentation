"""Supervised pixel classification with guarded temporal validation.

Problem
-------
Learn instrument evidence while avoiding direct label leakage from adjacent
frames. Positive pixels are rare relative to background pixels.

Approach
--------
Use Extra Trees for nonlinear combinations of handcrafted features; retain all
instrument pixels and sample nearby, dark and general background. Hold out
consecutive pairs and exclude their immediate temporal neighbors.

Workflow
--------
Construct each fold, sample deterministically, fit the trees, predict the
held-out images in fixed tree order, record exact frame roles. The acquisition
is retrospective; this is not independent patient validation.
"""
from collections.abc import Sequence

import numpy as np
from fluoroscopy.config import CLASSIFIER, SAMPLING
from fluoroscopy.backends import backend
from sklearn.ensemble import ExtraTreesClassifier


def predict_held_out_pairs(
    feature_maps: Sequence[np.ndarray],
    training_targets: Sequence[np.ndarray],
    training_ridges: Sequence[np.ndarray],
    frame_numbers: Sequence[int],
    *,
    feature_indices: Sequence[int] | None = None,
) -> tuple[list[np.ndarray], list[dict]]:
    """Estimate instrument probabilities for every held-out temporal pair.

    Parameters
    ----------
    feature_maps : sequence of ndarray
        Per-frame arrays of shape (height, width, channels).
    training_targets : sequence of ndarray
        Boolean instrument annotations, used only in the training partition.
    training_ridges : sequence of ndarray
        Directional ridge responses used to sample difficult background pixels.
    frame_numbers : sequence of int
        Acquisition identifiers in temporal order.
    feature_indices : sequence of int, optional
        Ordered subset for controlled feature-family experiments.

    Returns
    -------
    probabilities : list of ndarray
        Held-out instrument probability map for each input frame.
    fold_manifest : list of dict
        Explicit training and test frame identifiers for every fold.

    Raises
    ------
    ValueError
        If inputs are misaligned, a guarded fold has no training frames,
        or a training frame lacks an instrument or required negative pool.
        Substituting another pool would change the sampling protocol.

    Notes
    -----
    Neighboring frames are excluded from supervised fitting. Parallel tree
    training is seeded; probability reduction is sequential for determinism.
    """
    count = len(feature_maps)
    if any(len(values) != count for values in (training_targets, training_ridges, frame_numbers)):
        raise ValueError("Provide one target, ridge map and frame number per feature map.")
    if count < 4:
        raise ValueError("Guarded pair validation requires at least four frames.")
    for number, features, target, ridge in zip(
        frame_numbers, feature_maps, training_targets, training_ridges, strict=True
    ):
        if features.ndim != 3 or features.shape[:2] != target.shape or ridge.shape != target.shape:
            raise ValueError(f"Frame {number} requires aligned features, target and ridge map.")
        if target.dtype != np.bool_:
            raise ValueError(f"Frame {number} requires a Boolean target with True for instrument.")
    # The complete feature set follows the same memory layout in every experiment.
    if feature_indices is not None and list(feature_indices) == list(range(feature_maps[0].shape[-1])):
        feature_indices = None
    # Store predictions by frame index, regardless of which fold generated them.
    probabilities = [None] * len(feature_maps)
    fold_manifest = []
    for first_test_index in range(0, len(feature_maps), 2):
        test_indices = list(range(first_test_index, min(first_test_index + 2, len(feature_maps))))
        # Exclude the test pair and its immediate neighboring frame on either side.
        training_indices = [
            frame_index for frame_index in range(len(feature_maps))
            if not first_test_index - 1 <= frame_index <= test_indices[-1] + 1
        ]
        training_samples, training_labels = [], []
        # Reset the seed for each fold so all feature subsets see the same sampled pixels.
        random_generator = np.random.default_rng(CLASSIFIER["random_state"])
        for index in training_indices:
            frame_features = feature_maps[index]
            instrument_pixels = training_targets[index]
            # Difficult negatives come from the tool neighborhood and dark tissue ridges.
            # This balances rare foreground evidence against visually similar background.
            nearby_tissue = (
                backend().maximum_filter(instrument_pixels, SAMPLING["neighborhood"])
                & ~instrument_pixels
            )
            dark_tissue = (training_ridges[index] > SAMPLING["ridge_threshold"]) & ~instrument_pixels
            # Keep every positive; replacement sampling retains the configured counts even
            # when a difficult-negative pool contains fewer distinct pixels.
            positives = np.flatnonzero(instrument_pixels)
            if not positives.size:
                raise ValueError(f"Frame {frame_numbers[index]} has no instrument pixels.")
            samples = [positives]
            # Pool order determines the seeded draw sequence across feature studies.
            for name, mask in (
                ("nearby_tissue", nearby_tissue),
                ("dark_tissue", dark_tissue),
                ("background", ~instrument_pixels),
            ):
                candidates = np.flatnonzero(mask)
                if SAMPLING[name] and not candidates.size:
                    raise ValueError(f"Frame {frame_numbers[index]} has no {name} candidates.")
                samples.append(random_generator.choice(candidates, SAMPLING[name]))
            sampled_pixel_indices = np.concatenate(samples)
            sampled_features = frame_features.reshape(-1, frame_features.shape[-1])[sampled_pixel_indices]
            if feature_indices is not None:
                sampled_features = sampled_features[:, feature_indices]
            training_samples.append(sampled_features)
            training_labels.append(instrument_pixels.ravel()[sampled_pixel_indices])
        # Randomized trees can model interactions between line, intensity and location
        # descriptors without assuming a linear separation of the two pixel classes.
        model = ExtraTreesClassifier(
            n_estimators=CLASSIFIER["n_estimators"],
            min_samples_leaf=CLASSIFIER["min_samples_leaf"],
            random_state=CLASSIFIER["random_state"],
            n_jobs=CLASSIFIER["training_jobs"],
        )
        model.fit(np.concatenate(training_samples), np.concatenate(training_labels))
        # Parallel fitting is seeded per tree. Accumulate prediction probabilities
        # in a fixed tree order so floating-point ties do not depend on thread timing.
        model.n_jobs = CLASSIFIER["prediction_jobs"]
        for index in test_indices:
            frame_features = feature_maps[index]
            pixel_features = frame_features.reshape(-1, frame_features.shape[-1])
            if feature_indices is not None:
                pixel_features = pixel_features[:, feature_indices]
            # Column 1 is the instrument class because Boolean training targets are ordered False, True.
            instrument_probabilities = model.predict_proba(pixel_features)[:, 1]
            probabilities[index] = instrument_probabilities.reshape(frame_features.shape[:2])
        # Persist IDs rather than offsets so reviewers can audit the temporal guard.
        fold_manifest.append({"test_frames": [frame_numbers[frame_index] for frame_index in test_indices],
                              "training_frames": [frame_numbers[frame_index] for frame_index in training_indices]})
    return probabilities, fold_manifest
