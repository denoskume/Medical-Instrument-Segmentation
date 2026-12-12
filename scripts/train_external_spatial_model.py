"""Train an independent-image candidate on authorized, acquisition-disjoint data.

The original 44-feature study and deployed pilot are not modified.
The CSV contract is image,mask,acquisition,split,foreground. For categorical
NumPy masks, set foreground=labels_1_2 to merge guidewire and catheter.
Use subject-level acquisition identifiers where a subject has several sequences.
"""
from argparse import ArgumentParser
from collections import defaultdict, deque
from hashlib import sha256
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from fluoroscopy.data.spatial_inputs import decode_image, decode_mask
from fluoroscopy.evaluation.metrics import measure_mask_errors
from fluoroscopy.evaluation.structural_metrics import measure_structure
from fluoroscopy.learning.spatial import (
    CHANNELS, MIN_COMPONENT, appearance_features, predict_image, save_model,
)

SEED = 626
THRESHOLDS = (0.25, 0.35, 0.45, 0.5, 0.55, 0.65, 0.75)


def read_pair(root, row):
    image = decode_image((root / row.image).read_bytes())
    path = root / row.mask
    if row.foreground == "labels_1_2":
        if path.suffix.lower() == ".npy":
            labels = np.load(path, allow_pickle=False)
        else:
            labels = decode_image(path.read_bytes())
        if labels.shape != image.shape or not np.isin(labels, [0, 1, 2]).all():
            raise ValueError(f"Invalid categorical mask: {row.mask}")
        mask = labels > 0
    else:
        mask = decode_mask(path.read_bytes(), image.shape, row.foreground)
    return image, mask


def audit_manifest(path):
    """Validate every pair without retaining full images in RAM."""
    frame = pd.read_csv(path, dtype=str).fillna("")
    required = ["image", "mask", "acquisition", "split", "foreground"]
    if not set(required).issubset(frame) or frame[required].eq("").any().any():
        raise ValueError("Missing manifest fields.")
    if set(frame.split) != {"train", "val", "test"}:
        raise ValueError("Train, validation and test splits are mandatory.")
    if (frame.groupby("acquisition").split.nunique() != 1).any():
        raise ValueError("Acquisition leakage.")
    if not set(frame.foreground) <= {"white", "black", "labels_1_2"}:
        raise ValueError("Unsupported mask convention.")
    seen = set()
    for row in frame.itertuples(index=False):
        image, mask = read_pair(path.parent, row)
        digest = sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate decoded image: {row.image}")
        seen.add(digest)
    return frame


def select_rows(frame, limit, seed=SEED):
    """Round-robin across acquisition groups rather than favoring long videos."""
    rng = np.random.default_rng(seed)
    groups = []
    for _, group in frame.groupby("acquisition", sort=True):
        rows = list(group.itertuples(index=False))
        groups.append(deque(rows[i] for i in rng.permutation(len(rows))))
    rng.shuffle(groups)
    active = deque(groups)
    selected = []
    while active and len(selected) < limit:
        group = active.popleft()
        selected.append(group.popleft())
        if group:
            active.append(group)
    return selected


def train(root, rows, max_pixels=150_000):
    """Use a global pixel budget and fixed two-way rotation augmentation."""
    if not rows or max_pixels < 4 * len(rows):
        raise ValueError("Pixel budget too small for selected training images.")
    rng = np.random.default_rng(SEED)
    budget = max_pixels // (2 * len(rows))
    features, targets = [], []
    for row in rows:
        image, mask = read_pair(root, row)
        for turn in (0, 1):
            im, label = np.rot90(image, turn), np.rot90(mask, turn)
            data = appearance_features(im).reshape(-1, len(CHANNELS))
            positive = np.flatnonzero(label.ravel())
            nearby = cv2.dilate(label.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            hard = np.flatnonzero((nearby & ~label).ravel())
            other = np.flatnonzero((~nearby & ~label).ravel())
            quotas = (budget // 3, budget // 3, budget - 2 * (budget // 3))
            parts = [rng.choice(pool, min(len(pool), quota), replace=False)
                     for pool, quota in zip((positive, hard, other), quotas)
                     if len(pool) and quota]
            if parts:
                indices = np.concatenate(parts)
                features.append(data[indices])
                targets.append(label.ravel()[indices])
    if not features:
        raise ValueError("No training pixels.")
    x, y = np.concatenate(features), np.concatenate(targets)
    if np.unique(y).size != 2:
        raise ValueError("Both background and instrument classes are required.")
    model = ExtraTreesClassifier(n_estimators=64, max_depth=20,
                                 min_samples_leaf=4, random_state=SEED, n_jobs=2)
    model.fit(x, y)
    model.n_jobs = 1
    return model, len(y)


def threshold_mask(score, threshold):
    """Match the deployed orientation-independent component filter."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (score >= threshold).astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_COMPONENT
    keep[0] = False
    return keep[labels]


def choose_threshold(model, root, rows):
    """Tune on validation only, with each acquisition weighted equally."""
    records = []
    for row in rows:
        image, truth = read_pair(root, row)
        score, _ = predict_image(model, image)
        for threshold in THRESHOLDS:
            mask = threshold_mask(score, threshold)
            denominator = int(mask.sum()) + int(truth.sum())
            dice = 2 * np.count_nonzero(mask & truth) / denominator if denominator else 1.0
            records.append({"acquisition": row.acquisition, "threshold": threshold, "Dice": dice})
    table = pd.DataFrame(records)
    means = table.groupby(["threshold", "acquisition"]).Dice.mean().groupby("threshold").mean()
    # Deterministic tie break favors proximity to the original threshold.
    best = max(means.index, key=lambda t: (means.loc[t], -abs(t - .5), -t))
    return float(best), means.rename("acquisition_mean_dice").reset_index()


def evaluate(model, root, rows, threshold):
    for row in rows:
        image, truth = read_pair(root, row)
        _, mask = predict_image(model, image, threshold)
        p, t = (~mask).astype(np.uint8), (~truth).astype(np.uint8)
        yield {"image": row.image, "acquisition": row.acquisition,
               **measure_mask_errors(p, t), **measure_structure(p, t)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-images", type=int, default=300)
    parser.add_argument("--pixels", type=int, default=150_000)
    parser.add_argument("--eval-images", type=int, default=0,
                        help="Per split cap; 0 evaluates the complete split.")
    args = parser.parse_args()
    if args.train_images < 1 or args.pixels < 1 or args.eval_images < 0:
        parser.error("Invalid resource limits.")
    if args.output.exists():
        parser.error("Output must be a new directory; existing models are preserved.")
    root = args.manifest.parent
    frame = audit_manifest(args.manifest)
    train_rows = select_rows(frame[frame.split == "train"], args.train_images)
    val_rows = select_rows(frame[frame.split == "val"], args.eval_images or len(frame))
    test_rows = select_rows(frame[frame.split == "test"], args.eval_images or len(frame))
    model, pixels = train(root, train_rows, args.pixels)
    threshold, curve = choose_threshold(model, root, val_rows)
    scores = pd.DataFrame(dict(split=split, **record)
                          for split, rows in (("val", val_rows), ("test", test_rows))
                          for record in evaluate(model, root, rows, threshold))
    summary = scores.groupby(["split", "acquisition"])[["Dice", "IoU", "clDice"]].mean()
    report = {
        "scope": "external acquisition candidate",
        "training_images": len(train_rows),
        "validation_images": len(val_rows),
        "test_images": len(test_rows),
        "training_pixels": pixels,
        "independent_acquisition_test": True,
        "source_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "available_images": frame.split.value_counts().to_dict(),
        "evaluated_acquisitions": {split: len({row.acquisition for row in rows})
                                   for split, rows in (("train", train_rows),
                                                       ("val", val_rows), ("test", test_rows))},
        "evaluation": summary.groupby("split").mean().to_dict(orient="index"),
        "evaluation_weighting": "equal acquisition weights",
        "test_selection": "preselected by seed, no metric-based selection",
        "seed": SEED,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    save_model(model, args.output, report)
    manifest_path = args.output / "manifest.json"
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata["threshold"] = threshold
    manifest_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    curve.to_csv(args.output / "validation_thresholds.csv", index=False)
    scores.to_csv(args.output / "evaluation.csv", index=False)
    summary.to_csv(args.output / "acquisition_metrics.csv")
    pd.DataFrame([dict(row._asdict()) for row in train_rows + val_rows + test_rows]).to_csv(
        args.output / "selected_pairs.csv", index=False)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
