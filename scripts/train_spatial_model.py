"""Train and evaluate a reusable single-image segmentation estimator."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from fluoroscopy.backends import use_backend
from fluoroscopy.config import DEFAULT_ARCHIVE
from fluoroscopy.data.loader import discover_frame_numbers, load_fluoroscopy_sequence
from fluoroscopy.data.spatial_inputs import decode_image, decode_mask
from fluoroscopy.evaluation.metrics import measure_mask_errors
from fluoroscopy.evaluation.structural_metrics import measure_structure
from fluoroscopy.learning.spatial import fit_spatial_model, predict_image, save_model


def evaluate(model, pairs) -> list[dict]:
    """Score only the supplied held-out images, without using masks for inference."""
    rows = []
    for name, image, target in pairs:
        _, predicted = predict_image(model, image)
        p, t = (~predicted).astype(np.uint8), (~target).astype(np.uint8)
        rows.append({"image": name, **measure_mask_errors(p,t), **measure_structure(p,t)})
    return rows


def load_manifest(path: Path) -> dict:
    """Load authorized data with acquisition-disjoint train, validation and test splits."""
    rows = pd.read_csv(path, dtype=str).fillna("")
    required = {"image", "mask", "acquisition", "split", "foreground"}
    if not required <= set(rows) or not set(rows.split) <= {"train", "val", "test"}:
        raise ValueError("Invalid training manifest.")
    if rows.acquisition.eq("").any() or rows.groupby("acquisition").split.nunique().max() != 1:
        raise ValueError("Acquisition leakage or missing acquisition identifier.")
    if set(rows.split) != {"train", "val", "test"}:
        raise ValueError("Independent train, validation and test acquisitions are required.")
    result = {key: [] for key in ("train", "val", "test")}
    hashes = set()
    for row in rows.itertuples(index=False):
        image_path = (path.parent / row.image).resolve()
        mask_path = (path.parent / row.mask).resolve()
        payload = image_path.read_bytes()
        digest = sha256(payload).hexdigest()
        image = decode_image(payload)
        pixel_digest = sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
        if digest in hashes or pixel_digest in hashes:
            raise ValueError("Duplicate image in manifest.")
        hashes.update([digest,pixel_digest])
        target = decode_mask(mask_path.read_bytes(), image.shape, row.foreground)
        result[row.split].append((row.image, image, target))
    return result


def main() -> None:
    """Train a pilot or use an explicitly supplied external acquisition manifest."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/spatial"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.manifest:
        split = load_manifest(args.manifest)
        model = fit_spatial_model([(im, mask) for _, im, mask in split["train"]])
        rows = [dict(split=key, **row) for key in ("val","test") for row in evaluate(model,split[key])]
        report = {"scope":"external research dataset", "training_images":len(split["train"]),
                  "validation_images":len(split["val"]), "test_images":len(split["test"]),
                  "independent_acquisition_test":True,
                  "source_sha256":sha256(args.manifest.read_bytes()).hexdigest()}
    else:
        with use_backend("opencv"):
            numbers = discover_frame_numbers(DEFAULT_ARCHIVE)
            images, masks = load_fluoroscopy_sequence(DEFAULT_ARCHIVE, numbers)
        # A temporal guard separates the pilot check; this is still the same acquisition.
        pilot = fit_spatial_model(zip(images[:6], masks[:6]))
        rows = [dict(split="same_acquisition_holdout", **row) for row in
                evaluate(pilot, [(str(n), im, mask) for n,im,mask in zip(numbers[-2:], images[-2:], masks[-2:])])]
        model = fit_spatial_model(zip(images, masks))
        report = {"scope":"single acquisition pilot", "training_images":len(images),
                  "pilot_training_frames":list(numbers[:6]), "pilot_guard_frames":list(numbers[6:-2]),
                  "pilot_test_frames":list(numbers[-2:]), "independent_acquisition_test":False,
                  "source_sha256":sha256(DEFAULT_ARCHIVE.read_bytes()).hexdigest()}
    scores = pd.DataFrame(rows)
    scores.to_csv(args.output / "evaluation.csv", index=False)
    report["evaluation"] = {name: {metric: float(group[metric].mean()) for metric in ("Dice","IoU","clDice")}
                            for name,group in scores.groupby("split")}
    save_model(model,args.output,report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
