# Single-image segmentation

## Need

The 44-feature retrospective study needs multiple frames and annotations. New images must be segmented without training or annotations at inference time.

## Approach

The additional model uses the existing 23 appearance descriptors, excludes coordinates and temporal channels, stretches image contrast using the 1st and 99th percentiles and augments training by quarter-turn rotations. Extra Trees predicts a binary instrument score; a fixed threshold and small-component removal produce the mask without a lower-border entry prior. This is a separate model, not the existing 88.19% Dice experiment.

## Data and validation

The initial estimator uses the ten existing frames. A pilot check trains on the first six, guards the following two and evaluates the last two, then fits the deployment model on all ten. This is **same-acquisition** evaluation only. The training script also supports a CSV manifest of authorized independent acquisitions with columns image, mask, acquisition, split, foreground (white or black). Each acquisition belongs to only one of train, val or test; duplicate decoded images are rejected. External datasets such as CathAction require compliance with their access conditions. External performance remains unmeasured until authorized data are available.

## Execution

Train with `python scripts/train_spatial_model.py` or supply `--manifest path/to/manifest.csv`. The output contains model.joblib, manifest.json and evaluation.csv. Only repository-controlled artifacts are loaded; model integrity, feature names and scikit-learn version are checked. Live Segmentation accepts new grayscale PNG, TIFF and JPEG images, optionally a matching binary ground truth mask for a single image. Prediction is independent of the reference mask. It is a research prototype and not intended for clinical use.

CathAction: https://airvlab.github.io/cathaction/docs/segmentation/


## External candidate training

The pilot is kept unchanged. For an authorized dataset, prepare a CSV with
`image,mask,acquisition,split,foreground`, with paths relative to the CSV.
Use the same acquisition ID for all sequences from a subject when subject
identity is available. The train, val and test groups must be disjoint.
For masks encoded as 0=background, 1 and 2=instrument, use `labels_1_2`
(PNG or NumPy .npy). This produces a combined binary instrument mask.

```bash
python scripts/train_external_spatial_model.py --manifest data/processed/external_manifest.csv --output models/external_candidate
```

The script audits all pairs without retaining full images in RAM, rejects
exact decoded-image duplicates and acquisition overlap, and samples training
frames across acquisition groups. Its default budget is 300 training images
and 150,000 sampled pixels. It selects a threshold on validation only and
evaluates the test set afterward, using equal acquisition weights. By default
all validation and test images are evaluated; an explicit `--eval-images`
cap produces a documented, deterministic subsample.

Outputs include model.joblib, manifest.json, evaluation.csv,
acquisition_metrics.csv, validation_thresholds.csv and selected_pairs.csv.
Keep data, paths and candidate artifacts private until redistribution rights
are checked. The manifest's acquisition IDs must come from verified metadata;
the audit cannot infer patient identity or detect all near-duplicate frames.

The candidate is not automatically deployed. Compare held-out metrics and
inspect false positives, missed structures, and domain-specific failure
cases before replacing the pilot. Never tune parameters on the test set.
CathAction requires its download form and license agreement. No external
training or performance claim is made by the code addition alone.
