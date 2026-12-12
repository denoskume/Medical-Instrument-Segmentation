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
