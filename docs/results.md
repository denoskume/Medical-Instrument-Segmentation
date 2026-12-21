# Results

[Project overview](../README.md) · [Figures](figures.md) · [All result tables](../outputs/tables/)

## Segmentation performance · 10 frames

| Metric | Value |
|---|---:|
| Mean Dice | 0.8819 |
| Dice standard deviation | 0.0348 |
| Mean IoU | 0.7905 |
| Mean PSNR | 27.07 dB |

[Frame metrics](../outputs/tables/frame_metrics.csv) · [Error overlays](figures.md#error-overlays)

## Method comparison · 9 frames (211–291)

| Method | Dice | IoU | clDice |
|---|---:|---:|---:|
| Classical segmentation | 0.5007 | 0.3522 | 0.6396 |
| Extra Trees + thresholding | 0.8328 | 0.7173 | 0.8986 |
| Extra Trees + beam search | 0.8764 | 0.7814 | 0.9782 |

[Detailed paired-method results](../outputs/tables/paired_method_analysis.csv)

## Feature ablation · 10 frames

| Feature configuration | Mean Dice |
|---|---:|
| 1 feature | 0.0000 |
| 23 features | 0.4809 |
| 25 features | 0.7115 |
| 42 features without coordinates | 0.8255 |
| All 44 features | 0.8819 |

[Feature-family results](../outputs/experiments/features/feature_summary.csv) · [Equivalence checks](../outputs/experiments/features/complete_feature_equivalence.csv)

## Execution time · Windows

| Backend | Total execution time |
|---|---:|
| SciPy / NumPy | 99.05 s |
| OpenCV | 99.45 s |

[Recorded operator timings](../outputs/benchmarks/operator_summary.csv) · [Full backend comparison](../outputs/benchmarks/full_regression.json)
