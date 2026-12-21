# Medical Instrument Segmentation · Figures

[Project overview](../README.md) · [Results](results.md) · [All figures](../outputs/figures/) · [Frame reviews](../outputs/review/) · [Recorded demo](../outputs/video/demo.gif)

[Frame comparisons](#frame-comparisons) · [Error overlays](#error-overlays) · [Method comparison](#method-comparison) · [Processing steps](#processing-steps)

## Frame comparisons

Each review shows the original image, enhanced image, manual tracing, prediction and error overlay. **Green** marks correctly detected instrument pixels, **orange** marks false positives and **blue** marks missed instrument pixels.

### Frame 221

![Frame 221 from the original fluoroscopic image to the error overlay](../outputs/review/frame_221_review.png)

Frame 221 has the lowest Dice score in the sequence (0.8180), with 562 mismatched pixels.

### Frame 291

![Frame 291 showing the traced instruments and the location of prediction errors](../outputs/review/frame_291_review.png)

Frame 291 has more mismatched pixels (1,225) but a higher Dice score (0.8487). Dice measures overlap relative to the sizes of the two masks.

### All ten frames

Select a frame to inspect its full-resolution review. [Download the measurements](../outputs/tables/frame_metrics.csv).

| Frame | Dice | Mismatched pixels |
|---|---:|---:|
| [201](../outputs/review/frame_201_review.png) | 0.9319 | 149 |
| [211](../outputs/review/frame_211_review.png) | 0.9317 | 149 |
| [221](../outputs/review/frame_221_review.png) | 0.8180 | 562 |
| [231](../outputs/review/frame_231_review.png) | 0.8889 | 423 |
| [241](../outputs/review/frame_241_review.png) | 0.8831 | 493 |
| [251](../outputs/review/frame_251_review.png) | 0.8472 | 826 |
| [261](../outputs/review/frame_261_review.png) | 0.8835 | 764 |
| [271](../outputs/review/frame_271_review.png) | 0.8784 | 889 |
| [281](../outputs/review/frame_281_review.png) | 0.9079 | 733 |
| [291](../outputs/review/frame_291_review.png) | 0.8487 | 1,225 |

![Segmentation metrics across frames](../outputs/figures/04_temporal_metrics.png)

## Error overlays

Compare the classical segmentation trials using the same color key as the frame reviews.

| Processing stage | Overlay gallery |
|---|---|
| Motion and contrast | [Frame difference](../outputs/figures/trial_difference_only.png) · [Contrast stretching](../outputs/figures/trial_contrast_stretching.png) |
| Smoothing | [Spatial Gaussian](../outputs/figures/trial_spatial_gaussian.png) · [FFT low-pass](../outputs/figures/trial_fft_low-pass.png) |
| Segmentation | [Fixed threshold](../outputs/figures/trial_fixed_threshold.png) · [Otsu](../outputs/figures/trial_otsu.png) · [Gaussian mixture](../outputs/figures/trial_gaussian_mixture.png) |
| Post-processing | [Fixed threshold with component filtering](../outputs/figures/trial_fixed_threshold_plus_component_filtering.png) |

[Trial metrics](../outputs/tables/trial_metrics.csv) · [Component span analysis](../outputs/tables/span_analysis.csv)

## Method comparison

Frame 201 serves as the classical background reference. The paired comparison uses the nine remaining frames.

![Paired comparison of segmentation methods](../outputs/figures/02_paired_comparison.png)

[Paired scores](../outputs/tables/paired_method_analysis.csv) · [Feature ablation](../outputs/experiments/features/feature_summary.csv)

## Processing steps

[Grayscale preparation](../outputs/figures/01_grayscale_preparation.png) · [Method diagram](images/approach-comparison.svg) · [Technical methodology](methodology.md)

Open the side-by-side comparisons for each frame pair.

[201 and 211](../outputs/figures/03_frames_201_211.png) · [221 and 231](../outputs/figures/03_frames_221_231.png) · [241 and 251](../outputs/figures/03_frames_241_251.png) · [261 and 271](../outputs/figures/03_frames_261_271.png) · [281 and 291](../outputs/figures/03_frames_281_291.png)
