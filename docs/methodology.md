# Technical  methodology 

## 1. Data and target definition

The acquisition contains ten 512 × 512 frames and two manual tracings per frame. Dark annotation values below 128 form the guidewire and microcatheter union. A radius-two circular dilation defines a tolerant reference mask. Its purpose is to allow a small tracing-width difference, not to represent a calibrated instrument diameter. Report this convention whenever reporting overlap; the result is not strict agreement with the undilated tracing. Raw class counts, overlap, dilated counts, intensity statistics, decoded-image hashes and duplicates are exposed in `data_audit.csv`. A duplicate image would require review before interpreting held-out performance.

The model learns foreground as a Boolean class. Binary PNGs encode instrument as 0 and background as 1, exactly as the evaluation functions expect. Fluoroscopy is scaled by 255, while the feature extractor uses rounded 8-bit intensities. OpenCV reads the acquisition with an equivalence guard for TIFF channel and intensity handling.

## 2. Classical experiments: decisions from the acquisition

The instrument appears darker than nearby tissue. To isolate changes, smooth each image with a Gaussian (sigma 1 pixel), apply a second-order Butterworth low-pass filter (cutoff 0.25 cycles per pixel), then stretch intensities between the 0th and 90th percentiles. Subtract each prepared image from prepared frame 201. Dilate the difference with a disk of radius 2 pixels and stretch it between the 10th and 100th percentiles. Keep responses strictly above 0.10, apply binary opening with the same disk and retain eight-connected components at least 22 pixels wide or tall. The trials below build up these steps cumulatively, so their scores do not isolate every parameter independently.

| Stage or alternative | Mean Dice | Mean IoU | Interpretation |
|---|---:|---:|---|
| Difference only | 0.001 | 0.000 | Unscaled change is insufficient |
| Contrast stretching | 0.199 | 0.119 | Normalization helps reveal changes |
| Spatial Gaussian | 0.387 | 0.258 | Smoothing improves downstream overlap |
| FFT low-pass | 0.403 | 0.273 | Additional gain after spatial smoothing |
| Fixed threshold | 0.416 | 0.280 | Highest Dice among the three thresholding candidates |
| Otsu | 0.412 | 0.295 | Higher IoU but many more false responses, as reflected by SAD |
| Gaussian mixture | 0.385 | 0.249 | Lower overlap and higher pixel error than fixed threshold |
| Fixed + component filtering | 0.501 | 0.352 | Improved overlap after rejecting short responses |

These are recorded, rounded nine-frame means. Fixed threshold (0.10) is selected for its observed Dice and lower SAD (6,831.556 versus 37,336.667 for Otsu and 23,975.778 for GMM), not because adaptive thresholds are generally inferior. Otsu operates on the floating-point histogram to avoid quantization. The radius-two footprint removes isolated responses. An eight-connected component is retained by maximum bounding-box extent rather than area, because a useful instrument can be thin but long.

The span sweep provides a concrete trade-off: 22 pixels yields mean Dice 0.501, minimum Dice 0.083, and 22,472 false positives, compared with 57,109 false positives without span filtering (60.7% fewer). Although 35 pixels achieves mean Dice 0.521, its minimum Dice is zero. The choice of 22 protects against the observed complete miss in a difficult frame; this is a retrospective, acquisition-specific design decision.

## 3. Feature design and learning

The 44 channels describe normalized location (2), appearance (23) and retrospective temporal evidence (19). The exact ordering is available in `feature_catalog.csv`. Intensity and directional dark-line features represent narrow dark structures, multi-scale high-pass and Gaussian derivatives describe local changes, and temporal features highlight departures from the tissue estimate. Location provides a spatial prior, which may help in this acquisition but can introduce position dependence. The 80th-percentile background uses all images without annotations; this is a retrospective design, not an online or unseen-patient protocol.

Extra Trees handles nonlinear relationships between heterogeneous feature channels without feature scaling. The study uses 32 trees, minimum leaf size 3 and seed 626. These are fixed study settings, not the result of a documented hyperparameter optimization. All positive pixels and sampled hard/background negatives (nearby 3,000, dark 6,000, general 10,000 per training frame) address foreground sparsity. Sampling is with replacement and negative groups may overlap; this is not a class-frequency estimate.

Five consecutive two-frame test folds hold out the pair and exclude its immediately neighboring frames from supervised training. All test annotations are reserved for evaluation in their fold. The exact train/test/guard roles are exported in `validation_folds.csv`. Because the background estimate uses the complete image sequence and design decisions were made on this acquisition, these scores are descriptive within-acquisition results, not an independent estimate of generalization.

To measure feature contributions without introducing new data or changing the production model, run `python -m experiments.feature_ablation`. The fixed classifier, sampling, folds and decoder are used for intensity, appearance, appearance with coordinates, all 44 channels and all channels without coordinates. The experiment reuses extracted features and reports classification/tracing time only. Its results are exploratory; no feature group is assumed superior and the deployed configuration does not automatically change.

## 4. Continuous path reconstruction

A probability map does not guarantee a connected instrument. The decoder smooths probabilities, selects an entry near the lower edge, explores short 3-pixel steps across 36 headings and limits turning. Beam width 12 retains several promising paths; accumulated evidence, turn penalties and repeated-segment checks control path selection. A circular dilation produces the final mask. This inductive bias targets a continuous lower-edge entry, not arbitrary geometry or multiple independent trajectories. The selected path is not a calibrated physical trajectory.

The new `paired_method_analysis.csv` compares the classical mask, the same held-out probabilities thresholded at 0.5, and the traced masks on nine common frames. The threshold is a fixed descriptive comparator, not a tuned competitor. This isolates the decoder's contribution without additional training. Its metrics can be reproduced from the included acquisition archive.

## 5. Metric protocol

| Measure | Purpose and interpretation |
|---|---|
| Dice / IoU | Foreground overlap; suitable for sparse instruments; closely related rather than independent evidence |
| Precision / recall | False detections versus missed annotated pixels |
| clDice | Harmonic mean of predicted-skeleton precision and reference-skeleton coverage; sensitive to centerline agreement |
| Centerline coverage | Fraction of the reference skeleton covered by the predicted foreground |
| HD95 / ASSD | Symmetric boundary distance in pixels; HD95 is the maximum of the two directed 95th percentiles, ASSD is the pooled mean of both directions |
| Component count | Eight-connected fragments; a single component does not prove correct topology |
| SAD, MAE, SSE, MSE | Binary-mask pixel disagreements; SAD and SSE coincide for binary masks |
| PSNR / SNR | Supplemental pixel-error measures; background dominance makes them secondary to foreground overlap |
| Runtime | Median warmed-up operator measurements; full-run timing includes processing and export |

Report means, minima and population standard deviation (`ddof=0`) across frames, not across pixels. Empty/empty masks have overlap and structural scores of one by convention. One-sided empty predictions receive zero overlap/centerline agreement and undefined boundary distances; report the number of valid distances and empty masks instead of substituting zero. All new structural metrics use the tolerant annotation convention. No physical spacing is supplied, so distances are in pixels.

## 6. Fair comparison and evidence

The learned method has recorded mean Dice 0.8819 over ten frames. The classical background method is evaluated on the nine subsequent frames. On those same nine frames, the recorded per-frame scores give approximately 0.5007 versus 0.8764 Dice (+0.3757 absolute). These are computed from rounded records. This is not a statistical significance claim: frames are dependent, and there is only one acquisition. Report frame 221 (Dice 0.8180) and frame 291 (1,225 mismatched pixels) as review priorities, without attributing causes until inspecting the images.

The additional audit, structural measures and ablation outputs require the actual archive; the repository contains no invented values for them. Software fixtures are used only for tests, not scientific evidence.
