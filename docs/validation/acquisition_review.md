# Acquisition validation review

## Evidence from the Windows V3 run

The ten-frame acquisition was processed successfully, with the recorded source SHA-256 and all displayed reference metrics matching. All 17 tests passed, including six Streamlit pages; three numerical warnings were emitted. The full backend benchmark passed 13 of 15 checks. Final traced masks were identical, but the fixed 0.5 probability comparator differed in frame 201 (one fewer false-positive pixel) and frame 221 (one additional false-negative pixel). These discrepancies affected 23 per-frame metric cells and five paired-summary cells. The complete-feature ablation differed in frame 251: SAD 859 instead of 826 and Dice 0.84101425 instead of 0.84720681.

### Feature-family results (V3, measured on the acquisition)

| Family | Channels | Mean Dice | Minimum Dice | Mean IoU | Classification and tracing (s) |
|---|---:|---:|---:|---:|---:|
| Intensity | 1 | 0.0000 | 0.0000 | 0.0000 | 9.1893 |
| Appearance | 23 | 0.4775 | 0.2678 | 0.3320 | 36.9396 |
| Appearance + coordinates | 25 | 0.6850 | 0.3669 | 0.5451 | 36.8228 |
| All features | 44 | 0.8813 | 0.8180 | 0.7896 | 32.1833 |
| Without coordinates | 42 | 0.8255 | 0.3929 | 0.7240 | 33.8083 |

These are exploratory within-acquisition results, not independent generalization evidence. The all-feature configuration must first reproduce the main run exactly before its quantitative advantage can be finalized. Timing excludes feature extraction.

The 60 operator checks were exact; median per-frame speedups included about 9.94x for binary dilation and 12.51x for binary opening. Fixed thresholding with the OpenCV conversion path was slower (approximately 0.05x). Complete runs took 99.35 s and 97.47 s, respectively, in a single comparison. These timings describe V3, not the revised implementation.

## Corrective action and acceptance criteria

The model uses a fixed random seed and parallel fitting, followed by ordered single-worker probability reduction. This avoids scheduler-dependent floating-point summation. The full feature configuration uses the same feature matrix path whether it is called by the main run or the ablation. The exact numerical cause of the acquisition discrepancies cannot be confirmed until the revised run has been measured. No probability rounding or relaxed mask comparison is used.

The fixed threshold uses a direct NumPy comparison. Nonfinite metrics retain their mathematical values and their population SD is undefined. Streamlit components use the width API.

Acceptance requires the recorded console values and source hash to match, all backend checks to pass (including probability maps and threshold masks), exact agreement between the complete-feature study and the pipeline, and a warning-free test run. If ordered prediction changes a recorded traced mask or metric, retain the previous evidence and investigate; do not silently replace the reference. The recorded medical values remain unchanged in the documentation. Software fixtures passed these new checks, but they do not establish acquisition equivalence. The medical archive must remain local.
