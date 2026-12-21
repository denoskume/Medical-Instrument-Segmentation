# Results

[Project overview](../README.md) · [Figures](figures.md) · [All result tables](../outputs/tables/)

## Overall Segmentation Performance

Results of the complete ML-based approach across all ten frames, including frame 201.

| Metric | Value |
|---|---:|
| Mean Dice | 0.8819 |
| Dice standard deviation | 0.0348 |
| Mean IoU | 0.7905 |
| Mean PSNR | 27.07 dB |

## Method Comparison

Frame 201 serves as the background reference, and the method comparison covers the nine remaining frames (211–291).

| Method | Dice | IoU | clDice |
|---|---:|---:|---:|
| Classical segmentation | 0.5007 | 0.3522 | 0.6396 |
| Extra Trees + thresholding | 0.8328 | 0.7173 | 0.8986 |
| Extra Trees + beam search | 0.8764 | 0.7814 | 0.9782 |

Adding beam search to pixel classification improves mask overlap and centerline agreement. Compared with classical segmentation, the complete approach increases mean Dice by 37.57 percentage points.

Explore the performance curves and individual frames in Streamlit: [Overview](https://medical-instrument-segmentation-v2.streamlit.app/?view=overview), [Segmentation](https://medical-instrument-segmentation-v2.streamlit.app/?view=segmentation) and [Analytics](https://medical-instrument-segmentation-v2.streamlit.app/?view=analytics).

[Detailed paired-method results](../outputs/tables/paired_method_analysis.csv)

## Feature Ablation Study

| Feature configuration | Mean Dice |
|---|---:|
| 1 feature | 0.0000 |
| 23 features | 0.4809 |
| 25 features | 0.7115 |
| 42 features without coordinates | 0.8255 |
| All 44 features | 0.8819 |

The complete feature configuration achieves the highest Dice score within the evaluated acquisition. Its probabilities and masks match the main pipeline exactly across all ten frames.

[Feature-family results](../outputs/experiments/features/feature_summary.csv) · [Equivalence checks](../outputs/experiments/features/complete_feature_equivalence.csv)

## Performance Benchmark

| Backend | Total execution time |
|---|---:|
| SciPy / NumPy | 99.05 s |
| OpenCV | 99.45 s |

OpenCV improves the execution time of several individual image processing operations. However, the complete pipeline has comparable execution times with both backends.

Execution times were measured on Windows and depend on the hardware and execution environment. Use [Streamlit — Benchmark](https://medical-instrument-segmentation-v2.streamlit.app/?view=benchmark) to measure operator execution times interactively.

[Recorded operator timings](../outputs/benchmarks/operator_summary.csv) · [Full backend comparison](../outputs/benchmarks/full_regression.json).

## Limitations and Future Work

- **Dataset size and diversity:** The dataset contains ten frames from a single acquisition. Future work could extend the evaluation to larger fluoroscopic datasets with varied anatomy, acquisition conditions and instrument trajectories.
- **Temporal processing:** Background estimation uses the complete image sequence. Adaptation to real-time processing would require a sequential background estimation method.
- **Path reconstruction:** Tracing assumes an instrument entry near the lower image edge. Additional evaluation is needed for different entry positions and multiple independent instrument paths.
- **Evaluation:** The reference masks use a two-pixel dilation tolerance, and geometric distances are measured in pixels. Further evaluation on independent acquisitions would help assess generalisation.
