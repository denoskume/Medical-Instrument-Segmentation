# Medical Instrument Segmentation

**Computer Vision · Image Processing · Machine Learning · Medical Imaging**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green)](https://opencv.org/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-Extra%20Trees-orange)](https://scikit-learn.org/) [![Tests](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://medical-instrument-segmentation-v2.streamlit.app/) [![Release](https://img.shields.io/github/v/release/denoskume/Medical-Instrument-Segmentation)](https://github.com/denoskume/Medical-Instrument-Segmentation/releases/latest)

Segmentation and continuous tracing of **guidewires and microcatheters in fluoroscopic images** using classical image processing, Extra Trees classification, and beam search.

**[Explore the application](https://medical-instrument-segmentation-v2.streamlit.app/)** · **[Methodology](docs/methodology.md)** · **[Architecture](docs/architecture.md)**

---

## Project at a Glance

| Mean Dice | Mean IoU | Pixel-level features | Evaluation |
|:---:|:---:|:---:|:---:|
| **88.19%** | **79.05%** | **44** | **10 frames, one acquisition** |

The results above use a combined guidewire/microcatheter reference mask with a two-pixel dilation tolerance. The evaluation covers one fluoroscopic acquisition; generalization to other acquisitions has not been established.

The [interactive segmentation view](https://medical-instrument-segmentation-v2.streamlit.app/?view=segmentation) provides frame-by-frame comparisons of the images, annotations, and predicted masks.

## Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Experimental Protocol](#experimental-protocol)
- [Results](#results)
- [Application](#application)
- [Technologies and Structure](#technologies-and-structure)
- [Installation and Usage](#installation-and-usage)
- [Reproducibility](#reproducibility)
- [Limitations and Future Work](#limitations-and-future-work)
- [References and Credits](#references-and-credits)

---

## Overview

Guidewires and microcatheters appear as thin, low-contrast structures in fluoroscopic images. Noise, anatomical background, and the small proportion of instrument pixels make them difficult to segment. Pixel-level predictions can also break a continuous instrument into disconnected pieces.

This project explores how **appearance, spatial location, temporal changes, and geometric continuity** contribute to segmentation quality. I investigated two main approaches:

1. **Classical image processing:** motion-based enhancement, thresholding, and connected-component filtering.
2. **Machine learning and tracing:** handcrafted features, Extra Trees pixel classification, and beam search to reconstruct continuous instrument paths.

I compared these approaches using overlap and structural metrics, studied the contribution of feature groups, and benchmarked OpenCV against SciPy/NumPy implementations.

### Main challenges

| Challenge | Approach |
|---|---|
| Low contrast and image noise | Contrast stretching, Gaussian and Butterworth filtering |
| Background interference | Temporal subtraction and appearance features |
| Sparse foreground | Targeted positive and negative sampling |
| Disconnected predictions | Beam search path reconstruction |
| Temporal dependence | Guarded evaluation folds |
| Reproducibility | Fixed configurations, tests, and recorded numerical outputs |

## Dataset

The study uses **ten grayscale frames from a single fluoroscopic acquisition**, with separate manual guidewire and microcatheter tracings.

| Property | Value |
|---|---|
| Resolution | 512 × 512 pixels |
| Image format | PNG |
| Frame identifiers | 201, 211, …, 291 |
| Sampling interval | 10 frames |
| Instruments | Guidewire and microcatheter |
| Annotations | Two TIFF tracings per frame |
| Task | Binary foreground segmentation |
| Source | `data/raw/catheter.zip` |

### Reference masks

For each frame, I load both tracings, interpret annotation intensities below 128 as foreground, and combine them into one mask. A circular dilation with a **two-pixel radius** provides tolerance around the thin manual traces:

$$G_{\mathrm{ref}}=(G_{\mathrm{guidewire}}\cup G_{\mathrm{microcatheter}})\oplus B_2.$$

This dilation does not represent a measured instrument diameter. It defines the reference used for the reported segmentation metrics. Fluoroscopic intensities are normalized to `[0, 1]`; exported binary masks use 0 for instrument and 1 for background.

[Dataset documentation](data/README.md) · [Dataset view](https://medical-instrument-segmentation-v2.streamlit.app/?view=dataset)

## Methodology

### 1. Image preprocessing

The classical pipeline combines:

- **Gaussian smoothing:** $\sigma=1$ pixel.
- **Second-order Butterworth low-pass filtering:** cutoff $D_0=0.25$ cycles/pixel.
- **Contrast stretching:** from the 0th to the 90th intensity percentile, clipped to `[0, 1]`.
- **Background subtraction:** frame 201 is the reference, with $D_t=J_{201}-J_t$.
- **Motion-map enhancement:** grayscale dilation (radius 2 pixels), followed by stretching from the 10th to the 100th percentile.

The Butterworth response is

$$H(u,v)=\frac{1}{1+(D(u,v)/D_0)^{2n}},\qquad n=2.$$

These experiments explore cumulative processing changes. They are not a controlled factorial ablation, and the selected settings are specific to this study.

### 2. Classical segmentation

I compared a fixed threshold ($T=0.10$), Otsu thresholding, and Gaussian mixture segmentation.

| Method | Mean Dice | Mean IoU |
|---|---:|---:|
| **Fixed threshold** | **0.416** | 0.280 |
| Otsu | 0.412 | **0.295** |
| Gaussian mixture | 0.385 | 0.249 |

Fixed thresholding gave the highest Dice among these candidates and lower recorded absolute pixel disagreement. I also evaluated binary opening with a radius-two footprint and eight-connected component filtering. Components are filtered by maximum bounding-box span rather than area, so thin but long structures can be retained.

| Minimum span | Mean Dice | Minimum Dice |
|---|---:|---:|
| **22 pixels** | 0.501 | **0.083** |
| 35 pixels | **0.521** | 0.000 |

I retained **22 pixels** because the 35-pixel setting missed the foreground entirely in at least one frame. At 22 pixels, recorded false positives decreased from 57,109 to 22,472, a reduction of approximately **60.7%**.

### 3. Feature extraction

The learning-based pipeline uses **44 features per pixel**:

| Feature family | Count | Description |
|---|---:|---|
| Spatial coordinates | 2 | Normalized pixel position |
| Appearance | 23 | Intensity, edges, and elongated structures |
| Temporal | 19 | Changes across the acquisition |
| **Total** | **44** | |

The temporal background is estimated using the **80th intensity percentile** across the acquisition. This is a retrospective estimate: it uses the full image sequence without using held-out annotation labels.

### 4. Extra Trees classification

An Extra Trees classifier estimates the probability that each pixel belongs to an instrument. The training set includes all available positive pixels and targeted negative samples from each training frame.

| Sample group | Per training frame |
|---|---:|
| Foreground | All available |
| Nearby tissue | 3,000 |
| Dark tissue | 6,000 |
| General background | 10,000 |

Negative samples are drawn with replacement, so categories may overlap. Training stops if a required category is absent rather than silently changing the sampling strategy.

| Parameter | Value |
|---|---:|
| Estimators | 32 |
| Minimum samples per leaf | 3 |
| Random seed | 626 |
| Probability threshold for comparison | 0.5 |

These are fixed experimental settings, not the result of a hyperparameter optimization study.

### 5. Beam search tracing

A probability map does not necessarily describe a connected instrument. Beam search explores candidate paths using probability evidence, directional continuity, and repeated-segment constraints.

| Parameter | Value |
|---|---:|
| Beam width | 12 |
| Candidate headings | 36 |
| Step length | 3 pixels |
| Maximum steps | 320 |
| Lower-edge entry band | 12 pixels |

The search starts near the lower edge and reconstructs a continuous path. This geometric assumption is suitable for the studied acquisition but limits the method's applicability to other entry positions or multiple independent trajectories.

[Detailed methodology](docs/methodology.md) · [Pipeline configuration](configs/pipeline.yaml) · [Model configuration](configs/model.yaml)

## Experimental Protocol

I used **five guarded temporal folds**. Each fold holds out two consecutive sampled frames and excludes their immediate neighbours from supervised training. The retrospective temporal background still uses the full image acquisition without annotation labels.

Two evaluation scopes are kept separate:

| Evaluation | Frames |
|---|---|
| Overall learning-based performance | 10 |
| Paired classical / classifier / beam-search comparison | 9 (211–291) |

Frame 201 serves as the classical background reference, so it is not included in the nine-frame paired comparison.

### Metrics

For predicted foreground $P$ and the dilated reference foreground $G$:

$$\mathrm{Dice}=\frac{2|P\cap G|}{|P|+|G|},\qquad \mathrm{IoU}=\frac{|P\cap G|}{|P\cup G|}.$$

Precision and recall measure false detections and missed annotated pixels. **clDice** measures centerline agreement:

$$\mathrm{clDice}=\frac{2T_{\mathrm{prec}}T_{\mathrm{sens}}}{T_{\mathrm{prec}}+T_{\mathrm{sens}}}.$$

Here $T_{\mathrm{prec}}$ measures predicted-skeleton inclusion in the reference mask, and $T_{\mathrm{sens}}$ measures reference-skeleton inclusion in the prediction. I also use HD95 and ASSD for boundary distances (in pixels), alongside supplementary pixel-error measures such as PSNR and SAD. Metrics are computed per frame and then averaged.

## Results

### Overall learning-based results: 10 frames

| Metric | Value |
|---|---:|
| **Mean Dice** | **0.8819** |
| Dice standard deviation | 0.0348 |
| Mean IoU | 0.7905 |
| Mean PSNR | 27.07 dB |

### Paired method comparison: 9 frames

| Metric | Classical | Extra Trees | Extra Trees + Beam Search |
|---|---:|---:|---:|
| Dice | 0.5007 | 0.8328 | **0.8764** |
| IoU | 0.3522 | 0.7173 | **0.7814** |
| Precision | 0.4008 | 0.7946 | **0.8569** |
| Recall | 0.6833 | 0.8886 | **0.8985** |
| clDice | 0.6396 | 0.8986 | **0.9782** |
| HD95 (pixels) | 128.96 | 54.34 | **1.70** |
| ASSD (pixels) | 23.81 | 6.01 | **0.60** |

On the **same nine frames**, the complete pipeline improved mean Dice by **0.3757 (37.57 percentage points)** over classical segmentation. Beam search also improved centerline agreement compared with thresholding the same Extra Trees probabilities at 0.5. These are within-acquisition comparisons, not statistical significance claims.

[Paired results](outputs/tables/paired_method_analysis.csv)

### Feature ablation: 10 frames

| Feature configuration | Features | Mean Dice |
|---|---:|---:|
| Intensity only | 1 | 0.0000 |
| Appearance | 23 | 0.4809 |
| Appearance + coordinates | 25 | 0.7115 |
| Appearance + temporal | 42 | 0.8255 |
| **Complete feature set** | **44** | **0.8819** |

The full feature set gave the highest Dice in this study. The ablation shows the value of temporal and spatial information for this acquisition, without establishing how these contributions will generalize to new data.

[Feature summary](outputs/experiments/features/feature_summary.csv) · [Equivalence checks](outputs/experiments/features/complete_feature_equivalence.csv)

### Frame-level observations

- **Frame 221:** traced Dice **0.8180**, with **562** mismatched pixels.
- **Frame 291:** traced Dice **0.8487**, with **1,225** mismatched pixels.

A larger number of mismatched pixels does not necessarily imply a lower Dice score, because Dice normalizes overlap by foreground-mask size. The [Segmentation view](https://medical-instrument-segmentation-v2.streamlit.app/?view=segmentation) allows these frames to be inspected directly.

### Computational benchmark

| Backend | Recorded full-run time |
|---|---:|
| SciPy / NumPy | **99.05 s** |
| OpenCV | 99.45 s |

OpenCV improved several individual operations, but **the complete pipeline was not faster** in the recorded Windows benchmark. The full-run times include processing and export and depend on the execution environment. Regression checks found matching numerical outputs between the two implementations.

[Operator timings](outputs/benchmarks/operator_summary.csv) · [Backend regression](outputs/benchmarks/full_regression.json)

## Application

The [Streamlit application](https://medical-instrument-segmentation-v2.streamlit.app/) provides six views for exploring the project:

| View | Content |
|---|---|
| [Overview](https://medical-instrument-segmentation-v2.streamlit.app/?view=overview) | Overall performance |
| [Dataset](https://medical-instrument-segmentation-v2.streamlit.app/?view=dataset) | Images and reference masks |
| [Processing](https://medical-instrument-segmentation-v2.streamlit.app/?view=processing) | Preprocessing and classical segmentation |
| [Segmentation](https://medical-instrument-segmentation-v2.streamlit.app/?view=segmentation) | Frame-level predictions and comparisons |
| [Analytics](https://medical-instrument-segmentation-v2.streamlit.app/?view=analytics) | Metrics and ablation results |
| [Benchmark](https://medical-instrument-segmentation-v2.streamlit.app/?view=benchmark) | Timing and backend comparisons |

## Technologies and Structure

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Image processing | OpenCV, scikit-image, Pillow |
| Numerical computing | NumPy, SciPy |
| Machine learning | scikit-learn |
| Analysis and visualization | Pandas, Matplotlib, Plotly |
| Application | Streamlit |
| Configuration and testing | PyYAML, Pytest |
| Reporting | Rich |

The project uses classical machine learning, not pretrained deep learning models. Dependencies are specified in [`requirements.txt`](requirements.txt), and package settings are defined in [`pyproject.toml`](pyproject.toml).

```text
Medical-Instrument-Segmentation/
├── .github/workflows/       # Automated workflows
├── .streamlit/              # Streamlit configuration
├── app/                     # Application views and components
├── configs/                 # Pipeline, model and experiment settings
├── data/                    # Source and generated data
├── docs/                    # Scientific and technical documentation
├── experiments/             # Feature ablation experiments
├── outputs/                 # Results and benchmarks
├── reference/               # Reference material
├── scripts/                 # Pipeline and verification entry points
├── src/fluoroscopy/         # Reusable Python package
├── tests/                   # Automated tests
├── streamlit_app.py         # Application entry point
├── pyproject.toml           # Package configuration
├── LICENSE                  # MIT software license
├── requirements.txt         # Runtime dependencies
└── README.md
```

The main package separates data loading, processing, segmentation, learning, evaluation, reporting, and pipeline orchestration. The application reads completed runs and reuses the processing and analysis components. [Architecture details](docs/architecture.md).

## Installation and Usage

**Requirements:** Python 3.12 and Git. Run the commands from the repository root.

```bash
git clone https://github.com/denoskume/Medical-Instrument-Segmentation.git
cd Medical-Instrument-Segmentation
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The source acquisition is included at `data/raw/catheter.zip`. The default settings are stored in `configs/pipeline.yaml`, `configs/model.yaml`, and `configs/experiments.yaml`. Runs write results to `outputs/`; preserve previous results before rerunning if needed.

```bash
# Run the pipeline
python scripts/run_pipeline.py

# Verify the recorded results and source archive
python scripts/verify_results.py --strict-source

# Run and verify the feature ablation experiment
python -m experiments.feature_ablation
python scripts/verify_experiments.py

# Run the full benchmark
python scripts/run_benchmark.py --full

# Launch the application locally
python -m streamlit run streamlit_app.py
```

The pipeline produces segmentation masks, probability maps, frame-level metrics, comparison tables, and experimental artifacts.

## Reproducibility

The repository includes automated tests, result verification, feature-equivalence checks, and backend regression outputs. The strict verification command checks the source archive hash and compares numerical results at recorded precision. Feature-equivalence checks compare complete-feature probability maps and masks pixel by pixel.

```bash
python -m pytest
```

The validation suite contains **22 passing tests** in the recorded run. These tests and numerical checks support software reproducibility; they do not replace evaluation on independent clinical data.

## Limitations and Future Work

### Limitations

- The evaluation uses only **ten frames from one acquisition**.
- The temporal background is retrospective and uses the complete image sequence.
- Spatial features may introduce acquisition-specific position dependence.
- Beam search assumes a lower-edge entry and a continuous path.
- The reference masks include a two-pixel dilation tolerance.
- Physical pixel spacing is unavailable, so boundary distances are reported in pixels.
- No independent-acquisition or clinical validation is included.

### Future work

- Evaluate independent acquisitions and more varied instrument trajectories.
- Test alternative entry points and multiple trajectories.
- Investigate causal temporal background estimation.
- Assess sensitivity to annotation tolerance and image conditions.
- Measure latency under real-time processing requirements.

## References and Credits

### References

1. Geurts, P., Ernst, D., & Wehenkel, L. (2006). *Extremely Randomized Trees*. Machine Learning.
2. Shit, S., et al. (2021). *clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation*. CVPR.
3. [Scientific methodology](docs/methodology.md).
4. [Dataset documentation](data/README.md).
---
### Project team

This project was completed during the second semester of the MSc Control and Robotics programme at Centrale Nantes, on the Data Science, Signal and Image Processing pathway.

**Students:** Denos Kume and Oluwole Shokunbi  
**Academic supervisor:** Prof. Diana Mateus (Centrale Nantes / LS2N)
