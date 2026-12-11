# Medical Instrument Segmentation (MIS)

<div align="center">

<img src="docs/images/banner.png" alt="Medical instrument segmentation results" width="98%">


### **Medical Image Processing · Computer Vision · Machine Learning**

Segmentation and continuous tracing of medical instruments in fluoroscopic images.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) [![Release](https://img.shields.io/github/v/release/denoskume/Medical-Instrument-Segmentation)](https://github.com/denoskume/Medical-Instrument-Segmentation/releases/latest) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](#application-demo)

</div>

<br>

## Table of Contents

- **Project at a glance:** [Project Highlights](#project-highlights) · [Application Demo](#application-demo) · [Overview](#overview) · [Objective](#objective)
- **Technical approach:** [Technical Challenges](#technical-challenges) · [Technology Stack](#technology-stack) · [Dataset](#dataset) · [Methodology](#methodology)
- **Results and implementation:** [Results](#results) · [Project Structure](#project-structure) · [Installation](#installation) · [Usage](#usage)
- **Verification and perspective:** [Validation](#validation) · [Reproducibility](#reproducibility) · [Conclusion](#conclusion) · [Limitations and Future Work](#limitations-and-future-work) · [Authors](#authors)

## Project Highlights

| Mean Dice | Mean IoU | Pixel-level features | Automated tests |
|:---:|:---:|:---:|:---:|
| **88.19%** | **79.05%** | **44** | **22/22 passed** |

Recorded results on ten fluoroscopic frames from one acquisition. See [Results](#results) for the method comparison and [Validation](#validation) for the verification procedures.

## Application Demo

<div align="center">
  <a href="outputs/video/demo.mp4">
    <img src="outputs/video/demo.gif" alt="Animated preview of the Medical Instrument Segmentation application" width="900">
  </a>

  [▶ Watch the video demo](outputs/video/demo.mp4) · [Download MP4](https://raw.githubusercontent.com/denoskume/Medical-Instrument-Segmentation/main/outputs/video/demo.mp4)
</div>

Explore the Streamlit workspace: dataset, processing, segmentation, analytics and benchmarking.

<details>
<summary>Application screenshots and local launch</summary>

![Streamlit overview — actual application screenshot](docs/images/streamlit-overview.png)

![Streamlit segmentation — actual application screenshot](docs/images/streamlit-segmentation.png)

The following recorded output illustrates the segmentation review available with the completed acquisition results.

![Recorded frame 221 segmentation review](outputs/review/frame_221_review.png)

```bash
python -m streamlit run streamlit_app.py
```

[Explore the recorded output figures](outputs/figures/) · [Application source](streamlit_app.py)

</details>

## Overview

Guidewires and microcatheters appear as thin, low-contrast structures against anatomical tissue in fluoroscopic images. Their segmentation is challenging due to noise, low contrast and complex anatomical backgrounds.

This project investigates classical image processing and machine learning methods for medical instrument segmentation and continuous path tracing.

The project includes data preparation, image preprocessing, feature extraction, segmentation, quantitative evaluation, performance benchmarking and an interactive Streamlit application.

## Objective

Design, implement and validate a medical instrument segmentation pipeline for fluoroscopic images, combining classical image processing and machine learning.

The goal is to compare motion-based segmentation, supervised pixel classification and continuous path tracing in terms of segmentation accuracy and structural continuity, and to evaluate the computational performance of the OpenCV and SciPy/NumPy implementations within the studied acquisition.

## Technical Challenges

The segmentation of medical instruments in fluoroscopic images involves several technical challenges:

| Challenge | Approach |
|---|---|
| Low contrast | Contrast enhancement and temporal background subtraction |
| Image noise | Spatial and frequency-domain filtering while preserving thin structures |
| Class imbalance | Targeted sampling of foreground, hard-negative and background pixels |
| Structural continuity | Beam search path tracing to connect weak or fragmented responses |
| Computational efficiency | OpenCV implementation and comparative performance benchmarking |
| Reproducibility | Automated regression tests and equivalence checks across implementations |

## Technology Stack

<p>
  <img src="docs/images/stack/python.svg" alt="Python">
  &nbsp;
  <img src="docs/images/stack/opencv.svg" alt="OpenCV">
  &nbsp;
  <img src="docs/images/stack/scikitlearn.svg" alt="Scikit-learn">
  &nbsp;
  <img src="docs/images/stack/pandas.svg" alt="Pandas">
  &nbsp;
  <img src="docs/images/stack/numpy.svg" alt="NumPy">
  &nbsp;
  <img src="docs/images/stack/streamlit.svg" alt="Streamlit">
</p>

Additional dependencies (SciPy, Scikit-image, Pillow, Matplotlib, Plotly, Rich, Pytest and PyYAML) are documented in [requirements.txt](requirements.txt) and [requirements-lock.txt](requirements-lock.txt).

## Dataset

The dataset consists of a single fluoroscopic acquisition with paired medical instrument annotations.

| Property | Value |
|---|---|
| Number of images | 10 |
| Image resolution | 512 × 512 pixels |
| Frame numbers | 201–291 |
| Frame interval | 10 |
| Instruments | Guidewire and microcatheter |
| Segmentation type | Binary |
| Annotation tolerance | 2-pixel radius dilation |

Both instrument annotations are combined into a single foreground class.

The source acquisition is included in this public repository at [`data/raw/catheter.zip`](data/raw/catheter.zip). Selected derived results are also available for inspection and reproducibility. See the [dataset documentation](data/README.md) for the file structure and storage conventions.

## Methodology

The pipeline combines classical segmentation and supervised pixel classification with continuous path tracing.

<div align="center">
  <img src="docs/images/pipeline-architecture.svg" alt="Simplified medical instrument segmentation pipeline" width="720">
</div>

### Segmentation Approaches

<div align="center">
  <img src="docs/images/approach-comparison.svg" alt="Side-by-side workflows: Classical Approach and ML-based Approach with mean Dice on nine common frames" width="740">
</div>

| Aspect | Classical Approach | ML-based Approach |
|---|---|---|
| Principle | Rule-based image processing | Supervised pixel classification and path reconstruction |
| Learning | No | Extra Trees classifier |
| Reconstruction | Morphology and connected-component filtering | Beam search tracing |
| Output | Binary segmentation mask | Binary segmentation mask |

The processing pipeline is organised into the following stages:

1. Dataset loading and validation
2. Image preprocessing
3. Classical background subtraction
4. Pixel-level feature extraction
5. Supervised pixel classification
6. Probability map generation
7. Continuous path tracing
8. Quantitative evaluation
9. Results visualisation and reporting

### Image Processing

The preprocessing study evaluates methods for noise reduction, contrast enhancement, thresholding and morphological processing.

### Feature Extraction

The complete feature configuration contains 44 pixel-level features.

Different feature subsets are evaluated through an ablation study to measure their contribution to segmentation performance.

### Machine Learning

An Extra Trees classifier is used to estimate foreground probabilities at pixel level.

Consecutive pairs of frames are held out during supervised classification, with their immediate neighbours excluded from training. The image-only temporal background uses the full acquisition retrospectively.

The held-out probability maps are evaluated using a fixed threshold of 0.5 and a beam search path tracing method with a lower-edge entry prior. This isolates the contribution of tracing without additional training.

See the [scientific methodology](docs/methodology.md) and [architecture](docs/architecture.md) for implementation details.

## Results

### Overall Segmentation Performance

| Metric | Value |
|---|---:|
| Mean Dice | 0.8819 |
| Dice standard deviation | 0.0348 |
| Mean IoU | 0.7905 |
| Mean PSNR | 27.07 dB |

### Method Comparison

The overall results above cover ten frames. The following comparison uses the nine common frames (211–291). Frame 201 is excluded because it serves as the background for classical subtraction.

| Method | Dice | IoU | clDice |
|---|---:|---:|---:|
| Classical segmentation | 0.5007 | 0.3522 | 0.6396 |
| Extra Trees + thresholding | 0.8328 | 0.7173 | 0.8986 |
| Extra Trees + beam search | 0.8764 | 0.7814 | 0.9782 |

The combination of pixel classification and path tracing provides the highest segmentation accuracy and structural continuity among the evaluated methods. On the common frames, Dice increases by 0.3757 compared with classical segmentation.

![Frame-level Dice comparison](docs/assets/paired_dice.png)

[Detailed paired-method results](outputs/tables/paired_method_analysis.csv)

### Feature Ablation Study

| Feature configuration | Mean Dice |
|---|---:|
| 1 feature | 0.0000 |
| 23 features | 0.4809 |
| 25 features | 0.7115 |
| 42 features without coordinates | 0.8255 |
| All 44 features | 0.8819 |

The complete feature configuration achieves the highest Dice score within the evaluated acquisition. Its probabilities and masks match the main pipeline exactly across all ten frames.

[Feature-family results](outputs/experiments/features/feature_summary.csv) · [Equivalence checks](outputs/experiments/features/complete_feature_equivalence.csv)

### Performance Benchmark

| Backend | Total execution time |
|---|---:|
| SciPy / NumPy | 99.05 s |
| OpenCV | 99.45 s |

OpenCV improves the execution time of several individual image processing operations. However, the complete pipeline has comparable execution times with both backends.

Detailed results: [operator timings](outputs/benchmarks/operator_summary.csv) · [full backend comparison](outputs/benchmarks/full_regression.json). The reported times are from the recorded Windows run, not general hardware-independent speed estimates.

## Project Structure

```text
Medical-Instrument-Segmentation/
├── .github/
├── .streamlit/
├── app/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── docs/
├── experiments/
├── outputs/
│   ├── arrays/
│   ├── benchmarks/
│   ├── diagnostics/
│   ├── experiments/
│   ├── figures/
│   ├── logs/
│   ├── masks/
│   ├── reports/
│   ├── review/
│   ├── tables/
│   └── video/
├── reference/
├── scripts/
├── src/
│   └── fluoroscopy/
├── tests/
├── streamlit_app.py
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-lock.txt
├── .gitignore
├── CHANGELOG.md
└── README.md
```

## Installation

### Prerequisites

- Python 3.12
- Git (optional when downloading the ZIP archive)

### Clone the Repository

```bash
git clone https://github.com/denoskume/Medical-Instrument-Segmentation.git
cd Medical-Instrument-Segmentation
```

Alternatively, download and extract the repository ZIP archive.

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The exact dependency versions used in the Windows validation environment are recorded in `requirements-lock.txt`. To reproduce that environment, install the locked dependencies with `python -m pip install -r requirements-lock.txt`, then install the local package with `python -m pip install -e . --no-deps`. Compatibility of the complete lock with other operating systems has not been established.

## Usage

### Processing Pipeline

```bash
python scripts/run_pipeline.py
```

### Performance Benchmark

```bash
python scripts/run_benchmark.py --full
```

### Verify Results

```bash
python scripts/verify_results.py --strict-source
```

### Feature Ablation and Verification

```bash
python -m experiments.feature_ablation
python scripts/verify_experiments.py
```

### Launch the Application

```bash
python -m streamlit run streamlit_app.py
```

The Streamlit application provides an interactive environment for exploring the processing methods, segmentation results and quantitative evaluations.

## Validation

| Validation procedure | Result |
|---|---:|
| Automated tests | 22/22 passed |
| Result equivalence checks | 17/17 passed |
| Image processing operator checks | 60/60 passed |

Run the automated tests:

```bash
python -m pytest -q -W error::RuntimeWarning
```

## Reproducibility

The repository is organised to support independent reproduction of the experiments.

It includes the original dataset archive, configuration files, processing pipeline, evaluation scripts, reference metrics and recorded experimental results.

The principal directories used for reproducibility are:

- `configs/`: processing and experimental parameters.
- `reference/`: reference results.
- `outputs/`: recorded results and reports.
- `experiments/`: experimental procedures.
- `tests/`: automated validation.
- `scripts/`: execution and verification commands.

## Conclusion

The pipeline was implemented and evaluated on the studied acquisition. On the nine common frames, the learned method with continuous tracing improved Dice from 0.5007 to 0.8764 and clDice from 0.6396 to 0.9782 compared with classical segmentation. The complete feature configuration achieved a mean Dice of 0.8819 across ten frames.

The OpenCV and SciPy/NumPy implementations produced equivalent recorded results, with comparable total execution times. The recorded validation checks and feature-ablation results support the stated objective within the scope of this retrospective study.

## Limitations and Future Work

- **Dataset size and diversity:** The current evaluation covers ten fluoroscopic frames from a single acquisition. Larger and more diverse datasets would enable a broader assessment of segmentation performance under varying acquisition conditions.
- **Operational scope:** The pipeline currently processes recorded image sequences using acquisition-specific tracing assumptions. Extending it to other instrument trajectories and evaluating real-time processing would broaden its applicability.

Future work will focus on extending the developed methods to larger operational datasets and real-world industrial applications, particularly in medical imaging and industrial inspection, with an emphasis on robustness, computational efficiency and workflow integration.

## Authors

**Denos Kume · Oluwole Shokunbi**  
Computer Vision and Image Processing — Centrale Nantes, France

[GitHub](https://github.com/denoskume)
