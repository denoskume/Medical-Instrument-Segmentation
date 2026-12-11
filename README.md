# Medical Instrument Segmentation (MIS)

<div align="center">

### **Medical Image Processing · Computer Vision · Machine Learning**

Segmentation and continuous tracing of medical instruments in fluoroscopic images.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) [![Release](https://img.shields.io/github/v/release/denoskume/Medical-Instrument-Segmentation)](https://github.com/denoskume/Medical-Instrument-Segmentation/releases/latest) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://medical-instrument-segmentation.streamlit.app/)

</div>

<br>

## Table of Contents

- **Project at a glance:** [Project Highlights](#project-highlights) · [Application Demo](#application-demo) · [Streamlit Application](#streamlit-application) · [Overview](#overview) · [Objective](#objective)
- **Technical approach:** [Technical Challenges](#technical-challenges) · [Technology Stack](#technology-stack) · [Dataset](#dataset) · [Methodology](#methodology)
- **Results and implementation:** [Results](#results) · [Project Structure](#project-structure) · [Installation](#installation) · [Usage](#usage)
- **Verification and perspective:** [Validation](#validation) · [Reproducibility](#reproducibility) · [Limitations and Future Work](#limitations-and-future-work) · [Academic Project](#academic-project)

## Project Highlights

| Mean Dice (10 frames) | Mean IoU (10 frames) | Pixel-level features | Automated tests |
|:---:|:---:|:---:|:---:|
| **88.19%** | **79.05%** | **44** | [**CI status**](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) |

Recorded results on ten fluoroscopic frames from one acquisition, using the dilated reference mask described in [Dataset](#dataset). The automated test status is tracked by GitHub Actions; see [Validation](#validation).

## Application Demo <a href="https://github.com/denoskume/Medical-Instrument-Segmentation/releases/download/v1.0.0/demo.mp4" title="Download MP4"><img align="right" src="docs/images/download-demo.svg" alt="Download MP4" width="16" height="16"></a>

<div align="center">
  <a href="outputs/video/demo.mp4">
    <img src="outputs/video/demo.gif" alt="Animated preview of the Medical Instrument Segmentation application" width="900">
  </a>
</div>

## Streamlit Application

The interactive Streamlit application provides access to all detailed figures, tables and observations through six views:

| View | What to explore |
|---|---|
| [Overview](https://medical-instrument-segmentation.streamlit.app/?view=overview) | Overall segmentation performance and improvement |
| [Dataset](https://medical-instrument-segmentation.streamlit.app/?view=dataset) | Fluoroscopic images, reference masks and dataset quality |
| [Processing](https://medical-instrument-segmentation.streamlit.app/?view=processing) | Image preprocessing and classical segmentation experiments |
| [Segmentation](https://medical-instrument-segmentation.streamlit.app/?view=segmentation) | Frame-by-frame comparison of both approaches |
| [Analytics](https://medical-instrument-segmentation.streamlit.app/?view=analytics) | Detailed metrics and method comparisons |
| [Benchmark](https://medical-instrument-segmentation.streamlit.app/?view=benchmark) | Execution times and numerical equivalence |

**[Open the live Streamlit application](https://medical-instrument-segmentation.streamlit.app/)**

## Overview

Guidewires and microcatheters appear as thin, low-contrast structures against anatomical tissue in fluoroscopic images. Noise and complex backgrounds make reliable detection and continuous tracing difficult.

## Objective

Design and validate a segmentation pipeline by comparing motion-based segmentation, supervised pixel classification and continuous path tracing for accuracy and structural continuity. Evaluate the computational performance of OpenCV and SciPy/NumPy implementations on the studied acquisition.

## Technical Challenges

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

Additional dependencies (SciPy, Scikit-image, Pillow, Matplotlib, Plotly, Rich, Pytest and PyYAML) are documented in [requirements.txt](requirements.txt).

## Dataset

A single fluoroscopic acquisition contains paired manual instrument annotations.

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

Source: [`data/raw/catheter.zip`](data/raw/catheter.zip). See the [dataset documentation](data/README.md) for file structure and storage conventions.

Explore the images and reference masks in [Streamlit — Dataset](https://medical-instrument-segmentation.streamlit.app/?view=dataset).

## Methodology

### Segmentation Approaches

<div align="center">
  <img src="docs/images/approach-comparison.svg" alt="Side-by-side workflows: Classical Approach and ML-based Approach with mean Dice on nine common frames" width="740">
</div>

### Image Processing

Classical segmentation uses motion contrast relative to the background frame, followed by percentile stretching, Gaussian and Butterworth filtering, fixed thresholding and connected-component filtering. The selected minimum component span is 22 pixels.

### Feature Extraction

The 44 pixel-level features comprise 2 normalized coordinates, 23 appearance features and 19 temporal features.

### Machine Learning

The Extra Trees classifier uses 32 trees and a minimum leaf size of 3. Five consecutive two-frame test folds hold out the evaluated pair and exclude its immediate neighbours from supervised training. The image-only temporal background uses the full acquisition retrospectively.

The held-out probability maps are evaluated using a fixed threshold of 0.5 and a beam search path tracing method with a lower-edge entry prior. This isolates the contribution of tracing without additional training.

See the [scientific methodology](docs/methodology.md) and [architecture](docs/architecture.md) for implementation details. Explore the intermediate image stages in [Streamlit — Processing](https://medical-instrument-segmentation.streamlit.app/?view=processing).

## Results

### Overall Segmentation Performance

Results of the complete ML-based approach across all ten frames, including frame 201.

| Metric | Value |
|---|---:|
| Mean Dice | 0.8819 |
| Dice standard deviation | 0.0348 |
| Mean IoU | 0.7905 |
| Mean PSNR | 27.07 dB |

### Method Comparison

Frame 201 serves as the background reference, and the method comparison covers the nine remaining frames (211–291).

| Method | Dice | IoU | clDice |
|---|---:|---:|---:|
| Classical segmentation | 0.5007 | 0.3522 | 0.6396 |
| Extra Trees + thresholding | 0.8328 | 0.7173 | 0.8986 |
| Extra Trees + beam search | 0.8764 | 0.7814 | 0.9782 |

Adding beam search to pixel classification improves mask overlap and centerline agreement. Compared with classical segmentation, the complete approach increases mean Dice by 37.57 percentage points.

Explore the performance curves and individual frames in Streamlit: [Overview](https://medical-instrument-segmentation.streamlit.app/?view=overview), [Segmentation](https://medical-instrument-segmentation.streamlit.app/?view=segmentation) and [Analytics](https://medical-instrument-segmentation.streamlit.app/?view=analytics).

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

The reported times are from the recorded Windows run, not general hardware-independent speed estimates. Use [Streamlit — Benchmark](https://medical-instrument-segmentation.streamlit.app/?view=benchmark) to measure operator execution times interactively.

[Recorded operator timings](outputs/benchmarks/operator_summary.csv) · [Full backend comparison](outputs/benchmarks/full_regression.json).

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
├── .gitignore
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

[Open the live Streamlit application](https://medical-instrument-segmentation.streamlit.app/)

To run the application on your own computer after installation:

```bash
python -m streamlit run streamlit_app.py
```

## Validation

| Validation procedure | Result |
|---|---:|
| Automated software regression tests | [GitHub Actions](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) |
| Browser and responsive layout checks | [GitHub Actions](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/capture-demo.yml) |
| Result equivalence checks | 17/17 passed |
| Image processing operator checks | 60/60 passed |

The equivalence counts refer to recorded acquisition results. The automated software regression workflow also runs benchmark and feature-ablation checks on a controlled fixture; these checks do not establish clinical performance.

Run the automated tests:

```bash
python -m pytest -q -W error::RuntimeWarning
```

## Reproducibility

The original acquisition, fixed study settings in [`configs/`](configs/), recorded metrics in [`reference/`](reference/) and experimental outputs in [`outputs/`](outputs/) are included. Follow [Installation](#installation), [Usage](#usage) and [Validation](#validation) to reproduce and verify the recorded results. The [scientific methodology](docs/methodology.md) documents the evaluation protocol.

## Limitations and Future Work

- **Dataset diversity:** Evaluation is limited to one acquisition; test robustness on larger and more diverse datasets before generalising performance.
- **Operational scope:** The retrospective background and acquisition-specific tracing assumptions require further evaluation on other instrument trajectories and real-time sequences.
- **Clinical scope:** Research and educational use only; no independent patient-level or clinical validation has been established. The dilated reference mask is a tolerance convention, not a physical instrument diameter.
- **Future applications:** Assess workflow integration and computational efficiency in medical imaging and industrial inspection.

## Academic Project

| Academic context | Details |
|---|---|
| Institution | [École Centrale de Nantes](https://www.ec-nantes.fr/english-version), Nantes, France |
| Programme | [MSc Control and Robotics (CORO)](https://www.ec-nantes.fr/study/masters/control-and-robotics-master-of-science-msc) |
| Specialisation | [Data Science, Signal and Image Processing (CORO DASSIP)](https://www.ec-nantes.fr/study/masters/data-science-signal-and-image-processing) |
| Project | Medical Instrument Segmentation (MIS) — Master 1 (M1) academic project |
| Format | Two-student team · Three months |

**Project contributors:** Denos Kume and [Oluwole Shokunbi](https://ng.linkedin.com/in/oluwole-shokunbi-mieee-reng-mnse-pmi-nifengm-7419aa71).

**Academic supervisor:** [Prof. Diana Mateus](https://research.ec-nantes.fr/fr/annuaire/diana-mateus-lamus) — Professor at Centrale Nantes, member of the Signal, Image and Sound (SIMS) research team at the Laboratory of Digital Sciences of Nantes (LS2N).
