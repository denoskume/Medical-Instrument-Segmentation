# Medical Instrument Segmentation (MIS)

<div align="center">

### **Medical Image Processing · Computer Vision · Machine Learning**

Segmentation and continuous tracing of medical instruments in fluoroscopic images.

**Keywords:** Medical image segmentation · Fluoroscopy · Guidewire and catheter tracing · Computer vision · Machine learning · Extra Trees · Beam search · OpenCV

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) [![Release](https://img.shields.io/github/v/release/denoskume/Medical-Instrument-Segmentation)](https://github.com/denoskume/Medical-Instrument-Segmentation/releases/latest) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://medical-instrument-segmentation.streamlit.app/)

</div>

<br>

## Table of Contents

- **Project at a glance:** [Project Highlights](#project-highlights) · [Application Demo](#application-demo) · [Streamlit Application](#streamlit-application) · [Overview](#overview) · [Objective](#objective)
- **Technical approach:** [Technical Challenges](#technical-challenges) · [Technology Stack](#technology-stack) · [Dataset](#dataset) · [Methodology](#methodology)
- **Results and implementation:** [Results](#results) · [Project Structure](#project-structure) · [Installation](#installation) · [Usage](#usage)
- **Verification and perspective:** [Validation](#validation) · [Reproducibility](#reproducibility) · [Limitations and Future Work](#limitations-and-future-work) · [References](#references) · [Project Credits](#project-credits)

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

The Streamlit application presents figures, tables and frame-level results through seven views:

| View | What to explore |
|---|---|
| [Overview](https://medical-instrument-segmentation.streamlit.app/?view=overview) | Overall segmentation performance and improvement |
| [Dataset](https://medical-instrument-segmentation.streamlit.app/?view=dataset) | Fluoroscopic images, reference masks and dataset quality |
| [Processing](https://medical-instrument-segmentation.streamlit.app/?view=processing) | Image preprocessing and classical segmentation experiments |
| [Live Segmentation](https://medical-instrument-segmentation.streamlit.app/?view=live%20segmentation) | Predict masks on new single images or batches; optional reference-mask evaluation and annotated acquisition study |
| [Segmentation](https://medical-instrument-segmentation.streamlit.app/?view=segmentation) | Frame-by-frame comparison of both approaches |
| [Analytics](https://medical-instrument-segmentation.streamlit.app/?view=analytics) | Detailed metrics and method comparisons |
| [Benchmark](https://medical-instrument-segmentation.streamlit.app/?view=benchmark) | Execution times and numerical equivalence |

Live Segmentation now includes an experimental single-image model with 23 appearance features and no temporal or positional inputs. Inference uses a saved Extra Trees estimator, with an optional binary ground truth mask for evaluation. The initial model is trained on the ten frames from one acquisition; independent acquisition performance is not established. The model predicts a combined instrument class, not separate tool identities. It is not a clinical tool. See [spatial inference](docs/spatial-inference.md).

The annotated acquisition study accepts 6–10 grayscale PNG frames with paired TIFF annotations up to 512 × 512 pixels (24 MiB ZIP). It runs the complete guarded temporal training and evaluation workflow in an isolated temporary directory. This is a retrospective annotated study, not a pretrained predictor for arbitrary unannotated images. Server resource limits apply.

**[Open the live Streamlit application](https://medical-instrument-segmentation.streamlit.app/)**

## Overview

Guidewires and microcatheters appear as thin, low-contrast structures against anatomical tissue in fluoroscopic images. Noise and complex backgrounds make reliable detection and continuous tracing difficult.

## Objective

Design and validate a segmentation pipeline by comparing motion-based segmentation, supervised pixel classification and continuous path tracing for accuracy and structural continuity. Evaluate the computational performance of OpenCV and SciPy/NumPy implementations on the studied acquisition.

## Technical Challenges

| Challenge | Approach |
|---|---|
| Low contrast between instruments and anatomical tissue | Contrast stretching, Gaussian smoothing and Butterworth filtering to enhance motion responses |
| False detections in the background | Comparison of fixed thresholding, Otsu and Gaussian mixture segmentation; connected-component filtering |
| Loss of thin instrument segments during filtering | Selection of a 22-pixel minimum component span to balance false detections and missed instruments |
| Foreground sparsity | Targeted sampling of instrument pixels, hard negatives and background pixels |
| Weak or fragmented instrument predictions | Beam search to reconstruct a continuous instrument path from pixel-level probabilities |
| Temporal dependence between frames | Two-frame test folds with neighbouring frames excluded from training |
| Numerical consistency across implementations | Comparison of OpenCV and SciPy/NumPy outputs, with exact checks of probability maps and segmentation masks |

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

Execution times were measured on Windows and depend on the hardware and execution environment. Use [Streamlit — Benchmark](https://medical-instrument-segmentation.streamlit.app/?view=benchmark) to measure operator execution times interactively.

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

The equivalence counts are based on the fluoroscopic acquisition. The automated regression workflow runs backend and feature-ablation checks using a controlled test fixture.

Run the automated tests:

```bash
python -m pytest -q -W error::RuntimeWarning
```

## Reproducibility

The dataset is available in [`data/raw/`](data/raw/), the configuration in [`configs/`](configs/), the evaluation metrics in [`reference/`](reference/) and the experimental results in [`outputs/`](outputs/). Follow [Installation](#installation), [Usage](#usage) and [Validation](#validation) to run the pipeline and verify its results. The [scientific methodology](docs/methodology.md) describes the evaluation protocol.

## Limitations and Future Work

- **Dataset size and diversity:** The dataset contains ten frames from a single acquisition. Future work could extend the evaluation to larger fluoroscopic datasets with varied anatomy, acquisition conditions and instrument trajectories.
- **Temporal processing:** Background estimation uses the complete image sequence. Adaptation to real-time processing would require a sequential background estimation method.
- **Path reconstruction:** Tracing assumes an instrument entry near the lower image edge. Additional evaluation is needed for different entry positions and multiple independent instrument paths.
- **Evaluation:** The reference masks use a two-pixel dilation tolerance, and geometric distances are measured in pixels. Further evaluation on independent acquisitions would help assess generalisation.

## References

Further reading on fluoroscopic instrument tracking, pixel classification and structural segmentation metrics:

1. Heibel, H., Glocker, B., Groher, M., Pfister, M., & Navab, N. (2013). [Interventional tool tracking using discrete optimization](https://doi.org/10.1109/TMI.2012.2228879). *IEEE Transactions on Medical Imaging*, 32(3). — Fluoroscopic guidewire tracking and curve-based optimization.
2. Geurts, P., Ernst, D., & Wehenkel, L. (2006). [Extremely randomized trees](https://doi.org/10.1007/s10994-006-6226-1). *Machine Learning*, 63, 3–42. — The ensemble classification method used for pixel-level prediction.
3. Shit, S., et al. (2021). [clDice – A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation](https://doi.org/10.1109/CVPR46437.2021.01629). *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).* — Centerline-aware evaluation of tubular and thin structures.

## Project Credits

**Institution:** [École Centrale de Nantes](https://www.ec-nantes.fr/english-version), France  
**Programme:** [MSc Control and Robotics — Data Science, Signal and Image Processing (CORO DASSIP)](https://www.ec-nantes.fr/study/masters/data-science-signal-and-image-processing)  
**Project team:** Denos Kume · [Oluwole Shokunbi](https://ng.linkedin.com/in/oluwole-shokunbi-mieee-reng-mnse-pmi-nifengm-7419aa71) (project collaborator)  
**Supervisor:** [Prof. Diana Mateus](https://research.ec-nantes.fr/fr/annuaire/diana-mateus-lamus), Centrale Nantes — LS2N, Signal, Image and Sound (SIMS) research team.
