<div align="center">

<img src="docs/images/banner.png" alt="Medical instrument segmentation results" width="98%">

<br>

<div style =" text-align: center; font-size:40px"> <strong>  Medical Instrument Segmentation — (MIS)</strong> </div>


### **Medical Image Processing · Computer Vision · Machine Learning**

Segmentation and continuous tracing of medical instruments in fluoroscopic images.

<div>

[Overview](#overview)
[Methodology](#methodology)
[Results](#results)
[Installation](#installation)
[Reproducibility](#reproducibility)

</div>

</div>

<br>

## Overview

Guidewires and microcatheters appear as thin, low-contrast structures against anatomical tissue in fluoroscopic images. Their segmentation is challenging due to noise, low contrast and complex anatomical backgrounds.

This project investigates classical image processing and machine learning methods for medical instrument segmentation and continuous path tracing.

The project includes data preparation, image preprocessing, feature extraction, segmentation, quantitative evaluation, performance benchmarking and an interactive Streamlit application.


## Objective

Design, implement and validate a medical instrument segmentation pipeline for fluoroscopic images, combining classical image processing and machine learning.

The goal is to compare motion-based segmentation, supervised pixel classification and continuous path tracing in terms of segmentation accuracy and structural continuity, and to evaluate the computational performance of the OpenCV and SciPy/NumPy implementations within the studied acquisition.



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

The dataset archive is located in `data/raw/catheter.zip`.

## Methodology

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

The resulting probability maps are combined with a beam search path tracing method to improve instrument continuity.

## Results

### Overall Segmentation Performance

| Metric | Value |
|---|---:|
| Mean Dice | 0.8819 |
| Dice standard deviation | 0.0348 |
| Mean IoU | 0.7905 |
| Mean PSNR | 27.07 dB |

### Method Comparison

The following comparison is based on the nine frames common to all evaluated methods.

| Method | Dice | IoU | clDice |
|---|---:|---:|---:|
| Classical segmentation | 0.5007 | 0.3522 | 0.6396 |
| Extra Trees + thresholding | 0.8328 | 0.7173 | 0.8986 |
| Extra Trees + beam search | 0.8764 | 0.7814 | 0.9782 |

The combination of pixel classification and path tracing provides the highest segmentation accuracy and structural continuity among the evaluated methods.

### Feature Ablation Study

| Feature configuration | Mean Dice |
|---|---:|
| 1 feature | 0.0000 |
| 23 features | 0.4809 |
| 25 features | 0.7115 |
| 42 features without coordinates | 0.8255 |
| All 44 features | 0.8819 |

The complete feature configuration achieves the highest Dice score within the evaluated acquisition.

### Performance Benchmark

| Backend | Total execution time |
|---|---:|
| SciPy / NumPy | 99.05 s |
| OpenCV | 99.45 s |

OpenCV improves the execution time of several individual image processing operations. However, the complete pipeline has comparable execution times with both backends.

Detailed benchmark results are available in `outputs/benchmarks/`.

## Technology Stack

| Category | Technology |
|---|---|
| Programming | Python 3.12 |
| Image Processing | OpenCV, Scikit-image |
| Scientific Computing | NumPy, SciPy |
| Machine Learning | Scikit-learn |
| Data Analysis | Pandas |
| Data Visualisation | Matplotlib, Plotly |
| Interactive Application | Streamlit |
| Terminal Reporting | Rich |
| Testing | Pytest |
| Configuration | YAML |
| Version Control | Git, GitHub |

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
│   └── tables/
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

The exact dependency versions used in the Windows validation environment are recorded in `requirements-lock.txt`.

## Usage

### Processing Pipeline

```bash
python scripts/run_pipeline.py
```

### Performance Benchmark

```bash
python scripts/run_benchmark.py
```

### Verify Results

```bash
python scripts/verify_results.py
```

### Verify Experiments

```bash
python scripts/verify_experiments.py
```

### Launch the Application

```bash
streamlit run streamlit_app.py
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
python -m pytest -q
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

## Limitations

The evaluation is retrospective and limited to a single fluoroscopic acquisition.

The reported metrics describe performance within this acquisition and do not establish generalisation to independent patients, imaging systems or clinical environments.

The project is intended for research and educational purposes, not clinical use.

## Author

**Denos Kume**

MSc Control & Robotics  
Data Science, Signal & Image Processing  
Centrale Nantes, France

[GitHub](https://github.com/denoskume)
