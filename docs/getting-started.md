# Getting started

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
