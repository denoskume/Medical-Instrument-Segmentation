# Medical Instrument Segmentation

**Computer Vision · Image Processing · Machine Learning · Medical Imaging**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green)](https://opencv.org/) [![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)](https://scikit-learn.org/) [![Regression tests](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) [![Release](https://img.shields.io/github/v/release/denoskume/Medical-Instrument-Segmentation)](https://github.com/denoskume/Medical-Instrument-Segmentation/releases/latest) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://medical-instrument-segmentation.streamlit.app/)

[Project portfolio](https://denoskume.github.io/portfolio/#/mis) · [Interactive application](https://medical-instrument-segmentation.streamlit.app/) · [Scientific methodology](docs/methodology.md)

---

## 1. Project Overview

This project investigates the **automatic segmentation and continuous tracing of guidewires and microcatheters** in fluoroscopic images.

The study compares classical image processing techniques with a machine learning approach combining:

- Handcrafted feature extraction
- Extra Trees classification
- Beam search path reconstruction

The objective is to evaluate how **spatial, temporal and geometric information** can improve the detection of thin medical instruments in low-contrast images.

> **Key Result**
>
> The complete learning-based approach achieved a **mean Dice score of 0.8819** across ten frames from a single fluoroscopic acquisition.

### Visual Overview

![Frame 291 from fluoroscopy to error overlay](outputs/review/frame_291_review.png)

*Figure 1. Original fluoroscopic image, enhanced image, manual tracing, predicted segmentation mask and error overlay for frame 291.*

---

## 2. Problem Statement

Segmenting medical instruments in fluoroscopic images presents several technical challenges:

- **Low contrast:** Instruments are difficult to distinguish from surrounding anatomical structures.
- **Thin geometry:** Guidewires and microcatheters occupy narrow, elongated regions.
- **Background interference:** Anatomical structures may exhibit similar visual characteristics.
- **Class imbalance:** Foreground pixels represent only a small proportion of each image.
- **Prediction discontinuities:** Pixel-level segmentation may produce fragmented instrument trajectories.

These characteristics make accurate segmentation and continuous instrument reconstruction particularly challenging.

### Research Question

> How can spatial, temporal and geometric information improve the segmentation and continuity of thin medical instruments in fluoroscopic sequences?

---

## 3. Objectives

The main objectives of this project are to:

1. Explore fluoroscopic images and their corresponding manual annotations.
2. Develop an image preprocessing pipeline to enhance instrument visibility.
3. Implement and evaluate classical segmentation techniques.
4. Extract discriminative spatial, appearance and temporal features.
5. Train a pixel-level machine learning classifier.
6. Reconstruct continuous instrument trajectories.
7. Compare segmentation approaches using quantitative and qualitative evaluation.
8. Investigate feature contributions and computational performance.

---

## 4. Technologies Used

| Category | Technologies | Purpose |
|:---|:---|:---|
| **Programming Language** | Python 3.12 | Project implementation |
| **Image Processing** | OpenCV, scikit-image, Pillow | Image manipulation and segmentation |
| **Numerical Computing** | NumPy, SciPy | Numerical operations and filtering |
| **Machine Learning** | Scikit-learn | Extra Trees classification |
| **Data Analysis** | Pandas | Experimental results and metrics |
| **Visualization** | Matplotlib, Plotly | Static and interactive visualizations |
| **Application** | Streamlit | Interactive exploration |
| **Configuration** | PyYAML | Experimental parameters |
| **Testing** | Pytest | Automated verification |
| **Version Control** | Git, GitHub | Source code management |
| **Deep Learning** | Not used | Classical machine learning approach |

> Dependency versions are documented in [`requirements.txt`](requirements.txt).

---

## 5. Dataset

### 5.1 Dataset Description

The dataset consists of a fluoroscopic acquisition containing medical instruments and corresponding manual annotations.

| Property | Description |
|:---|:---|
| **Imaging modality** | Fluoroscopy |
| **Image type** | Grayscale |
| **Image format** | PNG |
| **Image resolution** | 512 × 512 pixels |
| **Number of images** | 10 |
| **Frame numbers** | 201–291 |
| **Sampling interval** | 10 frames |
| **Instruments** | Guidewire and microcatheter |
| **Annotation format** | TIFF |
| **Annotations per frame** | 2 |
| **Segmentation task** | Binary segmentation |
| **Reference dilation radius** | 2 pixels |

### 5.2 Dataset Organization

Each fluoroscopic image is associated with two manual instrument tracings.

| File example | Description |
|:---|:---|
| `frame_201.png` | Original fluoroscopic image |
| `201_GuideWire.tiff` | Manual guidewire annotation |
| `201_MicroCath.tiff` | Manual microcatheter annotation |

### 5.3 Data Preparation

The preparation pipeline performs the following operations:

1. Decode and validate fluoroscopic images.
2. Load corresponding instrument annotations.
3. Mark annotation intensities below 128 as foreground.
4. Combine guidewire and microcatheter annotations.
5. Apply circular dilation with a two-pixel radius.
6. Convert grayscale intensities to floating point and divide by 255.
7. Generate processed acquisition arrays.

#### Reference Mask Construction

The combined reference mask is defined as:

$$
G = G_{\text{guidewire}} \cup G_{\text{microcatheter}}
$$

A morphological dilation is subsequently applied:

$$
G_{\text{ref}} = G \oplus B_2
$$

where $B_2$ represents a circular structuring element with a radius of two pixels.

This operation introduces a spatial tolerance around manually annotated instrument trajectories.

### 5.4 Data Availability

The source acquisition is included in the repository.

- [Source acquisition](data/raw/catheter.zip)
- [Data layout and storage](data/README.md)

The dataset is provided within the project for research and educational purposes.

---

## 6. Project Structure

```text
Medical-Instrument-Segmentation/
│
├── configs/
│   ├── pipeline.yaml
│   ├── model.yaml
│   └── experiments.yaml
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── src/
│   └── fluoroscopy/
│
├── scripts/
├── experiments/
├── outputs/
├── tests/
├── docs/
│
├── streamlit_app.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

The pipeline creates the interim and processed directories during a run.

### Directory Responsibilities

| Directory or file | Responsibility |
|:---|:---|
| `configs/` | Pipeline, model and experiment configurations |
| `data/raw/` | Original acquisition |
| `data/interim/` | Decoded acquisition snapshots |
| `data/processed/` | Prepared images and annotations |
| `src/fluoroscopy/` | Main Python package |
| `scripts/` | Pipeline execution and verification |
| `experiments/` | Experimental studies and feature ablation |
| `outputs/` | Generated results and experimental artifacts |
| `tests/` | Automated software tests |
| `docs/` | Technical and scientific documentation |
| `streamlit_app.py` | Interactive application entry point |
| `requirements.txt` | Python dependencies |
| `pyproject.toml` | Package configuration |

### Core Python Modules

| Module | Responsibility |
|:---|:---|
| `fluoroscopy.data` | Data loading and validation |
| `fluoroscopy.processing` | Image preprocessing and filtering |
| `fluoroscopy.segmentation` | Thresholding, morphology and path reconstruction |
| `fluoroscopy.learning` | Feature extraction and classification |
| `fluoroscopy.evaluation` | Segmentation metrics and comparisons |
| `fluoroscopy.reporting` | Figures, tables and reports |
| `fluoroscopy.pipeline` | Workflow orchestration |

[Software architecture](docs/architecture.md)

---

## 7. Methodology

Two main segmentation approaches were investigated:

1. **Classical image processing**
2. **Machine learning with geometric path reconstruction**

![Classical and learned segmentation workflows](docs/images/approach-comparison.svg)

*Figure 2. Classical image processing and machine learning workflows.*

### 7.1 Data Loading

The acquisition is loaded directly from the source archive.

The loading procedure verifies:

- Correspondence between images and annotations
- Image dimensions
- File integrity
- Spatial consistency

Intermediate representations are stored separately to preserve the original acquisition.

### 7.2 Data Exploration

Initial exploration focuses on understanding the characteristics of the fluoroscopic sequence.

The analysis examines:

- Image intensity distributions
- Instrument visibility
- Foreground and background pixel distributions
- Spatial characteristics of manual annotations
- Temporal changes across successive frames

The sparse and elongated nature of the foreground motivates the use of targeted pixel sampling and structure-aware evaluation metrics.

### 7.3 Image Preprocessing

#### A. Gaussian Filtering

Smooth each normalized image with a Gaussian kernel of standard deviation $\sigma=1$ pixel to reduce local noise.

$$
G_\sigma(x,y)=\frac{1}{2\pi\sigma^2}\exp\left(-\frac{x^2+y^2}{2\sigma^2}\right)
$$

#### B. Frequency-Domain Filtering

A second-order Butterworth low-pass filter attenuates high spatial frequencies. The cutoff $D_0$ is 0.25 cycles per pixel and $n=2$.

$$
H(u,v)=\frac{1}{1+(D(u,v)/D_0)^{2n}}
$$

#### C. Contrast Enhancement

Stretch each filtered frame between its 0th and 90th intensity percentiles and clip to the unit interval. Denote the prepared frame by $J_t$.

#### D. Background Subtraction

Frame 201 supplies the reference. Newly dark structures generate a positive response.

$$
D_t(x,y)=J_{201}(x,y)-J_t(x,y)
$$

Apply grayscale dilation with a two-pixel radius, then stretch the response between its 10th and 100th percentiles to obtain the motion map $I$.

[Preprocessing implementation](src/fluoroscopy/segmentation/classical.py) · [Pipeline settings](configs/pipeline.yaml)

### 7.4 Segmentation Approach

#### 7.4.1 Classical Segmentation

Three thresholding strategies were evaluated:

1. Fixed thresholding
2. Otsu thresholding
3. Gaussian mixture segmentation

The fixed thresholding method generates a binary mask according to:

$$
M(x,y)=
\begin{cases}
1 & I(x,y)>T\\
0 & \text{otherwise}
\end{cases}
$$

The selected threshold is $T=0.10$. Here 1 denotes foreground in the logical mask. The exported masks use 0 for instrument and 1 for background.

**Thresholding Comparison**

| Method | Mean Dice | Mean IoU |
|:---|---:|---:|
| **Fixed threshold** | **0.416** | 0.280 |
| Otsu | 0.412 | **0.295** |
| Gaussian mixture | 0.385 | 0.249 |

Fixed thresholding was retained because it achieved the highest mean Dice among these candidates and substantially fewer pixel disagreements.

#### 7.4.2 Feature Engineering

A total of **44 pixel-level features** were extracted.

| Feature family | Number | Purpose |
|:---|---:|:---|
| Spatial coordinates | 2 | Capture normalized pixel location |
| Appearance features | 23 | Describe intensity, edges and elongated structures |
| Temporal features | 19 | Capture changes across the acquisition |
| **Total** | **44** | |

The temporal background is estimated using the **80th percentile** of image intensities across the acquisition.

The resulting feature vector for each pixel is represented by:

$$
\mathbf{x}_i \in \mathbb{R}^{44}
$$

#### 7.4.3 Machine Learning Classification

An **Extra Trees classifier** was selected to model nonlinear relationships between heterogeneous image features.

The classifier estimates the probability of each pixel belonging to the instrument foreground.

$$
P(y=1\mid\mathbf{x}) =
\frac{1}{K}
\sum_{k=1}^{K}
P_k(y=1\mid\mathbf{x})
$$

**[Model Configuration](configs/model.yaml)**

| Parameter | Value |
|:---|---:|
| Number of estimators | 32 |
| Minimum samples per leaf | 3 |
| Random seed | 626 |
| Probability threshold | 0.5 |

**Training Sample Selection per Training Frame**

| Sample category | Quantity |
|:---|---:|
| Foreground pixels | All available |
| Nearby tissue | 3,000 |
| Dark tissue | 6,000 |
| General background | 10,000 |

Targeted sampling addresses foreground sparsity and exposes the classifier to difficult background structures.

Negative samples are drawn with replacement and may overlap across categories. If a training frame lacks instrument pixels or a required background category, training stops and identifies the frame and missing category. Substituting other pixels would change the experiment.

Guarded validation requires at least four ordered frames. With just three, holding out the first pair and excluding its immediate neighbor leaves no training frame.

### 7.5 Post-processing

#### A. Connected-Component Filtering

Binary opening with a two-pixel radius removes isolated responses. Short eight-connected components are then removed to reduce isolated false detections in the classical segmentation pipeline.

| Minimum span | Mean Dice | Minimum Dice |
|:---|---:|---:|
| **22 pixels** | 0.501 | **0.083** |
| 35 pixels | **0.521** | 0.000 |

Although the 35-pixel configuration achieved a higher average Dice, it completely missed the foreground in at least one frame.

The **22-pixel configuration** was retained to preserve detection across the evaluated sequence.

#### B. Beam Search Path Reconstruction

Pixel classification can produce disconnected instrument segments.

Beam search reconstructs continuous trajectories by exploring multiple candidate paths through the probability map.

| Parameter | Value |
|:---|---:|
| Beam width | 12 |
| Candidate headings | 36 |
| Step length | 3 pixels |
| Maximum steps | 320 |
| Entry band | 12 pixels |

The search starts near the lower edge and considers

- Accumulated evidence
- Directional continuity
- Repeated-segment constraints

The selected trajectory is converted into the final segmentation mask.

[Full scientific protocol](docs/methodology.md)

---

## 8. Experiments and Evaluation

### 8.1 Experimental Setup

| Configuration | Description |
|:---|:---|
| Programming environment | Python 3.12 |
| Processing | CPU-based |
| Default image processing backend | OpenCV |
| Reference backend | SciPy / NumPy |
| Classifier seed | 626 |
| Gaussian mixture seed | 42 |
| Evaluation strategy | Five guarded temporal folds |
| Held-out frames per fold | 2 |
| Pretrained weights | Not used |

Each fold reserves two consecutive frames for evaluation and excludes their immediate neighbours from supervised training.

> **Evaluation Scope**
>
> The temporal background uses the complete acquisition retrospectively.
>
> Consequently, the evaluation measures performance within the recorded acquisition. Independent acquisition generalization remains unverified.

### 8.2 Evaluation Metrics

Let $P$ denote the predicted foreground and $G$ the dilated reference foreground. Scores are computed per frame and averaged across frames.

#### Dice Similarity Coefficient

$$
Dice = \frac{2|P\cap G|}{|P|+|G|}
$$

Measures foreground overlap between prediction and reference.

#### Intersection over Union

$$
IoU = \frac{|P\cap G|}{|P\cup G|}
$$

Measures the intersection relative to the combined foreground region.

#### Precision

$$
Precision = \frac{TP}{TP+FP}
$$

Measures the proportion of predicted foreground pixels that are correct.

#### Recall

$$
Recall = \frac{TP}{TP+FN}
$$

Measures the proportion of annotated foreground pixels successfully detected.

#### Centerline Dice

$$
clDice =
\frac{2T_{prec}T_{sens}}
{T_{prec}+T_{sens}}
$$

Here $T_{prec}$ is the fraction of the predicted skeleton inside the reference mask. $T_{sens}$ is the fraction of the reference skeleton inside the predicted mask.

#### Additional Metrics

| Metric | Purpose |
|:---|:---|
| HD95 | Boundary distance at the 95th percentile |
| ASSD | Average symmetric surface distance |
| PSNR | Pixel-level reconstruction quality |
| SAD | Total absolute pixel disagreement |

### 8.3 Experiments

| Experiment | Configuration | Objective |
|:---|:---|:---|
| E1 | Preprocessing stages | Evaluate image enhancement |
| E2 | Fixed, Otsu and GMM | Compare thresholding strategies |
| E3 | Component span filtering | Investigate false detections |
| E4 | Extra Trees classification | Evaluate learned pixel segmentation |
| E5 | Beam search | Assess geometric continuity |
| E6 | Feature ablation | Measure feature-family contributions |
| E7 | OpenCV and SciPy/NumPy | Compare computational performance |

---

## 9. Results and Discussion

### 9.1 Qualitative Results

![Frame 221 with the lowest Dice score in the traced sequence](outputs/review/frame_221_review.png)

*Figure 3. Frame 221 had the lowest traced Dice score (0.8180).*

Frame 221 had **562 mismatched pixels**. Frame 291 (Figure 1) had **1,225 mismatched pixels** but a higher Dice score of **0.8487**. The mismatch count gives the number of incorrect pixels, while Dice scales the overlap by the sizes of the two masks. Reviewing both frames helps distinguish these two kinds of error.

[Frame-level measurements](outputs/tables/frame_metrics.csv)

### 9.2 Quantitative Results

#### A. Overall Machine Learning Performance

Evaluation across all ten frames.

| Metric | Result |
|:---|---:|
| **Mean Dice** | **0.8819** |
| Dice standard deviation | 0.0348 |
| Mean IoU | 0.7905 |
| Mean PSNR | 27.07 dB |

#### B. Comparative Performance

Frame 201 is used as the classical background reference.

The following comparison therefore covers the **nine remaining frames**. The Extra Trees column uses a 0.5 probability threshold. Beam search uses the same held-out probabilities.

| Metric | Classical | Extra Trees | Extra Trees + Beam Search |
|:---|---:|---:|---:|
| **Dice** | 0.5007 | 0.8328 | **0.8764** |
| **IoU** | 0.3522 | 0.7173 | **0.7814** |
| **Precision** | 0.4008 | 0.7946 | **0.8569** |
| **Recall** | 0.6833 | 0.8886 | **0.8985** |
| **clDice** | 0.6396 | 0.8986 | **0.9782** |
| **HD95 (px)** | 128.96 | 54.34 | **1.70** |
| **ASSD (px)** | 23.81 | 6.01 | **0.60** |

[Paired method results](outputs/tables/paired_method_analysis.csv)

#### C. Feature Ablation Study

| Feature configuration | Features | Mean Dice |
|:---|---:|---:|
| Intensity only | 1 | 0.0000 |
| Appearance | 23 | 0.4809 |
| Appearance and coordinates | 25 | 0.7115 |
| Appearance and temporal features | 42 | 0.8255 |
| **Complete configuration** | **44** | **0.8819** |

The complete configuration achieved the highest mean Dice across the ten frames.

[Ablation results](outputs/experiments/features/feature_summary.csv) · [Experiment code](experiments/feature_ablation.py)

#### D. Computational Performance

| Backend | Recorded execution time |
|:---|---:|
| SciPy / NumPy | 99.05 s |
| OpenCV | 99.45 s |

Both implementations produced matching outputs across the recorded regression checks.

These [recorded Windows timings](outputs/benchmarks/full_regression.json) include processing and export. They depend on the execution environment.

### 9.3 Discussion

The experiments highlight four main findings:

1. **Temporal features** substantially improved segmentation over appearance-only classification.
2. **Spatial coordinates** provided additional information within the evaluated acquisition.
3. **Beam search** improved centerline agreement and reduced distant boundary errors.
4. **Classical segmentation** remained sensitive to background structures and threshold selection.

> **Main Finding**
>
> The improvement in mean Dice from **0.5007 to 0.8764** represents an absolute increase of **37.57 percentage points** on the nine shared frames.

These findings remain specific to the evaluated acquisition.

---

## 10. Installation

### Prerequisites

- Python 3.12
- Git
- Python virtual environment

### Step 1 — Clone the Repository

```bash
git clone https://github.com/denoskume/Medical-Instrument-Segmentation.git
cd Medical-Instrument-Segmentation
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install -r requirements.txt
```

---

## 11. Usage

### Step 1 — Obtain the Dataset

The source acquisition is included in the repository:

```text
data/raw/catheter.zip
```

### Step 2 — Configure the Project

| Configuration file | Purpose |
|:---|:---|
| `configs/pipeline.yaml` | Image processing parameters |
| `configs/model.yaml` | Classification and tracing parameters |
| `configs/experiments.yaml` | Experimental settings |

Run commands from the repository root. The default configuration writes results to `outputs/`. Back up previous outputs before rerunning.

### Step 3 — Run the Processing Pipeline

```bash
python scripts/run_pipeline.py
```

### Step 4 — Reproduce and Verify the Results

**Verify the recorded results**

```bash
python scripts/verify_results.py --strict-source
```

**Run the feature ablation study**

```bash
python -m experiments.feature_ablation
python scripts/verify_experiments.py
```

**Run the computational benchmark**

```bash
python scripts/run_benchmark.py --full
```

**Launch the interactive application**

```bash
python -m streamlit run streamlit_app.py
```

### Expected Outputs

- Segmentation masks
- Pixel-level probability maps
- Frame-level evaluation metrics
- Comparative performance tables
- Feature ablation results
- Computational benchmark reports

A matching run should report **0.8819** mean Dice on all ten frames and **0.8764** on the nine shared frames. The strict check compares the numerical transcript at its recorded precision and the source archive hash. The feature check compares probability maps and masks pixel by pixel.

[Open the application](https://medical-instrument-segmentation.streamlit.app/)

---

## 12. Challenges and Limitations

### Technical Challenges

| Challenge | Approach | Outcome |
|:---|:---|:---|
| Low image contrast | Contrast enhancement and filtering | Improved classical segmentation |
| Foreground sparsity | Targeted pixel sampling | Enabled focused classifier training |
| Background false detections | Component filtering | Approximately 60.7% fewer false positives at the selected span |
| Fragmented predictions | Beam search | clDice increased from 0.8986 to 0.9782 |
| Temporal dependence | Guarded temporal folds | Reduced direct neighbouring-frame label reuse |
| Implementation consistency | Backend regression checks | Matching recorded numerical outputs |

### Limitations

- Ten frames from a single fluoroscopic acquisition.
- Limited diversity of instrument trajectories and anatomical conditions.
- Retrospective temporal background estimation.
- Dependence on a lower-edge instrument entry assumption.
- Reference masks incorporating a two-pixel dilation tolerance.
- No independent clinical validation.
- No physical pixel spacing for conversion to millimetres.

---

## 13. Future Improvements

- Evaluate the pipeline on independent fluoroscopic acquisitions.
- Investigate alternative instrument entry positions.
- Develop causal temporal background estimation.
- Evaluate robustness to different annotation tolerances.
- Investigate multiple independent instrument trajectories.
- Measure processing latency under real-time operating conditions.

---

## 14. Key Learnings

This project provided practical experience in:

- Medical image preprocessing and enhancement
- Spatial and frequency-domain filtering
- Handcrafted feature engineering
- Supervised pixel classification
- Geometric path reconstruction
- Experimental design and feature ablation
- Structure-aware segmentation evaluation
- Development of reproducible scientific Python workflows

> **Key Takeaway**
>
> Geometric continuity provides valuable information when segmenting thin and elongated structures.

---

## 15. References

1. Heibel et al. (2013). [Interventional Tool Tracking Using Discrete Optimization](https://doi.org/10.1109/TMI.2012.2228879). IEEE Transactions on Medical Imaging.
2. Geurts et al. (2006). [Extremely Randomized Trees](https://doi.org/10.1007/s10994-006-6226-1). Machine Learning.
3. Shit et al. (2021). [clDice — A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation](https://doi.org/10.1109/CVPR46437.2021.01629). CVPR.
4. [Dataset and storage documentation](data/README.md).

---

## 16. Author

### Denos Kume

**MSc Control and Robotics**  
Data Science, Signal and Image Processing  
École Centrale de Nantes, France

**Project collaborator** · [Oluwole Shokunbi](https://ng.linkedin.com/in/oluwole-shokunbi-mieee-reng-mnse-pmi-nifengm-7419aa71)  
**Academic supervisor** · [Prof. Diana Mateus](https://research.ec-nantes.fr/fr/annuaire/diana-mateus-lamus), Centrale Nantes / LS2N

[Portfolio](https://denoskume.github.io/portfolio/#/mis) · [GitHub](https://github.com/denoskume) · [LinkedIn](https://www.linkedin.com/in/denoskume)

[Overview](https://denoskume.github.io/portfolio/#/mis/overview) · [Data](https://denoskume.github.io/portfolio/#/mis/data) · [Methodology](https://denoskume.github.io/portfolio/#/mis/methodology) · [Results](https://denoskume.github.io/portfolio/#/mis/results) · [Discussion](https://denoskume.github.io/portfolio/#/mis/discussion)
