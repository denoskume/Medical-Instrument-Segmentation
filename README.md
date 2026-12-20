# Medical Instrument Segmentation (MIS)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) [![Release](https://img.shields.io/github/v/release/denoskume/Medical-Instrument-Segmentation)](https://github.com/denoskume/Medical-Instrument-Segmentation/releases/latest) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://medical-instrument-segmentation.streamlit.app/)

An experimental pipeline for segmentation and continuous tracing of guidewires and microcatheters in fluoroscopic images, comparing motion-based processing, Extra Trees pixel classification and beam search.

Recorded mean Dice: **0.8819** on ten frames from one acquisition with a two-pixel-dilated reference mask. These are experimental results, not clinical validation.

<a href="https://denoskume.github.io/portfolio/#/mis" target="_blank" rel="noopener noreferrer">Read the project report</a>

## Quick start

```bash
git clone https://github.com/denoskume/Medical-Instrument-Segmentation.git
cd Medical-Instrument-Segmentation
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

<a href="https://denoskume.github.io/portfolio/#/mis/methodology/implementation" target="_blank" rel="noopener noreferrer">Reproduction steps</a>

## Project documentation

<a href="https://denoskume.github.io/portfolio/#/mis/overview" target="_blank" rel="noopener noreferrer">Overview</a> · <a href="https://denoskume.github.io/portfolio/#/mis/data" target="_blank" rel="noopener noreferrer">Data</a> · <a href="https://denoskume.github.io/portfolio/#/mis/methodology" target="_blank" rel="noopener noreferrer">Methodology</a> · <a href="https://denoskume.github.io/portfolio/#/mis/results" target="_blank" rel="noopener noreferrer">Results</a> · <a href="https://denoskume.github.io/portfolio/#/mis/discussion" target="_blank" rel="noopener noreferrer">Discussion</a>

<a href="https://medical-instrument-segmentation.streamlit.app/" target="_blank" rel="noopener noreferrer">Live application</a> · <a href="https://denoskume.github.io/portfolio/#/mis/discussion/references" target="_blank" rel="noopener noreferrer">References and credits</a>
