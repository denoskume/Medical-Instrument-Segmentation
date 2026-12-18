# Medical Instrument Segmentation (MIS)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) [![Release](https://img.shields.io/github/v/release/denoskume/Medical-Instrument-Segmentation)](https://github.com/denoskume/Medical-Instrument-Segmentation/releases/latest) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://medical-instrument-segmentation.streamlit.app/)

An experimental pipeline for segmentation and continuous tracing of guidewires and microcatheters in fluoroscopic images, comparing motion-based processing, Extra Trees pixel classification and beam search.

Recorded mean Dice: **0.8819** on ten frames from one acquisition with a two-pixel-dilated reference mask. These are experimental results, not clinical validation.

## Quick start

```bash
git clone https://github.com/denoskume/Medical-Instrument-Segmentation.git
cd Medical-Instrument-Segmentation
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

See the [getting started guide](docs/getting-started.md) for environment setup and experiment commands.

## Links

- [Documentation](docs/index.md)
- [Dataset](docs/dataset.md)
- [Methodology](docs/approach.md)
- [Results and limitations](docs/results.md)
- [Developer guide](docs/developer-guide.md)
- [Demo](docs/demo.md) · [Live application](https://medical-instrument-segmentation.streamlit.app/)
- [References and credits](docs/references.md)
