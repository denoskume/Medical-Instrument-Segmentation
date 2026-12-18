# Developer guide

## Technology Stack

<p>
  <img src="images/stack/python.svg" alt="Python">
  &nbsp;
  <img src="images/stack/opencv.svg" alt="OpenCV">
  &nbsp;
  <img src="images/stack/scikitlearn.svg" alt="Scikit-learn">
  &nbsp;
  <img src="images/stack/pandas.svg" alt="Pandas">
  &nbsp;
  <img src="images/stack/numpy.svg" alt="NumPy">
  &nbsp;
  <img src="images/stack/streamlit.svg" alt="Streamlit">
</p>

Additional dependencies (SciPy, Scikit-image, Pillow, Matplotlib, Plotly, Rich, Pytest and PyYAML) are documented in [requirements.txt](../requirements.txt).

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

The dataset is available in [`data/raw/`](../data/raw/), the configuration in [`configs/`](../configs/), the evaluation metrics in [`reference/`](../reference/) and the experimental results in [`outputs/`](../outputs/). Follow [Installation](getting-started.md#installation), [Usage](getting-started.md#usage) and [Validation](#validation) to run the pipeline and verify its results. The [scientific methodology](methodology.md) describes the evaluation protocol.

## Detailed technical documentation

- [Architecture](architecture.md)
- [Validation protocol](validation.md)
- [Scientific methodology](methodology.md)

## Maintaining the documentation site

Edit the Markdown pages in `docs/`. With Pandoc 3.x installed, regenerate the static HTML from the repository root:

```bash
python docs/tools/build_site.py
```

The generated pages and shared stylesheet live in `docs/`. Commit them together with the Markdown changes. The site requires no JavaScript framework or runtime service; it can be served directly by GitHub Pages from the `main` branch, `/docs` folder.
