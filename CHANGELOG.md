# Medical Instrument Segmentation (MIS) — v1.0.0

First public research release of the medical instrument segmentation and continuous tracing pipeline for fluoroscopic images.

## Highlights

- Modular Python implementation with classical image processing, Extra Trees pixel classification and beam-search path tracing.
- Reproducible acquisition preparation, 44-feature extraction, quantitative evaluation, feature ablation and backend benchmarking.
- Interactive Streamlit workspace with recorded results and image review from completed pipeline outputs.
- Source acquisition, selected derived results, reference metrics, methodology, automated regression tests and environment requirements.

## Recorded scientific results

| Metric | Value |
|---|---:|
| Mean Dice | 0.8819 |
| Mean IoU | 0.7905 |
| Mean PSNR | 27.07 dB |
| clDice (nine common frames, Extra Trees + tracing) | 0.9782 |

The study uses ten 512 × 512 temporally correlated frames from one acquisition. The nine-frame common-method comparison improves Dice from 0.5007 (classical segmentation) to 0.8764 (Extra Trees + beam search).

## Validation and reproducibility

- Recorded validation: 22 automated tests, 17 result equivalence checks and 60 operator checks passed.
- GitHub Actions regression workflow covers linting, tests, synthetic-fixture backend benchmarking, feature ablation and complete-feature equivalence.
- The committed reference log and recorded execution log have identical Git blob hashes.
- Python 3.12; see the [README](README.md) for installation, execution and validation commands.

## Scope and limitations

The evaluation covers ten frames from one acquisition. Future work will focus on larger operational datasets, broader instrument trajectories and real-time processing, with the aim of adapting the developed methods to real-world industrial image analysis challenges. The retrospective temporal background and evaluation conventions are documented in [Scientific methodology](docs/methodology.md). This release is a research prototype.

Public access to the repository does not establish an unrestricted license for third-party data. The applicable source-data permissions must be checked before further redistribution.

**Authors:** Denos Kume and Oluwole Shokunbi — Centrale Nantes, France.
