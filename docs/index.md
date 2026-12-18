# Medical Instrument Segmentation (MIS)

An experimental pipeline for segmentation and continuous tracing of guidewires and microcatheters in fluoroscopic images, comparing motion-based processing, Extra Trees pixel classification and beam search.

## Overview

Guidewires and microcatheters appear as thin, low-contrast structures against anatomical tissue in fluoroscopic images. Noise and complex backgrounds make reliable detection and continuous tracing difficult.

## Objective

Design and validate a segmentation pipeline by comparing motion-based segmentation, supervised pixel classification and continuous path tracing for accuracy and structural continuity. Evaluate the computational performance of OpenCV and SciPy/NumPy implementations on the studied acquisition.

## Project Highlights

| Mean Dice (10 frames) | Mean IoU (10 frames) | Pixel-level features | Automated tests |
|:---:|:---:|:---:|:---:|
| **88.19%** | **79.05%** | **44** | [**CI status**](https://github.com/denoskume/Medical-Instrument-Segmentation/actions/workflows/tests.yml) |

Recorded results on ten fluoroscopic frames from one acquisition, using the dilated reference mask described in [Dataset](dataset.md#dataset). The automated test status is tracked by GitHub Actions; see [Validation](developer-guide.md#validation).

## Documentation

- [Getting started](getting-started.md)
- [Dataset](dataset.md)
- [Methodology](approach.md)
- [Results](results.md)
- [Developer guide](developer-guide.md)
- [Demo](demo.md)
- [References](references.md)

