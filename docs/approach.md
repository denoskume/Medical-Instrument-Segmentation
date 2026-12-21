# Methodology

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

## Methodology

### Segmentation Approaches

<div align="center">
  <img src="images/approach-comparison.svg" alt="Side-by-side workflows: Classical Approach and ML-based Approach with mean Dice on nine common frames" width="740">
</div>

### Image Processing

Gaussian smoothing and Butterworth filtering reduce noise before contrast stretching. Subtracting each prepared image from the prepared reference (frame 201) highlights newly visible dark structures. Grayscale dilation and rescaling precede thresholding. Binary opening removes isolated responses, then a 22-pixel minimum span preserves elongated components.

### Feature Extraction

The 44 pixel-level features comprise 2 normalized coordinates, 23 appearance features and 19 temporal features.

### Machine Learning

The Extra Trees classifier uses 32 trees and a minimum leaf size of 3. Five consecutive two-frame test folds hold out the evaluated pair and exclude its immediate neighbours from supervised training. The image-only temporal background uses the full acquisition retrospectively.

The held-out probability maps are evaluated using a fixed threshold of 0.5 and a beam search path tracing method with a lower-edge entry prior. This isolates the contribution of tracing without additional training.

See the [scientific methodology](methodology.md) and [architecture](architecture.md) for implementation details. Explore the intermediate image stages in [Streamlit — Processing](https://medical-instrument-segmentation.streamlit.app/?view=processing).
