"""Scientific reference operators for numerical equivalence.

Need: verify that changing an image-processing implementation does not
silently change the scientific experiment.
Approach: define explicit SciPy/NumPy operations with matching footprints,
border conventions and eight-connectivity. Use these as the comparison arm
for the paired OpenCV benchmark, not as a second independent study.
"""
from io import BytesIO
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


def decode_image(payload, filename):
    """Read the first RGB channel or grayscale samples, converting normalized floating PNG values back to bytes."""
    image = plt.imread(BytesIO(payload), format=Path(filename).suffix[1:])
    gray = image[..., 0] if image.ndim == 3 else image
    return np.rint(255 * gray).astype(np.uint8) if np.issubdtype(gray.dtype, np.floating) else gray


def binary_dilation(image, structure):
    """Apply the supplied Boolean footprint with SciPy background-border semantics."""
    return ndimage.binary_dilation(image, structure=structure)


def binary_opening(image, structure, border_value=0):
    """Apply binary opening with explicit border polarity."""
    return ndimage.binary_opening(image, structure=structure, border_value=border_value)


def grey_dilation(image, footprint):
    """Apply the footprint maximum with SciPy reflected borders."""
    return ndimage.grey_dilation(image, footprint=footprint)


def maximum_filter(image, size):
    """Return the local maximum using SciPy window and anchor conventions."""
    return ndimage.maximum_filter(image, size)


def threshold(image, value):
    """Apply strict greater-than thresholding without changing the array type."""
    return image > value


def retain_components(image, minimum_span):
    """Label diagonal-connected foreground and select bounding spans rather than areas."""
    labels, component_count = ndimage.label(image, structure=np.ones((3, 3), dtype=bool))
    retained_labels = np.zeros(component_count + 1, dtype=bool)
    for label, component_bounds in enumerate(ndimage.find_objects(labels), start=1):
        height, width = (axis.stop - axis.start for axis in component_bounds)
        retained_labels[label] = max(height, width) >= minimum_span
    return retained_labels[labels]


def count_components(image):
    """Count eight-connected foreground regions."""
    return ndimage.label(image, structure=np.ones((3, 3)))[1]
