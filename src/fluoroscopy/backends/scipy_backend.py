"""Scientific reference operators for numerical equivalence.

Problem
-------
Verify that changing an image-processing implementation does not silently
change the scientific experiment.

Approach
--------
Define explicit SciPy/NumPy operations with matching footprints, border
conventions and eight-connectivity. Use these as the comparison arm for the
paired OpenCV benchmark, not as a second independent study.

Workflow
--------
Decode one plane, apply the requested operator and return the result.
"""
from io import BytesIO
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


def decode_image(payload, filename):
    """Read the first RGB channel or grayscale samples, converting normalized floating PNG values back to bytes.

    Parameters
    ----------
    payload : bytes
        Encoded image from the acquisition ZIP.
    filename : str
        Image filename including its format extension.

    Returns
    -------
    ndarray
        Decoded grayscale plane at the acquisition intensity scale.
    """
    image = plt.imread(BytesIO(payload), format=Path(filename).suffix[1:])
    gray = image[..., 0] if image.ndim == 3 else image
    return np.rint(255 * gray).astype(np.uint8) if np.issubdtype(gray.dtype, np.floating) else gray


def binary_dilation(image, structure):
    """Apply the supplied Boolean footprint with SciPy background-border semantics.

    Parameters
    ----------
    image : ndarray
        Two-dimensional logical mask with True for foreground.
    structure : ndarray
        Boolean footprint defining the active neighbors.

    Returns
    -------
    ndarray
        Boolean foreground expanded by the supplied footprint.
    """
    return ndimage.binary_dilation(image, structure=structure)


def binary_opening(image, structure, border_value=0):
    """Apply binary opening with explicit border polarity.

    Parameters
    ----------
    image : ndarray
        Two-dimensional logical mask with True for foreground.
    structure : ndarray
        Boolean footprint defining the active neighbors.
    border_value : int
        Value assigned to pixels beyond the boundary, zero by default.

    Returns
    -------
    ndarray
        Boolean result after erosion followed by dilation.
    """
    return ndimage.binary_opening(image, structure=structure, border_value=border_value)


def grey_dilation(image, footprint):
    """Apply the footprint maximum with SciPy reflected borders.

    Parameters
    ----------
    image : ndarray
        Two-dimensional input plane in row, column order.
    footprint : ndarray
        Support over which to propagate local maxima.

    Returns
    -------
    ndarray
        Local maximum intensity at each pixel.
    """
    return ndimage.grey_dilation(image, footprint=footprint)


def maximum_filter(image, size):
    """Return the local maximum using SciPy window and anchor conventions.

    Parameters
    ----------
    image : ndarray
        Two-dimensional input plane in row, column order.
    size : int
        Window width in pixels along each axis.

    Returns
    -------
    ndarray
        Window maxima with the input shape.
    """
    return ndimage.maximum_filter(image, size)


def threshold(image, value):
    """Select foreground with a strict intensity comparison.

    Parameters
    ----------
    image : ndarray
        Two-dimensional input plane in row, column order.
    value : float
        Strict lower bound for foreground intensity.

    Returns
    -------
    ndarray
        Boolean mask with True only where the response exceeds value.

    Examples
    --------
    >>> import numpy as np
    >>> threshold(np.array([[0.1, 0.2]]), 0.1).tolist()
    [[False, True]]
    """
    return image > value


def retain_components(image, minimum_span):
    """Label diagonal-connected foreground and select bounding spans rather than areas.

    Parameters
    ----------
    image : ndarray
        Two-dimensional logical mask with True for foreground.
    minimum_span : int
        Minimum bounding width or height in pixels, inclusive.

    Returns
    -------
    ndarray
        Boolean union of eight-connected regions meeting the span criterion.
    """
    labels, component_count = ndimage.label(image, structure=np.ones((3, 3), dtype=bool))
    retained_labels = np.zeros(component_count + 1, dtype=bool)
    for label, component_bounds in enumerate(ndimage.find_objects(labels), start=1):
        height, width = (axis.stop - axis.start for axis in component_bounds)
        retained_labels[label] = max(height, width) >= minimum_span
    return retained_labels[labels]


def count_components(image):
    """Count eight-connected foreground regions.

    Parameters
    ----------
    image : ndarray
        Two-dimensional logical mask with True for foreground.

    Returns
    -------
    int
        Number of eight-connected foreground components.
    """
    return ndimage.label(image, structure=np.ones((3, 3)))[1]
