"""Bounded image and optional reference-mask decoding.

Need: handle independent fluoroscopic inputs without acquisition-specific filenames.
Approach: inspect image headers, retain grayscale sample values and require explicit
binary annotation polarity.
Workflow: decode a single raster, validate dimensions and finite values,
then decode a matching annotation only when evaluation is requested.
"""
from io import BytesIO

import numpy as np
from PIL import Image

MAX_BYTES = 12 * 1024 * 1024
MAX_DIMENSION = 1024


def decode_image(payload: bytes) -> np.ndarray:
    """Decode a grayscale PNG, TIFF or JPEG without resizing the original pixels."""
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("Image must be nonempty and at most 12 MiB.")
    with Image.open(BytesIO(payload)) as image:
        if image.format not in ("PNG", "TIFF", "JPEG"):
            raise ValueError("Use PNG, TIFF or JPEG.")
        if getattr(image, "n_frames", 1) != 1 or not all(32 <= x <= MAX_DIMENSION for x in image.size):
            raise ValueError("Use a single image with dimensions 32–1024 pixels.")
        if image.mode not in ("L", "I", "I;16", "I;16B", "I;16L", "F", "1"):
            raise ValueError("Use a grayscale image, without color overlays.")
        result = np.asarray(image, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Image contains invalid values.")
    return result


def decode_mask(payload: bytes, shape: tuple[int, int], foreground: str) -> np.ndarray:
    """Read an exact binary mask, with explicitly chosen foreground polarity."""
    mask = decode_image(payload)
    if mask.shape != shape:
        raise ValueError("Reference mask dimensions must equal image dimensions.")
    values = np.unique(mask)
    if not np.isin(values, [0, 1, 255, 65535]).all() or len(values) > 2:
        raise ValueError("Use a binary reference mask (not an overlay).")
    if foreground not in ("white", "black"):
        raise ValueError("Select reference foreground polarity.")
    return mask > 0 if foreground == "white" else mask == 0
