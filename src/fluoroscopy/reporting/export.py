"""Lossless binary-mask delivery and verification.

Problem
-------
Downstream consumers require exact class values, not rescaled display images.
Save one grayscale byte per pixel with labels 0 and 1.

Approach
--------
Use OpenCV PNG encoding, or the numerical backend's PNG writer, then decode
the file and verify every pixel before accepting the export.

Workflow
--------
Encode each mask, read back, compare with the computed array.
"""
import struct
import zlib
import matplotlib.pyplot as plt
import numpy as np
import cv2
from fluoroscopy.backends import backend, opencv_backend


def write_binary_png(path, mask):
    """Write a grayscale PNG preserving the literal binary samples, without palette scaling.

    Parameters
    ----------
    path : Path
        Destination filename for the encoded output.
    mask : ndarray
        Two-dimensional binary array with 0 for instrument and 1 for background.
    """
    # Store one 8-bit grayscale sample per pixel; no palette or intensity rescaling.
    height, width = mask.shape
    def chunk(kind, payload):
        """Pack a PNG chunk with its length and a CRC over the type and payload."""
        checksum = zlib.crc32(kind + payload)
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    rows = b"".join(bytes([0]) + row.tobytes() for row in mask)
    path.write_bytes(bytes.fromhex("89504e470d0a1a0a") + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def export_masks(output_dir, frame_numbers, output_masks):
    """Export every binary mask with the active backend, read it back and verify pixel equality before returning the mask directory.

    Parameters
    ----------
    output_dir : Path
        Run directory for tables and generated artifacts.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    output_masks : ndarray
        Predictions in acquisition order, 0 for instrument and 1 for background.

    Returns
    -------
    Path
        Directory of binary PNGs verified by decoding and comparing every pixel.
    """
    mask_directory = output_dir / "masks"
    mask_directory.mkdir(exist_ok=True)
    for number, mask in zip(frame_numbers, output_masks, strict=True):
        path = mask_directory / f"mask_{number}.png"
        # Encode literal 0/1 bytes rather than multiplying by 255 for visibility.
        if backend() is opencv_backend:
            ok, encoded = cv2.imencode(".png", mask)
            if not ok:
                raise OSError(f"Failed to encode {path}")
            path.write_bytes(encoded.tobytes())
            decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            assert np.array_equal(decoded, mask)
        else:
            write_binary_png(path, mask)
            assert np.array_equal(np.rint(255 * plt.imread(path)).astype(np.uint8), mask)
    print(f"Verified {len(output_masks)} grayscale PNG masks.")
    return mask_directory
