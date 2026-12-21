"""Acquisition decoding and annotation construction.

Problem
-------
Every fluoroscopic frame must have its matching guidewire and microcatheter
tracing before the sequence can be evaluated.

Approach
--------
Read ZIP members directly, preserve sample values and normalize images to [0,
1]. Merge the two tracings into one instrument class and expand by a two-pixel
disk to define the evaluation tolerance.

Workflow
--------
Discover ordered frame IDs, decode pairs, check shape and archive integrity,
construct instrument masks, return aligned arrays. The Boolean annotation uses
True for instrument; exported masks use 0.
"""
from pathlib import Path
from zipfile import ZipFile
import hashlib

import numpy as np

from fluoroscopy.config import disk_footprint
from fluoroscopy.backends import backend


def discover_frame_numbers(archive_path: Path) -> tuple[int, ...]:
    """Return sorted numeric frame IDs from the acquisition PNG filenames. Ordering is temporal, not lexicographic.

    Parameters
    ----------
    archive_path : Path
        ZIP containing images and corresponding manual tracings.

    Returns
    -------
    tuple
        Frame identifiers sorted by acquisition number.
    """
    # Numeric order is required for background selection and temporal folds.
    with ZipFile(archive_path) as archive:
        return tuple(sorted(
            int(Path(path).stem.removeprefix("frame_"))
            for path in archive.namelist() if Path(path).match("catheter/frame_*.png")
        ))


def read_grayscale_image(archive: ZipFile, filename: str) -> np.ndarray:
    """Decode one named member using the active backend and the acquisition sample convention.

    Parameters
    ----------
    archive : ZipFile
        Open archive containing the catheter directory.
    filename : str
        Image filename including its format extension.

    Returns
    -------
    ndarray
        Single-channel image at the original intensity scale.
    """
    return backend().decode_image(archive.read(f"catheter/{filename}"), filename)


def load_fluoroscopy_sequence(archive_path: Path, frame_numbers: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Load aligned image and annotation arrays.

    Parameters
    ----------
    archive_path : Path
        Source ZIP containing the PNG frames and the two TIFF tracing series.
    frame_numbers : sequence of int
        Ordered frame identifiers, shared by every returned array.

    Returns
    -------
    frames : ndarray
        Normalized float images with shape (N, H, W).
    reference_masks : ndarray
        Boolean instrument masks expanded by the configured circular tolerance.

    Raises
    ------
    ValueError
        If any paired image and tracing has a different shape.
    """
    frames, reference_masks = [], []
    with ZipFile(archive_path) as archive:
        for frame_number in frame_numbers:
            frame = read_grayscale_image(archive, f"frame_{frame_number}.png")
            guidewire = read_grayscale_image(archive, f"{frame_number}_GuideWire.tiff")
            microcatheter = read_grayscale_image(archive, f"{frame_number}_MicroCath.tiff")
            if guidewire.shape != frame.shape or microcatheter.shape != frame.shape:
                raise ValueError(f"Image and annotation dimensions differ for frame {frame_number}.")
            # Dark pixels in either tracing count as foreground; the task treats both instruments as one class.
            instrument_mask = (guidewire < 128) | (microcatheter < 128)
            # Allow a two-pixel tolerance around the manual tracing when scoring predictions.
            reference_masks.append(backend().binary_dilation(instrument_mask, structure=disk_footprint))
            # Use floating-point normalization before subtraction; uint8 differences would wrap.
            frames.append(frame.astype(float) / 255)
    return np.stack(frames), np.stack(reference_masks)


def validate_acquisition(archive_path: Path, frame_numbers: tuple[int, ...], frames: np.ndarray) -> str:
    """Reject duplicate archive members, missing pairs, nonfinite images and insufficient frame counts. Return the SHA-256 digest of the immutable ZIP.

    Parameters
    ----------
    archive_path : Path
        ZIP containing images and corresponding manual tracings.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    frames : ndarray
        Normalized grayscale stack (frames, height, width) in time order.

    Returns
    -------
    str
        SHA-256 digest of the checked source archive.

    Raises
    ------
    ValueError
        Members are duplicated or missing, or no usable frame pair exists.
    """
    with ZipFile(archive_path) as archive:
        members = archive.namelist()
        if len(set(members)) != len(members):
            raise ValueError("Duplicate filenames in the acquisition archive.")
        for number in frame_numbers:
            for filename in [f"frame_{number}.png", f"{number}_GuideWire.tiff", f"{number}_MicroCath.tiff"]:
                if f"catheter/{filename}" not in members:
                    raise ValueError(f"Missing input for frame {number}: {filename}")
    if len(frame_numbers) < 2 or not np.isfinite(frames).all():
        raise ValueError("A valid reference and at least one subsequent frame are required.")
    # Hash the ZIP bytes, not its decoded contents: this verifies exact source identity.
    archive_digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    print(f"Paired inputs verified for {len(frames)} frames. Source SHA-256: {archive_digest}")
    return archive_digest
