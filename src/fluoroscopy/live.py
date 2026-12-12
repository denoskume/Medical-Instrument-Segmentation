"""Interactive execution of the annotated acquisition pipeline.

Need: produce new segmentation masks and metrics rather than replay saved arrays.
Approach: validate a bounded acquisition archive and call the complete pipeline
in an isolated temporary workspace, with stage notifications.
Workflow: inspect the archive, run the selected backend, read computed arrays
and metrics, package numerical exports, then remove temporary files.
The supervised workflow requires annotations and is not independent clinical inference.
"""
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from PIL import Image

from fluoroscopy.data.loader import discover_frame_numbers
from fluoroscopy.pipeline import run_pipeline

MAX_ARCHIVE_BYTES = 24 * 1024 * 1024
MAX_FRAMES = 10
MIN_FRAMES = 6
MAX_DIMENSION = 512


def validate_archive(path: Path) -> tuple[int, ...]:
    """Validate acquisition structure and bound decoded image dimensions.

    Parameters
    ----------
    path : Path
        ZIP archive containing catheter/frame_N.png and paired TIFF tracings.

    Returns
    -------
    tuple of int
        Ordered frame identifiers for a guarded temporal study.
    """
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("ZIP exceeds the 24 MiB limit.")
    with ZipFile(path) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        if len(names) != len(set(names)) or len(names) > 100:
            raise ValueError("Duplicate or excessive archive members.")
        if sum(item.file_size for item in members) > 64 * 1024 * 1024:
            raise ValueError("Expanded acquisition exceeds 64 MiB.")
        numbers = discover_frame_numbers(path)
        if not MIN_FRAMES <= len(numbers) <= MAX_FRAMES:
            raise ValueError("Supply 6–10 annotated frames for guarded temporal validation.")
        expected_shape = None
        for number in numbers:
            for name in (f"frame_{number}.png", f"{number}_GuideWire.tiff", f"{number}_MicroCath.tiff"):
                member = f"catheter/{name}"
                if member not in names:
                    raise ValueError(f"Missing paired input: {member}")
                with Image.open(BytesIO(archive.read(member))) as image:
                    if not all(32 <= dimension <= MAX_DIMENSION for dimension in image.size):
                        raise ValueError("Each image dimension must be between 32 and 512 pixels.")
                    # Keep the existing decoder conventions: PNG intensity frames are
                    # grayscale, while TIFF annotations may have palette, color or alpha channels.
                    if name.endswith(".png") and image.mode != "L":
                        raise ValueError(f"{member}: use 8-bit grayscale PNG frames.")
                    if name.endswith(".tiff") and image.format != "TIFF":
                        raise ValueError(f"{member}: expected a TIFF annotation.")
                    # The scientific decoder reads the first TIFF image and its first channel.
                    # Header checks do not replace the pipeline’s own decoding and validation.
                    if expected_shape is None:
                        expected_shape = image.size
                    if image.size != expected_shape:
                        raise ValueError("All frames and annotations must have identical dimensions.")
    return numbers


class StageReporter:
    """Forward stage transitions without duplicating scientific computations."""

    def __init__(self, callback: Callable | None):
        self.callback = callback

    def stage(self, title: str) -> None:
        """Notify the presentation layer when the next stage begins."""
        if self.callback:
            self.callback(title)

    def table(self, *args, **kwargs) -> None:
        """The live view reads the completed scientific tables directly."""


def execute_acquisition(payload: bytes, backend: str = "opencv",
                        progress: Callable | None = None) -> dict:
    """Run the full pipeline and return newly computed masks, scores and exports.

    Parameters
    ----------
    payload : bytes
        Valid annotated acquisition ZIP.
    backend : str
        OpenCV or reference SciPy/NumPy implementation.
    progress : callable, optional
        Receives actual pipeline stage titles.

    Returns
    -------
    dict
        Lossless review arrays, probability maps, metric tables, elapsed
        seconds and a ZIP of generated masks and numerical reports.
    """
    if not payload or len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("Supply a nonempty ZIP of at most 24 MiB.")
    start = perf_counter()
    with TemporaryDirectory(prefix="mis-live-") as directory:
        root = Path(directory)
        source = root / "acquisition.zip"
        source.write_bytes(payload)
        validate_archive(source)
        output = root / "run"
        run_pipeline(source, output, show=False, backend_name=backend,
                     reporter=StageReporter(progress))
        with np.load(output / "arrays/review_arrays.npz", allow_pickle=False) as arrays:
            review = {name: arrays[name] for name in arrays.files}
        with np.load(output / "arrays/prediction_scores.npz", allow_pickle=False) as scores:
            review["probabilities"] = scores["probabilities"]
        metrics = pd.read_csv(output / "tables/frame_metrics.csv")
        comparison = pd.read_csv(output / "tables/frame_comparison.csv")
        packed = BytesIO()
        # Do not export source images or uploaded archive bytes.
        with ZipFile(packed, "w", compression=ZIP_DEFLATED) as archive:
            for folder in ("masks", "tables", "reports"):
                for file in sorted((output / folder).glob("*")):
                    if file.is_file() and file.suffix in (".png", ".csv", ".json"):
                        archive.write(file, file.relative_to(output))
        return {"arrays": review, "metrics": metrics, "comparison": comparison,
                "archive": packed.getvalue(), "elapsed": perf_counter() - start}
