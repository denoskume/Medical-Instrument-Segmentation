"""Persist a traceable acquisition at the raw/interim/processed boundaries.

Need: keep original source bytes immutable and distinguish decoded samples from
normalized model inputs. The archive digest names each derived acquisition;
a combined acquisition key identifies the processed arrays without nesting full
digests. The source and processing digests remain available in provenance.
Workflow: decode the paired source samples, save lossless interim arrays,
then persist the exact normalized arrays already passed to the pipeline.
These artifacts are for inspection, not an implicit cache of model inputs.
"""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import numpy as np
import pandas as pd
from fluoroscopy.data.loader import read_grayscale_image
from fluoroscopy.config import PROCESSING


def save_prepared_acquisition(data_root: Path, archive_path: Path, archive_digest: str,
                              frame_numbers: tuple, frames: np.ndarray,
                              annotations: np.ndarray, backend_name: str) -> None:
    """Store source-channel samples and prepared arrays without changing inputs."""
    interim_directory = Path(data_root) / "interim" / archive_digest / backend_name
    processing_digest = hashlib.sha256(json.dumps(PROCESSING, sort_keys=True).encode()).hexdigest()
    # Combine the complete source and processing digests with the backend.
    # A single directory key avoids exceeding the Windows path-length limit
    # in deeply nested workspaces while preserving the full input identity.
    acquisition_identity = {
        "source_sha256": archive_digest,
        "backend": backend_name,
        "processing_sha256": processing_digest,
    }
    acquisition_digest = hashlib.sha256(
        json.dumps(acquisition_identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    processed_directory = Path(data_root) / "processed" / backend_name / acquisition_digest
    for directory in (interim_directory, processed_directory):
        directory.mkdir(parents=True, exist_ok=True)
    # Decode the actual source annotations separately; dilation is only applied
    # in the processed representation, so the two stages remain distinguishable.
    decoded_frames, guidewire_tracings, catheter_tracings = [], [], []
    with ZipFile(archive_path) as archive:
        for number in frame_numbers:
            decoded_frames.append(read_grayscale_image(archive, f"frame_{number}.png"))
            guidewire_tracings.append(read_grayscale_image(archive, f"{number}_GuideWire.tiff"))
            catheter_tracings.append(read_grayscale_image(archive, f"{number}_MicroCath.tiff"))
    np.savez_compressed(interim_directory / "decoded_acquisition.npz", numbers=frame_numbers,
                        frames=np.stack(decoded_frames), guidewire=np.stack(guidewire_tracings),
                        microcatheter=np.stack(catheter_tracings))
    # Training labels are True for instrument; exported segmentation masks use 0.
    np.savez_compressed(processed_directory / "prepared_acquisition.npz", numbers=frame_numbers,
                        frames=frames, instrument_annotations=annotations)
    pd.DataFrame({"frame": frame_numbers, "annotation_pixels": [int(mask.sum()) for mask in annotations],
                  "height": frames.shape[1], "width": frames.shape[2]}).to_csv(
                      processed_directory / "manifest.csv", index=False)
    (processed_directory / "provenance.json").write_text(json.dumps({
        **acquisition_identity, "acquisition_sha256": acquisition_digest,
        "normalization": "decoded intensity / 255", "annotation_foreground": True,
        "morphology_radius_px": PROCESSING["morphology_radius_px"],
        "processing": PROCESSING,
    }, indent=2), encoding="utf-8")
