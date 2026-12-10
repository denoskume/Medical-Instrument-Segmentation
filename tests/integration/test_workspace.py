"""Validate the new workspace boundaries without using medical data."""
from io import StringIO
from pathlib import Path, PureWindowsPath
import hashlib
import json

import numpy as np
import pandas as pd
from rich.console import Console

from fluoroscopy.backends import use_backend
from fluoroscopy.config import PROCESSING
from fluoroscopy.data.loader import discover_frame_numbers, load_fluoroscopy_sequence
from fluoroscopy.data.storage import save_prepared_acquisition
from fluoroscopy.reporting.console import render_table
from fluoroscopy.reporting.tables import load_tables

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "acquisition.zip"


def test_data_lifecycle_preserves_source_and_prepared_values(tmp_path):
    """The prepared snapshot must equal the arrays consumed by segmentation."""
    source_digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    with use_backend("opencv"):
        frame_numbers = discover_frame_numbers(FIXTURE)
        frames, annotations = load_fluoroscopy_sequence(FIXTURE, frame_numbers)
        save_prepared_acquisition(tmp_path, FIXTURE, source_digest,
                                  frame_numbers, frames, annotations, "opencv")
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == source_digest
    decoded = tmp_path / "interim" / source_digest / "opencv" / "decoded_acquisition.npz"
    with np.load(decoded, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["numbers"], frame_numbers)
        np.testing.assert_array_equal(arrays["frames"].astype(float) / 255, frames)
        assert arrays["guidewire"].shape == arrays["microcatheter"].shape == frames.shape
    # Derive the expected key independently from the full processing identity.
    # Resolve the current snapshot explicitly rather than selecting a stale one.
    processing_digest = hashlib.sha256(
        json.dumps(PROCESSING, sort_keys=True).encode("utf-8")
    ).hexdigest()
    acquisition_identity = {
        "source_sha256": source_digest,
        "backend": "opencv",
        "processing_sha256": processing_digest,
    }
    acquisition_digest = hashlib.sha256(
        json.dumps(acquisition_identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    prepared = tmp_path / "processed" / "opencv" / acquisition_digest / "prepared_acquisition.npz"
    with np.load(prepared, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["frames"], frames)
        np.testing.assert_array_equal(arrays["instrument_annotations"], annotations)
    provenance = json.loads((prepared.parent / "provenance.json").read_text())
    assert provenance["source_sha256"] == source_digest
    assert provenance["processing_sha256"] == processing_digest
    assert provenance["backend"] == "opencv"
    assert provenance["acquisition_sha256"] == prepared.parent.name == acquisition_digest

    # Exercise the path layout against a representative Windows pytest root.
    # PureWindowsPath makes the regression check portable across CI platforms.
    windows_root = PureWindowsPath(
        r"C:\Users\developer\AppData\Local\Temp\pytest-of-developer"
        r"\pytest-4\test_data_lifecycle_preserves_0"
    )
    windows_prepared = windows_root.joinpath(*prepared.relative_to(tmp_path).parts)
    assert len(str(windows_prepared)) < 260


def test_table_rendering_does_not_change_precision():
    """Presentation rounds numbers and preserves undefined statistics as N/A."""
    measurements = pd.DataFrame({"frame": [201, 211], "Dice": [0.881923, np.nan]})
    snapshot = measurements.copy(deep=True)
    terminal = StringIO()
    render_table(measurements, "Frame performance", console=Console(file=terminal, width=100))
    assert "0.8819" in terminal.getvalue()
    assert "N/A" in terminal.getvalue()
    pd.testing.assert_frame_equal(measurements, snapshot, check_exact=True)


def test_feature_table_must_match_source_identity(tmp_path):
    """A different acquisition's experiment must not enter the review workspace."""
    (tmp_path / "tables").mkdir()
    pd.DataFrame({"frame": [201], "Dice": [0.8]}).to_csv(
        tmp_path / "tables/frame_metrics.csv", index=False)
    (tmp_path / "review").mkdir()
    (tmp_path / "review/run_manifest.json").write_text(json.dumps({"input_sha256": "expected"}))
    experiment = tmp_path / "experiments/features"
    experiment.mkdir(parents=True)
    pd.DataFrame({"archive_sha256": ["other"]}).to_csv(experiment / "feature_summary.csv", index=False)
    assert set(load_tables(tmp_path)) == {"frame_metrics"}
    pd.DataFrame({"archive_sha256": ["expected"]}).to_csv(experiment / "feature_summary.csv", index=False)
    assert "feature_summary" in load_tables(tmp_path)
