"""Result table access for the review workspace.

Problem
-------
The application must use the same computed evidence as the terminal.

Approach
--------
Load persisted CSV tables without recomputing metrics. Associate feature
studies only with the acquisition digest recorded in the manifest.

Workflow
--------
Locate available tables, verify source identity, return named DataFrames for
visualization and download.
"""

import json
from pathlib import Path

import pandas as pd

TABLE_NAMES = (
    "frame_metrics", "sequence_metrics", "trial_metrics", "frame_comparison",
    "dataset_manifest", "descriptive_statistics", "comparative_analysis", "geometry",
    "data_audit", "structural_metrics", "trial_frame_metrics", "trial_analysis",
    "span_frame_metrics", "span_analysis", "paired_method_analysis", "validation_folds",
    "feature_catalog",
)


def load_tables(root: Path) -> dict[str, pd.DataFrame]:
    """Load completed-run tables and include feature experiments only if their archive identity matches the run manifest.

    Parameters
    ----------
    root : Path
        Run directory containing tables and the review manifest.

    Returns
    -------
    dict
        Tables keyed by stem, with acquisition-matched feature results.
    """
    root = Path(root)
    tables = {name: pd.read_csv(root / "tables" / f"{name}.csv")
              for name in TABLE_NAMES if (root / "tables" / f"{name}.csv").is_file()}
    feature_summary = root / "experiments/features/feature_summary.csv"
    if feature_summary.is_file():
        summary = pd.read_csv(feature_summary)
        # Do not combine feature experiments from a different source archive.
        manifest_file = root / "review/run_manifest.json"
        if manifest_file.is_file():
            source_digest = json.loads(manifest_file.read_text(encoding="utf-8"))["input_sha256"]
            if summary["archive_sha256"].eq(source_digest).all():
                tables["feature_summary"] = summary
    return tables


def format_table(table: pd.DataFrame, precision: int = 4) -> str:
    """Format a DataFrame for plain-text reporting, with display-only rounding.

    Parameters
    ----------
    table : DataFrame
        Rows to render without the DataFrame index.
    precision : int, optional
        Decimal places for displayed floating-point values.

    Returns
    -------
    str
        Text representation using the requested display precision.
    """
    return table.to_string(index=False, float_format=lambda value: f"{value:.{precision}f}")
