"""Locate disagreements between existing segmentation runs.

Usage
-----
    python scripts/diagnose_results.py --outputs outputs

Inputs
------
Point --outputs to the parent of the tables, benchmarks and experiments
directories. Missing pairs are skipped.

Workflow
--------
Join corresponding reference and OpenCV tables by observation keys. When
feature results are available, align the all_44 subset with main-run metrics
by frame.

Outputs
-------
Write difference tables under diagnostics. Inspect the reported comparisons
before interpreting an empty directory as agreement.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from fluoroscopy.reporting.console import render_table


def compare_tables(reference, candidate, keys):
    """Locate changed cells after aligning rows by observation key.

    Parameters
    ----------
    reference : Path
        Expected CSV file.
    candidate : Path
        Observed CSV with the same keys and measurement columns.
    keys : list of str
        Columns that jointly identify a unique observation.

    Returns
    -------
    DataFrame
        One row per changed metric with its key, expected value and observed value.
        Empty when all cells match.

    Raises
    ------
    ValueError
        Keys repeat or the two tables have different observations or columns.

    Notes
    -----
    Numeric values use relative and absolute tolerances of 1e-12. Matching
    missing values are treated as equal.
    """
    left = pd.read_csv(reference).set_index(keys)
    right = pd.read_csv(candidate).set_index(keys)
    if not left.index.is_unique or not right.index.is_unique:
        raise ValueError(f"Duplicate observation keys in {reference.name}")
    if set(left.index) != set(right.index) or set(left.columns) != set(right.columns):
        raise ValueError(f"Different observations or columns in {reference.name}")
    right = right.reindex(index=left.index, columns=left.columns)
    records = []
    for column in left.columns:
        expected, observed = left[column], right[column]
        if pd.api.types.is_numeric_dtype(expected) and pd.api.types.is_numeric_dtype(observed):
            same = np.isclose(expected.to_numpy(dtype=float), observed.to_numpy(dtype=float),
                              rtol=1e-12, atol=1e-12, equal_nan=True)
        else:
            same = (expected.eq(observed) | (expected.isna() & observed.isna())).fillna(False).to_numpy()
        for key in left.index[~same]:
            before, after = expected.loc[key], observed.loc[key]
            identity = key if isinstance(key, tuple) else (key,)
            records.append({**dict(zip(keys, identity)), "metric": column,
                            "reference": before, "candidate": after})
    return pd.DataFrame(records)


def main():
    """Export available backend and feature comparisons without rerunning training."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/diagnose_results.py --outputs outputs",
    )
    parser.add_argument("--outputs", type=Path, default=Path("outputs"), help="Root containing benchmark and experiment outputs.")
    args = parser.parse_args()
    root = args.outputs
    benchmark = root / "benchmarks"
    destination = root / "diagnostics"
    destination.mkdir(parents=True, exist_ok=True)
    comparisons = [("structural_metrics", ["method", "frame"]),
                   ("paired_method_analysis", ["method"])]
    for name, keys in comparisons:
        paths = [benchmark / backend / "tables" / f"{name}.csv" for backend in ("reference", "opencv")]
        if not all(path.is_file() for path in paths):
            print(f"Missing benchmark table: {name}")
            continue
        differences = compare_tables(*paths, keys)
        differences.to_csv(destination / f"{name}_differences.csv", index=False)
        print(f"\n{name}: {len(differences)} differing cells")
        if not differences.empty:
            render_table(differences, f"{name} — differing cells", precision=8)
    main_metrics = root / "frame_metrics.csv"
    ablation_metrics = root / "experiments/features/feature_frame_metrics.csv"
    if main_metrics.is_file() and ablation_metrics.is_file():
        baseline = pd.read_csv(main_metrics)
        complete = pd.read_csv(ablation_metrics).query("family == 'all_44'").drop(columns="family")
        comparison = baseline.merge(complete, on="frame", suffixes=("_pipeline", "_ablation"),
                                    validate="one_to_one", how="outer", indicator=True)
        if not comparison["_merge"].eq("both").all():
            raise ValueError("The complete-feature experiment and pipeline use different frames.")
        comparison = comparison[["frame", "Dice_pipeline", "Dice_ablation", "SAD_pipeline", "SAD_ablation"]].copy()
        comparison["dice_delta"] = comparison.Dice_ablation - comparison.Dice_pipeline
        comparison["sad_delta"] = comparison.SAD_ablation - comparison.SAD_pipeline
        comparison.to_csv(destination / "all_44_comparison.csv", index=False)
        print("\nComplete-feature experiment versus pipeline:")
        render_table(comparison, "Complete-feature comparison", precision=8)
    else:
        print("Missing pipeline or ablation frame metrics.")
    print(f"\nDiagnostic tables: {destination}")


if __name__ == "__main__":
    main()
