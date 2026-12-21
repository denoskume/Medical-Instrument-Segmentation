"""Compare SciPy and OpenCV on identical acquisition frames.

Usage
-----
    python scripts/run_benchmark.py --full

Inputs
------
Supply an acquisition ZIP with --data. Set --repeats to a positive integer
and --output to change the benchmark directory.

Workflow
--------
Warm up and time each operator on matching images and annotations. Compare
outputs for equality before interpreting median runtimes. With --full, run
both pipelines and compare arrays and metric tables.

Outputs
-------
operator_benchmark.csv contains individual timings and operator_summary.csv
the medians. A full run also writes full_regression.json. Timings depend on
the machine.
"""

import argparse
from fluoroscopy.reporting.console import render_table
from fluoroscopy.config import DEFAULT_ARCHIVE, EXPERIMENT_SETTINGS
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from fluoroscopy.evaluation.benchmark import operator_benchmark, compare_runs


def main():
    """Record paired timings and report whether every requested comparison passed.

    Returns
    -------
    int
        Zero on agreement, one if an operator or requested full-run comparison
        differs.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/run_benchmark.py --full",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_ARCHIVE, help="Acquisition ZIP containing images and annotations.")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks"), help="Destination for run artifacts.")
    parser.add_argument("--full", action="store_true", help="Compare complete acquisition runs.")
    parser.add_argument("--repeats", type=int, default=EXPERIMENT_SETTINGS["benchmark_repeats"], help="Positive number of timed calls per operator.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.data.is_file():
        parser.error(f"Missing acquisition archive: {args.data}")
    from fluoroscopy.data.loader import discover_frame_numbers, load_fluoroscopy_sequence
    numbers = discover_frame_numbers(args.data)
    frames, targets = load_fluoroscopy_sequence(args.data, numbers)
    # Use the same acquisition inputs for both operators, including real annotation geometry.
    results = pd.concat([operator_benchmark(args.repeats, image=image, mask=target).assign(frame=number)
                         for number, image, target in zip(numbers, frames, targets, strict=True)],
                        ignore_index=True)
    results.to_csv(args.output / "operator_benchmark.csv", index=False)
    summary = results.groupby("operation", sort=False).agg(
        reference_ms=("reference_ms", "median"), opencv_ms=("opencv_ms", "median"),
        median_speedup=("speedup", "median"), exact_matches=("exact_match", "sum"), frames=("frame", "size")
    ).reset_index()
    render_table(summary, "Operator benchmark — medians across acquisition frames")
    summary.to_csv(args.output / "operator_summary.csv", index=False)
    passed = bool(results.exact_match.all())
    if args.full:
        if not args.data.is_file():
            parser.error(f"Missing acquisition archive: {args.data}")
        import matplotlib
        matplotlib.use("Agg")
        from contextlib import redirect_stdout
        from fluoroscopy.pipeline import run_pipeline

        elapsed_seconds = {}
        for backend_name in ("reference", "opencv"):
            run_directory = args.output / backend_name
            (run_directory / "logs").mkdir(parents=True, exist_ok=True)
            start = perf_counter()
            with (run_directory / "logs" / "run_log.txt").open("w", encoding="utf-8") as log, redirect_stdout(log):
                run_pipeline(args.data, run_directory, backend_name=backend_name)
            elapsed_seconds[backend_name] = perf_counter() - start
        matches = compare_runs(args.output / "reference", args.output / "opencv")
        report = {"matches": matches, "elapsed_seconds": elapsed_seconds, "all_match": all(matches.values())}
        (args.output / "full_regression.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        render_table(pd.DataFrame({"control": list(matches), "status": ["PASS" if value else "FAIL" for value in matches.values()]}), "Full-pipeline equivalence")
        render_table(pd.DataFrame({"backend": list(elapsed_seconds), "seconds": list(elapsed_seconds.values())}), "Total runtime")
        passed = passed and report["all_match"]
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
