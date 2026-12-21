"""Reproduce segmentation from one acquisition ZIP.

Usage
-----
    python scripts/run_pipeline.py --backend opencv

Inputs
------
Use --data for the ZIP, --data-root for prepared data and --output for run
artifacts. The default backend comes from pipeline.yaml. Add --show for
interactive figures.

Workflow
--------
Choose the reference or OpenCV operators, process the paired images and
annotations, then save the predictions and scores. The detailed transcript
stays separate from the timestamped progress log so timings cannot affect
numerical regression.

Outputs
-------
Review outputs/logs/run_log.txt and the arrays, tables and figures under the
selected output root. A missing archive stops the run before processing.
"""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys

from rich.console import Console
from rich.panel import Panel

from fluoroscopy.config import DEFAULT_ARCHIVE, PIPELINE_SETTINGS, PROJECT_ROOT
from fluoroscopy.reporting.console import RunReporter


def main() -> None:
    """Run the acquisition with the parsed paths and close the log handler on exit.

    Notes
    -----
    Choose the reference or OpenCV operators, process the paired images and
    annotations, then save the predictions and scores. The detailed transcript
    stays separate from the timestamped progress log so timings cannot affect
    numerical regression.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/run_pipeline.py --backend opencv",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_ARCHIVE, help="Acquisition ZIP containing images and annotations.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs", help="Destination for run artifacts.")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data", help="Directory for decoded and normalized acquisition data.")
    parser.add_argument("--backend", choices=["reference", "opencv"], default=PIPELINE_SETTINGS["backend"], help="Image processing implementation.")
    parser.add_argument("--show", action="store_true", help="Also display plots interactively.")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Missing source archive: {args.data}. Supply an acquisition ZIP with --data.")
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    from fluoroscopy.pipeline import run_pipeline

    log_directory = args.output / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    logger = logging.getLogger("fluoroscopy.run")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_directory / f"pipeline_{run_id}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    # Bind the terminal before redirecting the detailed scientific transcript.
    console = Console(file=sys.stdout)
    reporter = RunReporter(console, logger)
    console.print(Panel("Fluoroscopy Instrument Segmentation\nOpenCV · NumPy · SciPy · Pandas · Extra Trees",
                        border_style="cyan", title="Acquisition analysis"))
    try:
        with (log_directory / "run_log.txt").open("w", encoding="utf-8") as transcript:
            with redirect_stdout(transcript):
                run_pipeline(args.data, args.output, args.show, args.backend,
                             reporter=reporter, data_root=args.data_root)
        reporter.finish(args.output)
    except Exception:
        logger.exception("Pipeline failed")
        console.print(f"[red]Pipeline failed. See {handler.baseFilename}[/red]")
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    main()
