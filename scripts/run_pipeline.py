"""Execute the acquisition workflow and preserve an auditable run transcript.

The console provides a stage-by-stage summary; the full numerical transcript
is written separately so presentation changes cannot affect regression checks.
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
    """Resolve acquisition and output paths, then run segmentation with a saved log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--backend", choices=["reference", "opencv"], default=PIPELINE_SETTINGS["backend"])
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
