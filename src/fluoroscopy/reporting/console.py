"""Readable terminal reporting for a scientific acquisition.

Problem
-------
Distinguish execution stages from measurements and decisions.

Approach
--------
Render Pandas tables with Rich, preserving full-precision values in CSV files.
The console is a presentation layer and never changes a metric.

Workflow
--------
Announce a stage, display its evidence, record elapsed time and finish with
the location of the persisted results.
"""
from time import perf_counter
from pathlib import Path
import logging
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


class RunReporter:
    """Present progress independently of the numerical transcript."""

    def __init__(self, console: Console, logger: logging.Logger):
        """Use the supplied console for live progress and logger for the saved transcript."""
        self.console = console
        self.logger = logger
        self.started = perf_counter()
        self.stage_started = self.started
        self.stage_name = None

    def stage(self, title: str) -> None:
        """Close the preceding stage before opening a new one.

        Parameters
        ----------
        title : str
            Heading shown in the run transcript or console.
        """
        if self.stage_name is not None:
            elapsed = perf_counter() - self.stage_started
            self.logger.info("Completed %s in %.2f s", self.stage_name, elapsed)
        self.stage_name = title
        self.stage_started = perf_counter()
        self.logger.info("Started %s", title)
        self.console.print()
        self.console.rule(title, style="cyan")

    def table(self, data: pd.DataFrame, title: str, precision: int = 4) -> None:
        """Round display only; CSV files retain the computed precision.

        Parameters
        ----------
        data : DataFrame
            Measurements to display without modifying the source table.
        title : str
            Heading shown in the run transcript or console.
        precision : int, optional
            Decimal places for displayed floating-point values.
        """
        render_table(data, title, console=self.console, precision=precision)

    def finish(self, output_directory: Path) -> None:
        """Report successful completion only after every artifact is written.

        Parameters
        ----------
        output_directory : Path
            Run location to report at completion.
        """
        self.stage("06 / DELIVERY")
        elapsed = perf_counter() - self.started
        self.console.print(Panel(f"Results: {output_directory.resolve()}\nTotal elapsed time: {elapsed:.2f} s",
                                 title="Pipeline completed", border_style="green"))
        self.logger.info("Pipeline completed in %.2f s", elapsed)


def render_table(data: pd.DataFrame, title: str, *, console: Console | None = None,
                 precision: int = 4) -> None:
    """Display a rectangular DataFrame with alignment appropriate to each type.

    Parameters
    ----------
    data : DataFrame
        Measurements to display without modifying the source table.
    title : str
        Heading shown in the run transcript or console.
    console : Console, optional
        Rich output destination for the rendered table.
    precision : int, optional
        Decimal places for displayed floating-point values.
    """
    console = console or Console()
    table = Table(title=title, header_style="bold cyan", show_lines=False,
                  row_styles=["", "dim"], expand=False)
    for column in data.columns:
        numeric = pd.api.types.is_numeric_dtype(data[column])
        table.add_column(str(column).replace("_", " "), justify="right" if numeric else "left")
    for row in data.itertuples(index=False, name=None):
        # NaN denotes an undefined/missing statistic, not zero performance.
        values = ["N/A" if pd.isna(value) else f"{value:.{precision}f}" if isinstance(value, float)
                  else str(value) for value in row]
        table.add_row(*values)
    console.print(table)
