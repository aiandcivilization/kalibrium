"""Root ``kalibrium plot`` dispatcher command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from kalibrium.commands.plot_renderers import (
    _plot_checkpoint_benchmark,
    _plot_confusion,
    _plot_coverage,
    _plot_leaderboard,
    _plot_learning_curve,
    _plot_reliability,
)
from kalibrium.commands.shared import (
    _fail,
    _plots,
    _read_csv,
    _require_columns,
    _save_figure,
)


def register_plot_command(app: typer.Typer) -> None:
    """Register the ``plot`` command on ``app``."""

    @app.command()
    def plot(
        kind: str = typer.Argument(
            ...,
            help="confusion | by-period | reliability | coverage | learning-curve | leaderboard | checkpoint-benchmark",
        ),
        csv: Annotated[
            Path | None,
            typer.Option("--csv", help="Input CSV/parquet (CSV-driven kinds)"),
        ] = None,
        true_col: str = typer.Option(None, "--true-col", help="Ground-truth column"),
        pred_col: str = typer.Option(None, "--pred-col", help="Predicted label column"),
        labels: str = typer.Option(
            None, "--labels", help="Label order, comma separated"
        ),
        period_col: str = typer.Option(
            None, "--period-col", help="Period column (by-period)"
        ),
        value_col: str = typer.Option(
            None, "--value-col", help="Value column (by-period)"
        ),
        lo_col: str = typer.Option(None, "--lo-col", help="Lower CI column"),
        hi_col: str = typer.Option(None, "--hi-col", help="Upper CI column"),
        n_col: str = typer.Option(None, "--n-col", help="Sample-size column"),
        series_col: str = typer.Option(None, "--series-col", help="Series column"),
        ylabel: str = typer.Option(None, "--ylabel", help="Y-axis label (by-period)"),
        reference: float = typer.Option(
            None, "--reference", help="Reference line (by-period)"
        ),
        proba_cols: str = typer.Option(
            None, "--proba-cols", help="Probability columns"
        ),
        classes: str = typer.Option(None, "--classes", help="Class order"),
        bins: int = typer.Option(15, "--bins", help="Reliability bins"),
        levels: str = typer.Option("0.8,0.9,0.95", "--levels", help="Coverage levels"),
        score: str = typer.Option("lac", "--score", help="lac | aps | raps"),
        calib_frac: float = typer.Option(
            0.5, "--calib-frac", help="Calibration fraction"
        ),
        randomized: bool | None = typer.Option(
            None,
            "--randomized/--no-randomized",
            help=(
                "APS/RAPS randomised score (default: on; --no-randomized is the "
                "deterministic, over-covering variant). LAC ignores it."
            ),
        ),
        run: str = typer.Option(None, "--run", help="Run ref (learning-curve)"),
        metric: str = typer.Option(
            None, "--metric", help="Metric key (learning-curve, leaderboard)"
        ),
        metrics_cols: str = typer.Option(
            None, "--metrics", help="Metric keys (checkpoint-benchmark)"
        ),
        split: str = typer.Option(None, "--split", help="Split filter"),
        experiment: str = typer.Option(None, "--experiment", help="Experiment filter"),
        highlight: str = typer.Option(
            None, "--highlight", help="Run or checkpoint to emphasise"
        ),
        lower_is_better: bool | None = typer.Option(
            None,
            "--lower-is-better/--higher-is-better",
            help="Metric direction (default: inferred per metric)",
        ),
        triple: bool = typer.Option(
            False,
            "--triple",
            help="Legacy confusion panel (counts + recall + precision)",
        ),
        counts: bool = typer.Option(
            False, "--counts", help="Raw count matrix instead of recall + precision"
        ),
        title: str = typer.Option(None, "--title", help="Figure title"),
        out: Annotated[
            Path | None, typer.Option("--out", help="Output PNG path")
        ] = None,
    ) -> None:
        """Render one chart to a PNG and print its path.

        Outputs: status,kind,path,bytes
        """
        plots = _plots()
        if kind == "confusion":
            _plot_confusion(
                plots,
                frame=_read_csv(csv) if csv else None,
                true_col=true_col,
                pred_col=pred_col,
                labels=labels,
                title=title,
                triple=triple,
                counts=counts,
                out=out,
                experiment=experiment,
            )
        elif kind == "by-period":
            if csv is None:
                _fail(
                    "--csv is required for by-period", next_command="kalibrium plot --help"
                )
            frame = _read_csv(csv)
            _require_columns(
                frame,
                [period_col, value_col, lo_col, hi_col, n_col, series_col],
                "kalibrium plot by-period",
            )
            if not period_col or not value_col:
                _fail(
                    "--period-col and --value-col are required for by-period",
                    next_command="kalibrium plot --help",
                )
            fig = plots.plot_metric_by_period(
                frame,
                period_col,
                value_col,
                lo_col=lo_col,
                hi_col=hi_col,
                n_col=n_col,
                series_col=series_col,
                title=title,
                ylabel=ylabel,
                reference=reference,
            )
            _save_figure(fig, kind, out, experiment)
        elif kind == "reliability":
            if csv is None:
                _fail(
                    "--csv is required for reliability",
                    next_command="kalibrium plot --help",
                )
            _plot_reliability(
                plots,
                _read_csv(csv),
                true_col,
                proba_cols,
                classes,
                bins,
                title,
                out,
                experiment,
            )
        elif kind == "coverage":
            if csv is None:
                _fail(
                    "--csv is required for coverage", next_command="kalibrium plot --help"
                )
            _plot_coverage(
                plots,
                _read_csv(csv),
                true_col,
                proba_cols,
                classes,
                levels,
                score,
                calib_frac,
                randomized,
                title,
                out,
                experiment,
            )
        elif kind == "learning-curve":
            _plot_learning_curve(plots, run, metric, split, title, out, experiment)
        elif kind == "leaderboard":
            _plot_leaderboard(
                plots, metric, split, experiment, highlight, lower_is_better, title, out
            )
        elif kind == "checkpoint-benchmark":
            _plot_checkpoint_benchmark(
                plots,
                experiment,
                metrics_cols,
                split,
                highlight,
                lower_is_better,
                title,
                out,
            )
        else:
            _fail(
                f"unknown plot kind {kind!r}; expected confusion, by-period, reliability, coverage, learning-curve, leaderboard or checkpoint-benchmark",
                next_command="kalibrium plot --help",
            )
