"""Typer CLI entry point for ``kalibrium``."""

from __future__ import annotations

import os

os.environ.setdefault("TYPER_USE_RICH", "0")

import sys

try:
    import typer
except ImportError as exc:  # pragma: no cover - optional [cli] extra
    raise ImportError(
        "kalibrium requires the [cli] extra: install with `pip install 'kalibrium[cli]'`"
    ) from exc

from kalibrium._toon import install_toon_help_patch
from kalibrium.commands.data_config import config_app, data_app
from kalibrium.commands.eval_metrics import calibrate_app, conformal_app, metrics_app
from kalibrium.commands.hub_cmd import hub_app
from kalibrium.commands.plots import register_plot_command
from kalibrium.commands.reports import (
    imbalance_app,
    proba_app,
    register_report_root,
    technique_app,
)
from kalibrium.commands.runs import ckpt_app, run_app
from kalibrium.commands.shared import CliError, _next_for, _one_line, _origin_of
from kalibrium.commands.study import (
    experiment_app,
    migrate_app,
    register_study_root,
    split_app,
)

install_toon_help_patch(
    "kalibrium",
    "Manage one ML study end to end: scaffold the project with one folder per experiment (config, results, checkpoints, graphs), split a dataset into leak-free train/calib/valid/test roles or walk-forward folds (explicit sources, random or temporal holdout by percentage, purge gaps, embargo, label-end purging), commit and diff immutable dataset and config versions, track runs and checkpoints inside the experiment, compute classification, calibration, conformal and quantile metrics from a CSV on the test split, inspect GPU kernels/backends/class parameters, run accelerated encoder inference (LoRA merge_and_unload, torchao, torch.compile, FlashAttention), read numeric results as TOON reports, render charts, and publish dataset versions and checkpoints to Hugging Face Hub. Not for training a model: that stays in the project's src/train.py or experiments/NN_*; not for generic dataframe SQL: that is excel-cli",
)

app = typer.Typer(
    name="kalibrium",
    help="ML project manager: datasets, configs, runs, checkpoints, metrics, charts.",
    no_args_is_help=True,
    add_completion=False,
)

app.add_typer(data_app, name="data")
app.add_typer(config_app, name="config")
app.add_typer(run_app, name="run")
app.add_typer(ckpt_app, name="ckpt")
app.add_typer(metrics_app, name="metrics")
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(conformal_app, name="conformal")
app.add_typer(proba_app, name="proba")
app.add_typer(imbalance_app, name="imbalance")
app.add_typer(experiment_app, name="experiment")
app.add_typer(split_app, name="split")
app.add_typer(migrate_app, name="migrate")
app.add_typer(hub_app, name="hub")
app.add_typer(technique_app, name="technique")

# Command groups drive ``suggest`` so the agent sees the intent, not a flat list.
COMMAND_GROUPS: dict[str, tuple[str, list[str]]] = {
    "project": ("Project lifecycle", ["init", "status"]),
    "experiment": (
        "Experiments",
        ["experiment new", "experiment list", "experiment show"],
    ),
    "split": (
        "Dataset splits",
        [
            "split show",
            "split make",
            "split folds",
            "split walk-forward",
            "split audit",
        ],
    ),
    "migrate": ("Layout migration", ["migrate layout"]),
    "data": (
        "Dataset versions",
        [
            "data add",
            "data list",
            "data log",
            "data show",
            "data diff",
            "data checkout",
        ],
    ),
    "config": (
        "Config versions",
        ["config add", "config list", "config show", "config diff", "config restore"],
    ),
    "run": (
        "Runs",
        [
            "run log",
            "run list",
            "run show",
            "run compare",
            "run report",
            "run export",
            "run import",
        ],
    ),
    "ckpt": ("Checkpoints", ["ckpt list", "ckpt show", "ckpt alias", "ckpt import"]),
    "hub": (
        "Hugging Face Hub",
        [
            "hub whoami",
            "hub probe",
            "hub push-dataset",
            "hub push-ckpt",
            "hub pull-dataset",
            "hub pull-ckpt",
            "hub list",
            "hub tags",
        ],
    ),
    "technique": (
        "Interchangeable techniques & inference",
        [
            "technique list",
            "technique show",
            "technique probe",
            "technique params",
            "technique batch-size",
            "predict",
        ],
    ),
    "metrics": ("Metrics", ["metrics compute", "metrics compare"]),
    "calibration": ("Calibration", ["calibrate report", "calibrate quantile"]),
    "conformal": ("Conformal prediction", ["conformal report"]),
    "plot": (
        "Charts",
        [
            "plot confusion",
            "plot by-period",
            "plot reliability",
            "plot coverage",
            "plot learning-curve",
            "plot leaderboard",
            "plot checkpoint-benchmark",
        ],
    ),
    "forecast": (
        "Quantile and probability forecasts",
        ["proba report", "imbalance report", "overfit"],
    ),
    "help": ("Discovery", ["suggest"]),
}

INTENT_HINTS: dict[str, str] = {
    "experiment": "experiment folder hypothesis method results checkpoints graphs",
    "split": "split train test holdout percentage random temporal distinct files dataset",
    "migrate": "migrate legacy layout move runs checkpoints reports figures into experiments",
    "init": "create scaffold new project folder layout starter templates",
    "status": "current project root counts datasets versions configs runs checkpoints aliases overview",
    "data add": "commit snapshot csv parquet new dataset version immutable digest key target date",
    "data list": "list datasets names versions counts target columns",
    "data log": "history versions of one dataset digest rows created message",
    "data show": "schema profile columns null cardinality distribution target date",
    "data diff": "compare two versions added removed changed rows git like sample",
    "data checkout": "export version to csv parquet file",
    "config add": "snapshot yaml config version sha message inheritance extends",
    "config list": "list config names versions sha runs",
    "config show": "print resolved yaml config version",
    "config diff": "compare two configs flattened keys old new",
    "config restore": "recover config that produced a checkpoint write yaml",
    "run log": "log create training evaluate run params metrics datasets tags cli",
    "run list": "list training runs experiment kind status metrics",
    "run report": "toon numeric report metrics confusion calibration per-class agent",
    "run show": "detail run params datasets config metrics checkpoints tags git",
    "run compare": "compare several runs on chosen metrics split",
    "run export": "export one run as a portable bundle tarball params metrics digests checkpoints",
    "run import": "merge a run bundle into this project store verify dataset digests remap paths",
    "ckpt list": "list checkpoints experiment step score aliases",
    "ckpt show": "detail checkpoint folder files metrics aliases run",
    "ckpt alias": "name a checkpoint best prod last alias",
    "ckpt import": "register legacy checkpoint folder existing model",
    "hub whoami": "hugging face account identity username token",
    "hub probe": "hugging face api reachability token status connectivity",
    "hub push-dataset": "upload dataset version parquet to huggingface hub private repo card tag",
    "hub push-ckpt": "upload checkpoint model folder huggingface hub private repo card tag alias branch",
    "hub pull-dataset": "download dataset version from huggingface hub verify digest register",
    "hub pull-ckpt": "download checkpoint folder from huggingface hub verify manifest import",
    "hub list": "list huggingface hub repo files datasets checkpoints versions dates",
    "hub tags": "list huggingface hub repo tags branches git refs",
    "technique list": "list interchangeable losses heads optimizers fine-tuning regularization thresholds attention acceleration techniques",
    "technique show": "describe technique arxiv paper github graph defaults",
    "technique probe": "inspect cuda compute capability vram bf16 fp8 installed kernels flash_attn torchao liger quack",
    "technique params": "inspect python class constructor parameters types defaults docstrings",
    "technique batch-size": "estimate optimal train valid eval batch size gradient accumulation vram quantization gpu speed",
    "predict": "score csv texts trained encoder checkpoint lora merge torchao quantize compile flash attention",
    "metrics compute": "classification metrics accuracy f1 qwk confusion proba group csv",
    "metrics compare": "paired bootstrap compare two prediction columns delta ci p-value",
    "calibrate report": "calibration ece mce brier reliability diagram overconfidence",
    "calibrate quantile": "quantile isotonic recalibration pinball coverage temporal split",
    "conformal report": "prediction sets coverage interval lac aps raps quantile cqr regression",
    "plot confusion": "confusion matrix counts recall precision normalised chart",
    "plot by-period": "metric over time month period trend confidence band chart",
    "plot reliability": "reliability diagram calibration curve confidence accuracy",
    "plot coverage": "conformal coverage versus level set size chart",
    "plot learning-curve": "training validation curves over steps from a run history",
    "plot leaderboard": "rank runs checkpoints by one metric bar chart",
    "plot checkpoint-benchmark": "compare checkpoints on several metrics panels winkler rmse",
    "proba report": "quantile pinball winkler crps pit coverage probabilistic forecast",
    "imbalance report": "class imbalance ratio minority recommendations weights resampling",
    "overfit report": "train validation gap overfitting early stopping curves",
    "suggest": "find the command for a goal natural language",
}


def _catalog() -> list[dict[str, str]]:
    """Build the curated command catalog that ``kalibrium suggest`` scores."""
    entries: list[dict[str, str]] = []
    for _key, (group, commands) in COMMAND_GROUPS.items():
        for command in commands:
            entries.append(
                {
                    "command": command,
                    "group": group,
                    "description": INTENT_HINTS.get(command, ""),
                }
            )
    return entries


register_study_root(app, _catalog)
register_plot_command(app)
register_report_root(app)


def _click_exceptions() -> tuple[type[BaseException], ...]:
    try:
        from typer._click.exceptions import ClickException
        from typer.exceptions import Abort, Exit

        return (Exit, ClickException, Abort)
    except ImportError:  # pragma: no cover - typer always ships these
        return ()


def _render_click_error(exc: BaseException) -> int:
    from typer._click.exceptions import ClickException
    from typer.exceptions import Abort, Exit

    if isinstance(exc, Exit):
        return int(exc.exit_code or 0)
    if isinstance(exc, Abort):
        print("error: [tool] aborted | next: kalibrium --help", file=sys.stderr)
        return 1
    message = exc.format_message() if isinstance(exc, ClickException) else str(exc)
    context = getattr(exc, "ctx", None)
    path = " ".join(
        str(part) for part in (getattr(context, "command_path", "") or "").split()
    )
    next_command = f"{path} --help" if path else "kalibrium --help"
    if path == "kalibrium hub" and "No such command 'push'" in message:
        message = f"{message} Use `push-dataset` or `push-ckpt`."
        next_command = (
            "kalibrium hub push-dataset --help  # or: kalibrium hub push-ckpt --help"
        )
    print(f"error: [tool] {_one_line(message)} | next: {next_command}", file=sys.stderr)
    return 1


def main() -> int:
    """Run the CLI and return the process exit code."""
    try:
        app(standalone_mode=False)
        return 0
    except _click_exceptions() as exc:  # type: ignore[misc]
        return _render_click_error(exc)
    except CliError as exc:
        print(
            f"error: [{exc.origin}] {_one_line(exc.message)} | next: {exc.next_command}",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print("error: [tool] interrupted | next: rerun the command", file=sys.stderr)
        return 130
    except Exception as exc:
        print(
            f"error: [{_origin_of(exc)}] {_one_line(str(exc))} | next: {_next_for(exc)}",
            file=sys.stderr,
        )
        return 1


__all__ = ["CliError", "app", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
