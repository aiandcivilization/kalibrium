"""Regression tests for the kalibrium self-improvement pass.

These cover the two deterministic defects found by the audit (a misleading
missing-Hub-token error, and phantom commands in ``suggest``) and the additive
bootstrap-confidence-interval feature. No network call and no test fixture is
downloaded: every input is built in memory or under tmp_path.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from kalibrium import hub as hub_ops
from kalibrium.bootstrap_stats import (
    bootstrap_ci,
    confusion_from_split,
    metrics_from_confusion,
)
from kalibrium.cli import COMMAND_GROUPS, app
from kalibrium.commands.shared import CliError, _hub_call
from kalibrium.hub import (
    TOKEN_BIND_COMMAND,
    TOKEN_EXPORT_COMMAND,
    TOKEN_LOGIN_COMMAND,
    TOKEN_RUN_COMMAND,
    has_hf_token_binding,
)
from kalibrium.metrics import classification_metrics


class LocalTokenNotFoundError(RuntimeError):
    """Stand-in for huggingface_hub's missing-token exception class name."""


@pytest.mark.parametrize(
    ("bound", "expected_next"),
    [(False, TOKEN_BIND_COMMAND), (True, TOKEN_RUN_COMMAND)],
)
def test_missing_hub_token_hint_is_binding_aware(
    monkeypatch: pytest.MonkeyPatch, bound: bool, expected_next: str
) -> None:
    """`run` injects a binding, so it is the next step only when one exists."""
    monkeypatch.setattr(hub_ops, "has_hf_token_binding", lambda: bound)

    def raises() -> None:
        raise LocalTokenNotFoundError("no token found")

    with pytest.raises(CliError) as caught:
        _hub_call(raises)
    error = caught.value
    assert error.origin == "tool"
    assert error.next_command == expected_next
    assert "no Hugging Face token found" in error.message
    for step in (
        TOKEN_BIND_COMMAND,
        TOKEN_RUN_COMMAND,
        TOKEN_LOGIN_COMMAND,
        TOKEN_EXPORT_COMMAND,
    ):
        assert step in error.message
    assert "hub probe" not in error.message


def test_has_hf_token_binding_parses_names_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The binding check reads only names and fails closed on any error."""

    class Result:
        def __init__(self, stdout: str, returncode: int = 0) -> None:
            self.stdout = stdout
            self.returncode = returncode

    header = "columns[4]: tool,variable,item,field\n"
    with_binding = (
        header
        + "rows[2]{tool,variable,item,field}:\n"
        + "  other-cli,API_KEY,other/key,API_KEY\n"
        + "  kalibrium,HF_TOKEN,services/huggingface/token,HF_TOKEN\n"
    )
    without_binding = (
        header
        + "rows[1]{tool,variable,item,field}:\n"
        + "  other-cli,API_KEY,other/key,API_KEY\n"
    )
    monkeypatch.setattr("subprocess.run", lambda *a, **k: Result(with_binding))
    assert has_hf_token_binding() is True
    monkeypatch.setattr("subprocess.run", lambda *a, **k: Result(without_binding))
    assert has_hf_token_binding() is False
    monkeypatch.setattr("subprocess.run", lambda *a, **k: Result("garbage"))
    assert has_hf_token_binding() is False
    monkeypatch.setattr("subprocess.run", lambda *a, **k: Result("", returncode=1))
    assert has_hf_token_binding() is False


def test_suggest_registry_has_no_phantom_commands() -> None:
    """Every command advertised by suggest must exist in the Typer command tree."""
    for _label, commands in COMMAND_GROUPS.values():
        for command in commands:
            parts = command.split()
            # `plot` is one command whose first positional selects the chart,
            # not a Typer sub-app: the kinds are advertised in its help line.
            if parts[0] == "plot":
                assert parts[1] in {
                    "confusion",
                    "by-period",
                    "reliability",
                    "coverage",
                    "learning-curve",
                    "leaderboard",
                    "checkpoint-benchmark",
                }
                continue
            node = app
            resolved = False
            for index, part in enumerate(parts):
                groups = [
                    group for group in node.registered_groups if group.name == part
                ]
                if groups:
                    node = groups[0].typer_instance
                    continue
                leaves = [
                    cmd.name or getattr(cmd.callback, "__name__", "")
                    for cmd in node.registered_commands
                ]
                resolved = part in leaves and index == len(parts) - 1
                break
            assert resolved, f"phantom command in suggest registry: {command!r}"


def test_metrics_from_confusion_matches_classification_metrics() -> None:
    """The matrix shortcut must agree with the row-based scorer exactly."""
    labels = ["a", "b", "c"]
    matrix = np.array([[5.0, 2.0, 1.0], [1.0, 6.0, 0.0], [2.0, 1.0, 4.0]])
    truth = np.repeat(np.arange(3), matrix.sum(axis=1).astype(int))
    pred = np.concatenate([np.repeat(np.arange(3), row.astype(int)) for row in matrix])
    reference = classification_metrics(truth, pred, labels=labels)
    computed = metrics_from_confusion(matrix, labels)
    for key in (
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "cohen_kappa",
    ):
        assert computed[key] == pytest.approx(reference[key], abs=1e-9), key


def test_bootstrap_ci_is_seed_stable_and_brackets_the_point() -> None:
    """Identical seeds reproduce the interval, which contains the point value."""
    matrix = np.array([[30.0, 5.0], [8.0, 27.0]])
    labels = ["pos", "neg"]
    first = bootstrap_ci(matrix, labels, "f1_macro", n_boot=300, level=0.95, seed=7)
    second = bootstrap_ci(matrix, labels, "f1_macro", n_boot=300, level=0.95, seed=7)
    assert first == second
    assert first is not None
    assert first["lo"] <= first["value"] <= first["hi"]
    assert first["n_rows"] == 70
    assert bootstrap_ci(matrix, labels, "log_loss", n_boot=10) is None


def test_confusion_from_split_reads_the_real_writer_format(tmp_path) -> None:
    """confusion.csv is written with the true label as the index column."""
    split_dir = tmp_path / "test"
    split_dir.mkdir()
    pl.DataFrame(
        {
            "": ["a", "b"],
            "a": [4, 2],
            "b": [1, 5],
        }
    ).write_csv(split_dir / "confusion.csv")
    loaded = confusion_from_split(tmp_path, "test")  # type: ignore[arg-type]
    assert loaded is not None
    matrix, labels = loaded
    assert labels == ["a", "b"]
    assert matrix.tolist() == [[4.0, 1.0], [2.0, 5.0]]
    assert confusion_from_split(tmp_path, "valid") is None  # type: ignore[arg-type]


def test_c_adamw_technique_is_registered_and_lazy() -> None:
    """``c-adamw`` appears in the registry and describes upstream C-Optim without torch."""
    from kalibrium import techniques

    slugs = [tech.slug for tech in techniques.list_techniques("optimizer")]
    assert "c-adamw" in slugs
    doc = techniques.describe("c-adamw")
    assert doc["kind"] == "optimizer"
    assert "kyleliang919/C-Optim" in doc["source"]
    assert doc["defaults"]["no_deprecation_warning"] is True
    assert doc["defaults"]["foreach"] is False


def test_build_c_adamw_delegates_to_vendored_c_optim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``build_optimizer('c-adamw', ...)`` splits weight decay and calls vendored AdamW."""
    import sys
    import types

    from kalibrium import technique_optimizers, techniques

    class FakeParam:
        def __init__(self, ndim: int) -> None:
            self.ndim = ndim
            self.requires_grad = True

    class FakeModel:
        def named_parameters(self):
            return [
                ("encoder.weight", FakeParam(2)),
                ("encoder.bias", FakeParam(1)),
                ("classifier.weight", FakeParam(2)),
            ]

    captured: dict[str, object] = {}

    class StubCOptimAdamW:
        def __init__(self, groups, **kwargs) -> None:
            captured["groups"] = groups
            captured["kwargs"] = kwargs

    fake_torch = types.ModuleType("torch")
    fake_c_adamw_mod = types.ModuleType("kalibrium.vendor.c_optim.c_adamw")
    fake_c_adamw_mod.AdamW = StubCOptimAdamW  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "kalibrium.vendor.c_optim.c_adamw", fake_c_adamw_mod)

    opt = techniques.build_optimizer("c-adamw", FakeModel(), lr=3e-5)
    assert isinstance(opt, StubCOptimAdamW)
    groups = captured["groups"]
    assert isinstance(groups, list)
    assert len(groups) == 3
    assert sum(len(g["params"]) for g in groups) == 3
    assert {g["weight_decay"] for g in groups} == {0.0, 0.01}
    assert captured["kwargs"] == {
        "lr": 3e-5,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.01,
        "correct_bias": True,
        "no_deprecation_warning": True,
        "foreach": False,
        "fused": False,
    }
    assert callable(technique_optimizers.build_c_optim_adamw_optimizer)
