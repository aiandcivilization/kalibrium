"""Unit tests verifying `remote_colab.py` uses `gpu-cli --provider colab`."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from kalibrium import remote_colab


def test_colab_binary_resolves_gpu_cli_not_deprecated_alias() -> None:
    """`colab_binary()` must look up `gpu-cli`, never `colab-cli`."""
    assert remote_colab.GPU_CLI == "gpu-cli"
    with patch(
        "shutil.which", return_value="/home/ubuntu/.local/bin/gpu-cli"
    ) as which_mock:
        found = remote_colab.colab_binary()
    assert found == "/home/ubuntu/.local/bin/gpu-cli"
    which_mock.assert_called_once_with("gpu-cli")


def test_remote_colab_commands_prepend_provider_colab(tmp_path: Path) -> None:
    """Every subprocess invocation uses `gpu-cli --provider colab <subcommand>`."""
    seen: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        sub = cmd[3]
        if sub == "usage":
            out = "balance_units: 199.85\nrate_units_per_hour: 1.94\n"
        elif sub == "sessions":
            out = "no session tracked\n"
        elif sub == "job" and cmd[4] == "logs":
            out = "epoch 1 loss 0.2\n"
        else:
            out = "session: s1\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    with (
        patch("shutil.which", return_value="/usr/local/bin/gpu-cli"),
        patch("subprocess.run", side_effect=fake_run),
        patch("subprocess.call", return_value=0) as call_mock,
    ):
        u = remote_colab.usage()
        assert u["balance_units"] == 199.85
        assert remote_colab.sessions() == []
        remote_colab.session_status("s1", live=True)
        remote_colab.new_session("s1", gpu="L4")
        remote_colab.push_file(tmp_path / "a.txt", "/content/a.txt", "s1")
        remote_colab.pull_file("/content/b.txt", tmp_path / "b.txt", "s1")
        remote_colab.exec_shell("s1", "echo ok")
        remote_colab.job_start("s1", "train", "python train.py", "/content/proj")
        remote_colab.job_status("s1", "train")
        assert remote_colab.job_logs("s1", "train", lines=20) == "epoch 1 loss 0.2"
        remote_colab.job_stop("s1", "train")
        remote_colab.stop_session("s1")
        remote_colab._stream(
            ["job", "logs", "--session", "s1", "--name", "train", "--follow"]
        )

    assert len(seen) == 12
    for cmd in seen:
        assert cmd[:3] == ["/usr/local/bin/gpu-cli", "--provider", "colab"]
    call_mock.assert_called_once_with(
        [
            "/usr/local/bin/gpu-cli",
            "--provider",
            "colab",
            "job",
            "logs",
            "--session",
            "s1",
            "--name",
            "train",
            "--follow",
        ]
    )


def test_remote_colab_error_hints_reference_gpu_cli() -> None:
    """Error `next_command` guidance must point to `gpu-cli --provider colab`."""
    failed = subprocess.CompletedProcess(
        ["/usr/local/bin/gpu-cli", "--provider", "colab", "new"],
        1,
        stdout="",
        stderr="error: boom",
    )
    with (
        patch("shutil.which", return_value="/usr/local/bin/gpu-cli"),
        patch("subprocess.run", return_value=failed),
    ):
        with pytest.raises(remote_colab.RemoteError) as excinfo:
            remote_colab.new_session("s1", gpu="L4")
    assert excinfo.value.next_command == "gpu-cli --provider colab gpus"
    assert "colab-cli" not in excinfo.value.message
