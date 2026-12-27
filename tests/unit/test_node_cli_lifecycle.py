"""Regression tests for node CLI state across lifecycle transitions."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path
from threading import Event

import pytest

from tensorpow.cli import node


def test_stop_accepts_equivalent_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "node data"
    assert node.main(["init", "--data-dir", data_dir.name]) == 0
    assert node.main(["start", "--data-dir", data_dir.name]) == 0
    pid = json.loads(capsys.readouterr().out.splitlines()[-1])["pid"]
    try:
        assert node.main(["stop", "--data-dir", str(data_dir)]) == 0
        assert json.loads(capsys.readouterr().out)["was_running"] is True
        assert not node._run_lock_held(data_dir)
        assert not (data_dir / node.PID_FILENAME).exists()
    finally:
        # Only signal the child we launched if it hasn't been reaped by stop.
        try:
            waited, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        else:
            if waited == 0:
                os.kill(pid, signal.SIGTERM)
                os.waitpid(pid, 0)


def test_init_refuses_to_overwrite_live_state(tmp_path: Path) -> None:
    args = ["init", "--data-dir", str(tmp_path)]
    assert node.main(args) == 0
    (tmp_path / node.PEERS_FILENAME).write_text('["peer"]', encoding="utf-8")
    with node._acquire_run_lock(tmp_path):
        before = {path: path.read_bytes() for path in tmp_path.iterdir()}
        assert node.main([*args, "--overwrite", "--network", "replacement"]) == 1
        assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_stop_preserves_state_when_process_cannot_be_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = ["--data-dir", str(tmp_path)]
    assert node.main(["init", *args]) == 0

    def check_liveness(pid: int, sig: int) -> None:
        assert pid == 123
        assert sig == 0

    monkeypatch.setattr(os, "kill", check_liveness)
    monkeypatch.setattr(node, "_process_command_line", lambda pid: None)
    with node._acquire_run_lock(tmp_path):
        node._write_pid(tmp_path, 123)
        node._write_status(tmp_path, {"running": True, "pid": 123})
        assert node.main(["stop", *args]) == 1
        assert node._read_pid(tmp_path) == 123
        assert node._read_status(tmp_path)["running"] is True


@pytest.mark.parametrize("failure", ["peers", "status"])
def test_startup_failure_does_not_publish_running_state(tmp_path: Path, failure: str) -> None:
    assert node.main(["init", "--data-dir", str(tmp_path)]) == 0
    if failure == "peers":
        (tmp_path / node.PEERS_FILENAME).write_text("[", encoding="utf-8")
        error = node.NodeCliError
    else:
        (tmp_path / node.STATUS_FILENAME).unlink()
        (tmp_path / node.STATUS_FILENAME).mkdir()
        error = IsADirectoryError

    stop = Event()
    stop.set()
    with node._acquire_run_lock(tmp_path), pytest.raises(error):
        node._serve_with_run_lock(tmp_path, node._load_config(tmp_path), os.getpid(), stop)
    assert not (tmp_path / node.PID_FILENAME).exists()
    if failure == "peers":
        assert node._read_status(tmp_path)["running"] is False


def test_linux_cmdline_preserves_data_dir_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cmdline = tmp_path / "cmdline"
    cmdline.write_bytes(b"python\0-m\0tensorpow.cli.node\0_serve\0--data-dir\0/tmp/node data \0")
    monkeypatch.setattr(node, "Path", lambda path: cmdline)
    assert (
        node._process_command_line(123)
        == "python -m tensorpow.cli.node _serve --data-dir /tmp/node data "
    )


def test_init_round_trips_unicode_network(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--data-dir", str(tmp_path)]
    network = "local-\U0001f30d"
    assert node.main(["init", *args, "--network", network]) == 0
    capsys.readouterr()
    assert node.main(["status", *args]) == 0
    assert json.loads(capsys.readouterr().out)["network"] == network
