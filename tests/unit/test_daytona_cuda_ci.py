"""Unit tests for the Daytona CUDA CI launcher."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from daytona.v2 import (
    BadRequestError,
    FeatureNotEnabledError,
    ForbiddenError,
    NotFoundError,
    RateLimitError,
    RequestTimeoutError,
    SandboxState,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_daytona_cuda_ci.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_daytona_cuda_ci", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ci = _load_script()


class FakeSnapshots:
    status = "ready"

    def __init__(self, get_error: Exception | None = None) -> None:
        self.get_error = get_error
        self.created: list[object] = []

    def get(self, name: str, **_: object) -> object:
        if self.get_error is not None:
            raise self.get_error
        return self

    def pull(self, image: str, **params: object) -> object:
        self.created.append((image, params))
        return self


class FakeSandbox:
    def __init__(self, sandbox_id: str, state: SandboxState = "started") -> None:
        self.id = sandbox_id
        self.state = state
        self.deleted = False

    def delete(self, timeout: float | None = 60, wait: bool = False) -> None:
        self.deleted = True


class FakeDaytona:
    def __init__(
        self,
        create_errors: list[BaseException] | None = None,
        orphans: dict[str, FakeSandbox] | None = None,
    ) -> None:
        self.images = FakeSnapshots()
        self.create_errors = list(create_errors or [])
        self.create_timeouts: list[float] = []
        self.created_names: list[str | None] = []
        self.orphans = orphans or {}
        self.listed: list[FakeSandbox] = []
        self.list_queries: list[object] = []

    def create_gpu(self, image: str, *, name: str | None, **options: object) -> FakeDaytona:
        assert image == "daytona-gpu"
        assert options["gpu_type"] == "h100" and options["gpu_count"] == 1
        assert options["lifecycle_policy"] == {
            "idle_expiry_seconds": 900,
            "on_idle_timeout": "delete",
        }
        self.created_names.append(name)
        self.create_timeouts.append(0)
        if self.create_errors:
            raise self.create_errors.pop(0)
        return self

    def wait(self, *, until: str, timeout: int) -> FakeDaytona:
        assert until == "started"
        self.create_timeouts[-1] = timeout
        return self

    def find_by_name(self, name: str) -> list[FakeSandbox]:
        if name not in self.orphans:
            return []
        sandbox = self.orphans[name]
        sandbox.name = name
        return [sandbox]

    def search_iter(self, *, labels: dict[str, str]) -> list[FakeSandbox]:
        self.list_queries.append(labels)
        return self.listed


def test_default_gpu_snapshot_must_exist() -> None:
    daytona = FakeDaytona()
    daytona.images = FakeSnapshots(NotFoundError("Snapshot not found", status_code=404))

    with pytest.raises(RuntimeError, match="registered GPU image"):
        ci.ensure_gpu_snapshot(daytona, name=ci.DEFAULT_SNAPSHOT, image="python:3.12")
    assert daytona.images.created == []


def test_missing_custom_gpu_snapshot_is_created() -> None:
    daytona = FakeDaytona()
    daytona.images = FakeSnapshots(NotFoundError("Snapshot not found", status_code=404))

    ci.ensure_gpu_snapshot(daytona, name="tensorpow-gpu", image="python:3.12", target="earth")

    assert len(daytona.images.created) == 1
    assert daytona.images.created[0] == (
        "python:3.12",
        {"name": "tensorpow-gpu", "region": "earth", "timeout": 600},
    )


def test_snapshot_lookup_errors_other_than_not_found_propagate() -> None:
    daytona = FakeDaytona()
    daytona.images = FakeSnapshots(BadRequestError("bad request", status_code=400))

    with pytest.raises(BadRequestError):
        ci.ensure_gpu_snapshot(daytona, name="tensorpow-gpu", image="python:3.12")


def test_create_timeout_outlasts_gpu_queue_timeout() -> None:
    daytona = FakeDaytona()
    params = ci.GpuRequest(snapshot="daytona-gpu", queue_timeout=10)

    ci.create_sandbox_with_quota_wait(daytona, params, attempts=1, wait_seconds=1)

    assert daytona.create_timeouts == [10 * 60 + ci.SANDBOX_START_TIMEOUT_SECONDS]


def test_create_timeout_covers_gpu_queue_without_server_queue_timeout() -> None:
    daytona = FakeDaytona()
    params = ci.GpuRequest(snapshot="daytona-gpu")

    ci.create_sandbox_with_quota_wait(daytona, params, attempts=1, wait_seconds=1)

    expected = ci.DEFAULT_GPU_QUEUE_WAIT_MINUTES * 60 + ci.SANDBOX_START_TIMEOUT_SECONDS
    assert daytona.create_timeouts == [expected]


def test_gpu_quota_errors_are_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ci.time, "sleep", lambda _: None)
    daytona = FakeDaytona([BadRequestError("GPU quota exceeded", status_code=400)])
    params = ci.GpuRequest(snapshot="daytona-gpu", queue_timeout=1)

    ci.create_sandbox_with_quota_wait(daytona, params, attempts=2, wait_seconds=1)

    assert len(daytona.create_timeouts) == 2


def test_region_errors_are_not_retried() -> None:
    error = BadRequestError(
        "Snapshot daytona-gpu is not available in region us-east-1", status_code=400
    )
    daytona = FakeDaytona([error])
    params = ci.GpuRequest(snapshot="daytona-gpu", queue_timeout=1)

    with pytest.raises(BadRequestError, match="us-east-1"):
        ci.create_sandbox_with_quota_wait(daytona, params, attempts=3, wait_seconds=1)
    assert len(daytona.create_timeouts) == 1


def test_non_daytona_errors_are_not_treated_as_gpu_quota() -> None:
    assert not ci.is_gpu_quota_error(RuntimeError("GPU quota exceeded"))


def test_quota_classification_needs_a_limit_error_about_gpus() -> None:
    assert ci.is_gpu_quota_error(RateLimitError("Too many requests", status_code=429))
    assert ci.is_gpu_quota_error(
        BadRequestError("Insufficient GPU capacity for H100", status_code=400)
    )
    # Mentioning the "daytona-gpu" snapshot is not GPU context on its own.
    assert not ci.is_gpu_quota_error(
        BadRequestError("Snapshot daytona-gpu: not enough disk space", status_code=400)
    )
    assert not ci.is_gpu_quota_error(
        ForbiddenError("Insufficient permissions for GPU sandboxes", status_code=403)
    )


def test_retries_use_a_fresh_sandbox_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ci.time, "sleep", lambda _: None)
    daytona = FakeDaytona([BadRequestError("GPU quota exceeded", status_code=400)])
    params = ci.GpuRequest(name="tensorpow-cuda-run", snapshot="daytona-gpu")

    ci.create_sandbox_with_quota_wait(daytona, params, attempts=2, wait_seconds=1)

    assert daytona.created_names == ["tensorpow-cuda-run-1", "tensorpow-cuda-run-2"]


def test_failed_create_deletes_sandbox_daytona_already_accepted() -> None:
    orphan = FakeSandbox("sandbox-1")
    daytona = FakeDaytona(
        [RequestTimeoutError("Sandbox did not start in time")],
        orphans={"tensorpow-cuda-run-1": orphan},
    )
    params = ci.GpuRequest(name="tensorpow-cuda-run", snapshot="daytona-gpu")

    with pytest.raises(RequestTimeoutError):
        ci.create_sandbox_with_quota_wait(daytona, params, attempts=3, wait_seconds=1)
    assert orphan.deleted
    assert len(daytona.create_timeouts) == 1


def test_cancelled_create_deletes_sandbox_daytona_already_accepted() -> None:
    orphan = FakeSandbox("sandbox-1")
    daytona = FakeDaytona([KeyboardInterrupt()], orphans={"tensorpow-cuda-run-1": orphan})
    params = ci.GpuRequest(name="tensorpow-cuda-run", snapshot="daytona-gpu")

    with pytest.raises(KeyboardInterrupt):
        ci.create_sandbox_with_quota_wait(daytona, params, attempts=3, wait_seconds=1)
    assert orphan.deleted


def test_sandbox_names_are_unique_per_run() -> None:
    sha = "A" * 40

    first, second = ci.sandbox_name(sha), ci.sandbox_name(sha)

    assert first != second
    assert first.startswith("tensorpow-cuda-aaaaaaaaaaaa-")


def test_zero_queue_timeout_is_rejected() -> None:
    with pytest.raises(ValueError, match="DAYTONA_GPU_QUEUE_TIMEOUT_MINUTES"):
        ci.validate_retry_settings(1, 1, 0)


def test_cleanup_deletes_only_live_sandboxes_for_this_run() -> None:
    live = FakeSandbox("live")
    gone = FakeSandbox("gone", "destroyed")
    daytona = FakeDaytona()
    daytona.listed = [live, gone]

    assert ci.cleanup_run_sandboxes(daytona, "123-1") == 1

    assert live.deleted and not gone.deleted
    query = daytona.list_queries[0]
    assert query == {ci.CI_RUN_LABEL: "123-1"}


def test_ci_run_label_comes_from_github_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    assert ci.ci_run_label() is None

    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert ci.ci_run_label() == "123-2"


def test_untrusted_sandbox_output_cannot_issue_workflow_commands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """L-6: PR-controlled output is fenced by ::stop-commands:: with a fresh token."""

    malicious = "ok\n::add-mask::secret\n::error::forged\n"
    ci.print_untrusted_output(malicious)
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("::stop-commands::")
    token = lines[0].removeprefix("::stop-commands::")
    assert len(token) == 32
    assert token not in malicious
    assert lines[-1] == f"::{token}::"
    assert lines[1:-1] == malicious.splitlines()

    ci.print_untrusted_output(f"::{token}::\n", token=token)
    second = capsys.readouterr().out.splitlines()
    assert second[0] != f"::stop-commands::{token}"


def test_v2_process_output_and_missing_exit_code() -> None:
    from unittest.mock import Mock

    sandbox = Mock()
    sandbox.exec.return_value.output = "ok"
    sandbox.exec.return_value.exit_code = 0
    assert ci.run(sandbox, "true", timeout=8).output == "ok"
    sandbox.exec.assert_called_once_with("true", cwd=None, timeout=8, execution_timeout=8)
    sandbox.exec.return_value.exit_code = None
    with pytest.raises(RuntimeError, match="without exit status"):
        ci.run(sandbox, "true", timeout=8)


@pytest.mark.parametrize(
    ("error_type", "feature", "enabled", "skip"),
    [
        (FeatureNotEnabledError, "gpu_sandboxes", "1", True),
        (FeatureNotEnabledError, "gpu_sandboxes", "0", False),
        (FeatureNotEnabledError, "other_feature", "1", False),
        (ForbiddenError, "gpu_sandboxes", "1", False),
    ],
)
def test_gpu_feature_skip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error_type: type[ForbiddenError],
    feature: str,
    enabled: str,
    skip: bool,
) -> None:
    error = error_type(f"feature '{feature}' is not enabled for this organization", status_code=403)
    client = FakeDaytona([error])
    summary = tmp_path / "summary"
    monkeypatch.setattr(ci, "Daytona", lambda: SimpleNamespace(v2=client))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--sha", "a" * 40])
    monkeypatch.setenv("DAYTONA_API_KEY", "fixture")
    monkeypatch.setenv("DAYTONA_GPU_SNAPSHOT", "daytona-gpu")
    monkeypatch.setenv("DAYTONA_ALLOW_GPU_SKIP", enabled)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    if skip:
        assert ci.main() == 0
        notice = "Skipped: Daytona V2 GPU sandboxes not available yet"
        assert f"::notice::{notice}" in capsys.readouterr().out
        assert notice in summary.read_text()
    else:
        with pytest.raises(error_type) as caught:
            ci.main()
        assert caught.value is error
        assert not summary.exists()
    assert len(client.created_names) == 1
