"""Run TensorPoW CUDA determinism checks inside a Daytona GPU sandbox."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import signal
import sys
import time
import uuid
from dataclasses import dataclass
from types import FrameType

from daytona import Daytona, DaytonaV2Client
from daytona.v2 import (
    BadRequestError,
    FeatureNotEnabledError,
    LimitExceededError,
    NotFoundError,
    RateLimitError,
    Sandbox,
)


@dataclass(frozen=True)
class GpuRequest:
    snapshot: str
    name: str | None = None
    target: str | None = None
    queue_timeout: int | None = None
    labels: dict[str, str] | None = None


DEFAULT_REPOSITORY = "aravhawk/TensorPoW"
DEFAULT_SNAPSHOT = "daytona-gpu"
DEFAULT_SNAPSHOT_IMAGE = "python:3.12"
DEFAULT_EXPECTED_DEVICE_TOKENS = "h100"
DEFAULT_GPU_CREATE_ATTEMPTS = 30
DEFAULT_GPU_CREATE_WAIT_SECONDS = 60
DEFAULT_GPU_QUEUE_WAIT_MINUTES = 30
SANDBOX_START_TIMEOUT_SECONDS = 300
SANDBOX_REPO_DIR = "/tmp/tensorpow"
SANDBOX_PYTHON = f"{SANDBOX_REPO_DIR}/.venv/bin/python"
SANDBOX_UV_DIR = "/tmp/tensorpow-uv"
# Pinned uv release used inside the sandbox; the tarball is checked against these
# SHA-256 digests (from the release's .sha256 assets) before anything is executed.
UV_VERSION = "0.13.6"
UV_RELEASE_SHA256 = {
    "x86_64-unknown-linux-gnu": "f29c3e94ffabd7e6f3ba521dba169a9b7ec12100bf3257087f0f24f6123f3645",
    "aarch64-unknown-linux-gnu": "229e194255c7958d86d56e8790d969a6f74736592133f0dfd0076f754c642c1d",
}
REPOSITORY_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
# "gpu" as its own word, so the "daytona-gpu" snapshot name alone doesn't count.
GPU_WORD_RE = re.compile(r"(?<![\w-])gpus?\b|graphics processing unit")
CI_RUN_LABEL = "ci-run"


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    output: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository",
        default=os.environ.get(
            "TENSORPOW_CI_REPOSITORY",
            os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPOSITORY),
        ),
        help="GitHub repository to clone, in owner/name form.",
    )
    parser.add_argument(
        "--sha",
        default=os.environ.get("TENSORPOW_CI_SHA", os.environ.get("GITHUB_SHA", "")),
        help="Exact 40-character commit SHA to test.",
    )
    parser.add_argument(
        "--snapshot",
        default=os.environ.get("DAYTONA_GPU_SNAPSHOT", DEFAULT_SNAPSHOT),
        help="Daytona GPU snapshot name or ID.",
    )
    parser.add_argument(
        "--target",
        default=os.environ.get("DAYTONA_TARGET"),
        help=("Optional Daytona V2 region. Leave unset for automatic scheduling."),
    )
    parser.add_argument(
        "--snapshot-image",
        default=os.environ.get("DAYTONA_GPU_SNAPSHOT_IMAGE", DEFAULT_SNAPSHOT_IMAGE),
        help="Base image to use if the Daytona GPU snapshot must be created.",
    )
    parser.add_argument(
        "--expected-device-tokens",
        default=os.environ.get(
            "DAYTONA_GPU_EXPECTED_DEVICE_TOKENS",
            DEFAULT_EXPECTED_DEVICE_TOKENS,
        ),
        help="Comma- or space-separated tokens that must appear in the CUDA device name.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=int(os.environ.get("DAYTONA_CUDA_COMMAND_TIMEOUT", "1800")),
        help="Per-command timeout in seconds.",
    )
    parser.add_argument(
        "--gpu-create-attempts",
        type=int,
        default=int(
            os.environ.get(
                "DAYTONA_GPU_CREATE_ATTEMPTS",
                str(DEFAULT_GPU_CREATE_ATTEMPTS),
            )
        ),
        help="Sandbox creation attempts when Daytona reports GPU quota exhaustion.",
    )
    parser.add_argument(
        "--gpu-create-wait-seconds",
        type=int,
        default=int(
            os.environ.get(
                "DAYTONA_GPU_CREATE_WAIT_SECONDS",
                str(DEFAULT_GPU_CREATE_WAIT_SECONDS),
            )
        ),
        help="Seconds to wait between GPU quota retry attempts.",
    )
    queue_timeout_env = os.environ.get("DAYTONA_GPU_QUEUE_TIMEOUT_MINUTES")
    parser.add_argument(
        "--gpu-queue-timeout-minutes",
        type=int,
        default=int(queue_timeout_env) if queue_timeout_env else None,
        help=(
            "Minutes Daytona may queue the sandbox for GPU capacity before cancelling it. "
            "Requires Daytona's queue timeout feature for the organization."
        ),
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Only delete sandboxes left behind by this GitHub Actions run, then exit.",
    )
    return parser.parse_args()


def validate_inputs(
    repository: str,
    sha: str,
    snapshot: str,
    snapshot_image: str,
    expected_device_tokens: tuple[str, ...],
) -> None:
    if not REPOSITORY_RE.fullmatch(repository):
        raise ValueError(f"invalid repository: {repository!r}")
    if not SHA_RE.fullmatch(sha):
        raise ValueError("sha must be a 40-character hex commit")
    if not snapshot.strip():
        raise ValueError("DAYTONA_GPU_SNAPSHOT must not be empty")
    if not snapshot_image.strip():
        raise ValueError("DAYTONA_GPU_SNAPSHOT_IMAGE must not be empty")
    if not expected_device_tokens:
        raise ValueError("DAYTONA_GPU_EXPECTED_DEVICE_TOKENS must not be empty")
    if not os.environ.get("DAYTONA_API_KEY"):
        raise ValueError("DAYTONA_API_KEY is required")


def validate_retry_settings(
    attempts: int, wait_seconds: int, queue_timeout_minutes: int | None
) -> None:
    if attempts < 1:
        raise ValueError("DAYTONA_GPU_CREATE_ATTEMPTS must be at least 1")
    if wait_seconds < 1:
        raise ValueError("DAYTONA_GPU_CREATE_WAIT_SECONDS must be at least 1")
    if queue_timeout_minutes is not None and queue_timeout_minutes < 1:
        raise ValueError("DAYTONA_GPU_QUEUE_TIMEOUT_MINUTES must be at least 1")


def run(sandbox: Sandbox, command: str, *, cwd: str | None = None, timeout: int) -> CommandResult:
    print(f"\n$ {command}", flush=True)
    response = sandbox.exec(command, cwd=cwd, timeout=timeout, execution_timeout=timeout)
    output = response.output
    if output:
        print_untrusted_output(output)
    if response.exit_code is None:
        raise RuntimeError(f"Command ended without exit status: {response.reason}")
    result = CommandResult(exit_code=int(response.exit_code), output=output)
    if result.exit_code != 0:
        raise RuntimeError(f"command failed with exit code {result.exit_code}: {command}")
    return result


def print_untrusted_output(output: str, *, token: str | None = None) -> None:
    """Print PR-controlled sandbox output without letting it issue workflow commands.

    GitHub Actions parses ``::command::`` lines on stdout (``::add-mask::``,
    ``::error::``, ``::set-output::``...). The output is wrapped in a
    ``::stop-commands::<token>`` block with a fresh random token the PR code cannot
    know, so nothing inside it is interpreted.
    """

    stop_token = uuid.uuid4().hex if token is None else token
    while stop_token in output:
        stop_token = uuid.uuid4().hex
    print(f"::stop-commands::{stop_token}", flush=True)
    try:
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
    finally:
        print(f"::{stop_token}::", flush=True)


def shell_join(*parts: str) -> str:
    return " ".join(shlex.quote(part) for part in parts)


def is_gpu_quota_error(exc: BaseException) -> bool:
    if isinstance(exc, RateLimitError):
        return True
    # Daytona reports quota and resource-limit rejections as HTTP 400.
    if not isinstance(exc, (BadRequestError, LimitExceededError)):
        return False
    message = str(exc).lower()
    has_gpu_context = GPU_WORD_RE.search(message) is not None
    has_limit_context = (
        "quota" in message
        or "rate limit" in message
        or "limit exceeded" in message
        or "maximum allowed" in message
        or "too many" in message
        or "capacity" in message
        or "insufficient" in message
        or "not enough" in message
    )
    return has_gpu_context and has_limit_context


def sandbox_name(sha: str) -> str:
    return f"tensorpow-cuda-{sha[:12].lower()}-{uuid.uuid4().hex[:12]}"


def ci_run_label() -> str | None:
    """Identify the current GitHub Actions run attempt, if running in Actions."""

    run_id = os.environ.get("GITHUB_RUN_ID")
    if not run_id:
        return None
    return f"{run_id}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"


def delete_orphaned_sandbox(daytona: DaytonaV2Client, name: str) -> None:
    """Delete a sandbox that Daytona accepted before a create call failed."""

    for sandbox in daytona.find_by_name(name):
        if sandbox.name == name and sandbox.state not in ("destroyed", "destroying"):
            print(f"Deleting orphaned Daytona sandbox {sandbox.id}", flush=True)
            sandbox.delete(timeout=60)


def create_sandbox_with_quota_wait(
    daytona: DaytonaV2Client,
    params: GpuRequest,
    *,
    attempts: int,
    wait_seconds: int,
) -> Sandbox:
    # On-demand GPU sandboxes queue server-side until capacity frees up, so the
    # client timeout must outlast the queue wait plus sandbox startup.
    queue_wait_minutes = params.queue_timeout or DEFAULT_GPU_QUEUE_WAIT_MINUTES
    create_timeout = queue_wait_minutes * 60 + SANDBOX_START_TIMEOUT_SECONDS
    for attempt in range(1, attempts + 1):
        # A fresh name per attempt, so a retry never collides with a sandbox that a
        # failed attempt left behind while it is still being deleted.
        name = f"{params.name}-{attempt}" if params.name else None
        try:
            sandbox = daytona.create_gpu(
                params.snapshot,
                gpu_type="h100",
                gpu_count=1,
                name=name,
                region=params.target,
                labels=params.labels,
                user="root",
                wait_seconds=0,
                lifecycle_policy={"idle_expiry_seconds": 900, "on_idle_timeout": "delete"},
                create_timeout_seconds=queue_wait_minutes * 60 if params.queue_timeout else None,
            )
            return sandbox.wait(until="started", timeout=create_timeout)
        except BaseException as exc:
            # A create can time out, fail, or be cancelled after Daytona has accepted
            # (and queued) the sandbox, leaving no handle to delete it; find it by name.
            if name:
                try:
                    delete_orphaned_sandbox(daytona, name)
                except Exception as cleanup_exc:
                    print(
                        f"Failed to clean up Daytona sandbox {name!r}: {cleanup_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            if not is_gpu_quota_error(exc):
                raise
            if attempt == attempts:
                raise
            print(
                "Daytona GPU quota is currently unavailable; "
                f"waiting {wait_seconds}s before retry {attempt + 1}/{attempts}.",
                flush=True,
            )
            time.sleep(wait_seconds)

    raise RuntimeError("unreachable GPU sandbox retry state")


def parse_expected_device_tokens(value: str) -> tuple[str, ...]:
    tokens = tuple(token for token in re.split(r"[\s,]+", value.lower().strip()) if token)
    return tokens


def assert_expected_gpu(
    sandbox: Sandbox,
    *,
    expected_device_tokens: tuple[str, ...],
    timeout: int,
) -> None:
    run(sandbox, "nvidia-smi", timeout=timeout)
    result = run(
        sandbox,
        f"{shlex.quote(SANDBOX_PYTHON)} - <<'PY'\n"
        "import torch\n"
        "assert torch.cuda.is_available(), 'CUDA is not available to PyTorch'\n"
        "print(torch.cuda.get_device_name(0))\n"
        "PY",
        cwd=SANDBOX_REPO_DIR,
        timeout=timeout,
    )
    device_name = result.output.strip().splitlines()[-1].lower()
    missing = [token for token in expected_device_tokens if token not in device_name]
    if missing:
        raise RuntimeError(
            "Daytona GPU device does not match expected GPU: "
            f"{device_name!r} is missing {', '.join(missing)}"
        )


def ensure_gpu_snapshot(
    daytona: DaytonaV2Client, *, name: str, image: str, target: str | None = None
) -> None:
    try:
        image_info = daytona.images.get(name, wait="ready", timeout=600)
    except NotFoundError as exc:
        if name == DEFAULT_SNAPSHOT:
            raise RuntimeError(
                f"Daytona V2 GPU image {name!r} was not found. "
                "Set DAYTONA_GPU_SNAPSHOT to a registered GPU image."
            ) from exc
        image_info = daytona.images.pull(image, name=name, region=target, timeout=600)
    if image_info.status != "ready":
        raise RuntimeError(f"Daytona image {name!r} is {image_info.status}")


def cleanup_run_sandboxes(daytona: DaytonaV2Client, run_label: str) -> int:
    """Delete every live sandbox labelled with this CI run; return how many."""

    deleted = 0
    for sandbox in daytona.search_iter(labels={CI_RUN_LABEL: run_label}):
        if sandbox.state in ("destroyed", "destroying"):
            continue
        print(f"Deleting leftover Daytona sandbox {sandbox.id}", flush=True)
        sandbox.delete(timeout=60)
        deleted += 1
    return deleted


def main() -> int:
    args = parse_args()
    if args.cleanup:
        if not os.environ.get("DAYTONA_API_KEY"):
            raise ValueError("DAYTONA_API_KEY is required")
        run_label = ci_run_label()
        if run_label is None:
            raise ValueError("--cleanup only works inside GitHub Actions (GITHUB_RUN_ID unset)")
        client = Daytona().v2
        deleted = cleanup_run_sandboxes(client, run_label)
        print(f"Deleted {deleted} leftover Daytona sandbox(es) for run {run_label}.")
        return 0

    repository = str(args.repository)
    sha = str(args.sha)
    snapshot = str(args.snapshot)
    snapshot_image = str(args.snapshot_image)
    expected_device_tokens = parse_expected_device_tokens(str(args.expected_device_tokens))
    target = str(args.target) if args.target else None
    timeout = int(args.timeout)
    gpu_create_attempts = int(args.gpu_create_attempts)
    gpu_create_wait_seconds = int(args.gpu_create_wait_seconds)
    gpu_queue_timeout_minutes = (
        int(args.gpu_queue_timeout_minutes) if args.gpu_queue_timeout_minutes is not None else None
    )

    validate_inputs(repository, sha, snapshot, snapshot_image, expected_device_tokens)
    validate_retry_settings(gpu_create_attempts, gpu_create_wait_seconds, gpu_queue_timeout_minutes)
    daytona = Daytona().v2
    sandbox: Sandbox | None = None

    try:
        # Managed GPU images may be launchable without appearing in the project image list.
        if snapshot != DEFAULT_SNAPSHOT:
            ensure_gpu_snapshot(daytona, name=snapshot, image=snapshot_image, target=target)
        try:
            sandbox = create_sandbox_with_quota_wait(
                daytona,
                GpuRequest(
                    name=sandbox_name(sha),
                    snapshot=snapshot,
                    target=target,
                    queue_timeout=gpu_queue_timeout_minutes,
                    labels={
                        "repo": repository.replace("/", "-"),
                        "commit": sha,
                        "purpose": "tensorpow-cuda-ci",
                        **({CI_RUN_LABEL: run_label} if (run_label := ci_run_label()) else {}),
                    },
                ),
                attempts=gpu_create_attempts,
                wait_seconds=gpu_create_wait_seconds,
            )
        except FeatureNotEnabledError as exc:
            if (
                os.environ.get("DAYTONA_ALLOW_GPU_SKIP") != "1"
                or "feature 'gpu_sandboxes' is not enabled" not in exc.message
            ):
                raise
            notice = "Skipped: Daytona V2 GPU sandboxes not available yet"
            print(f"::notice::{notice}", flush=True)
            if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(summary, "a", encoding="utf-8") as report:
                    print(f"**{notice}**", file=report)
            return 0
        target_label = target or "organization default"
        print(
            f"Started Daytona V2 H100 sandbox {sandbox.id} "
            f"from snapshot {snapshot!r} in target {target_label!r}"
        )

        clone_url = f"https://github.com/{repository}.git"
        run(
            sandbox,
            shell_join(
                "git",
                "clone",
                "--no-tags",
                "--filter=blob:none",
                clone_url,
                SANDBOX_REPO_DIR,
            ),
            timeout=timeout,
        )
        run(
            sandbox,
            shell_join("git", "fetch", "--no-tags", "--depth", "1", "origin", sha),
            cwd=SANDBOX_REPO_DIR,
            timeout=timeout,
        )
        run(
            sandbox,
            shell_join("git", "checkout", "--detach", sha),
            cwd=SANDBOX_REPO_DIR,
            timeout=timeout,
        )
        run(
            sandbox,
            "if command -v apt-get >/dev/null 2>&1; then "
            'if [ "$(id -u)" -eq 0 ]; then apt-get update && apt-get install -y libgmp-dev; '
            "else sudo apt-get update && sudo apt-get install -y libgmp-dev; fi; fi",
            timeout=timeout,
        )
        run(
            sandbox,
            sandbox_install_command(),
            cwd=SANDBOX_REPO_DIR,
            timeout=timeout,
        )
        assert_expected_gpu(sandbox, expected_device_tokens=expected_device_tokens, timeout=timeout)
        run(
            sandbox,
            f"TENSORPOW_DETERMINISM_BACKEND=cuda {shlex.quote(SANDBOX_PYTHON)} "
            "-m pytest -m determinism tests/determinism",
            cwd=SANDBOX_REPO_DIR,
            timeout=timeout,
        )
        return 0
    finally:
        if sandbox is not None:
            print(f"Deleting Daytona sandbox {sandbox.id}")
            # Don't let a slow or failed teardown replace the test result; in Actions
            # the cleanup step retries deletion of anything left behind.
            try:
                sandbox.delete(timeout=120)
            except Exception as exc:
                print(f"Failed to delete Daytona sandbox {sandbox.id}: {exc}", file=sys.stderr)


def sandbox_install_command() -> str:
    """Return the sandbox setup command: verified pinned uv, then a locked install.

    No ``curl | sh``: the uv release tarball is downloaded, checked against a pinned
    SHA-256 and only then unpacked, and dependencies come from uv.lock with its hashes
    (``uv sync --locked``) instead of a fresh resolution.
    """

    x86 = UV_RELEASE_SHA256["x86_64-unknown-linux-gnu"]
    arm = UV_RELEASE_SHA256["aarch64-unknown-linux-gnu"]
    release = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}"
    return (
        "set -eu; "
        'case "$(uname -m)" in '
        f"x86_64) triple=x86_64-unknown-linux-gnu; digest={x86} ;; "
        f"aarch64|arm64) triple=aarch64-unknown-linux-gnu; digest={arm} ;; "
        '*) echo "unsupported sandbox architecture" >&2; exit 1 ;; '
        "esac; "
        f"mkdir -p {SANDBOX_UV_DIR}; "
        f'curl -fsSL -o {SANDBOX_UV_DIR}/uv.tar.gz "{release}/uv-$triple.tar.gz"; '
        f'printf "%s  %s\\n" "$digest" {SANDBOX_UV_DIR}/uv.tar.gz | sha256sum -c -; '
        f"tar -xzf {SANDBOX_UV_DIR}/uv.tar.gz -C {SANDBOX_UV_DIR}; "
        f'UV_BIN="{SANDBOX_UV_DIR}/uv-$triple/uv"; '
        '"$UV_BIN" sync --locked --all-extras --python 3.12'
    )


def _interrupt_on_sigterm(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    # GitHub Actions cancels with SIGINT, then SIGTERM; turn both into
    # KeyboardInterrupt so the sandbox cleanup paths run.
    signal.signal(signal.SIGTERM, _interrupt_on_sigterm)
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Daytona CUDA CI failed: {exc}", file=sys.stderr)
        raise
