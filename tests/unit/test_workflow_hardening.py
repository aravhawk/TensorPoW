"""M-10 / L-5 / L-9: CI workflows pin third-party actions and keep tokens minimal."""

from __future__ import annotations

import re
from pathlib import Path

WORKFLOWS = sorted((Path(__file__).resolve().parents[2] / ".github" / "workflows").glob("*.yml"))
USES_RE = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)(.*)$", re.MULTILINE)


def test_every_external_action_is_pinned_to_a_full_commit_sha() -> None:
    assert WORKFLOWS
    for workflow in WORKFLOWS:
        for reference, trailer in USES_RE.findall(workflow.read_text(encoding="utf-8")):
            if reference.startswith("./"):
                continue
            _action, _, ref = reference.partition("@")
            assert re.fullmatch(r"[0-9a-f]{40}", ref), (
                f"{workflow.name}: {reference} not SHA-pinned"
            )
            assert re.search(r"#\s*v\d+\.\d+\.\d+", trailer), f"{workflow.name}: missing version"


def test_workflows_default_to_no_token_permissions() -> None:
    for workflow in WORKFLOWS:
        text = workflow.read_text(encoding="utf-8")
        assert re.search(r"^permissions: \{\}$", text, re.MULTILINE), workflow.name


def test_daytona_key_is_step_scoped_and_runner_deps_are_hash_pinned() -> None:
    """L-5: the Daytona key never sits in job env next to unpinned installs."""

    requirements = WORKFLOWS[0].parents[1] / "requirements" / "daytona-runner.txt"
    pinned = requirements.read_text(encoding="utf-8")
    assert "daytona==" in pinned
    assert pinned.count("--hash=sha256:") >= pinned.count("==")
    for workflow in WORKFLOWS:
        lines = workflow.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if "pip install" in line and "daytona" in line:
                assert "--require-hashes" in line, workflow.name
            if re.match(r"^\s+DAYTONA_API_KEY: \$\{\{ secrets\.DAYTONA_API_KEY \}\}$", line):
                indent = len(line) - len(line.lstrip())
                previous = lines[index - 1].strip()
                assert indent == 10 or previous == "secrets:", (workflow.name, index + 1)


def test_sandbox_bootstrap_verifies_pinned_uv_and_installs_from_lockfile() -> None:
    import scripts.run_daytona_cuda_ci as runner

    command = runner.sandbox_install_command()
    assert not re.search(r"\|\s*(?:ba)?sh\b", command)
    assert "install.sh" not in command
    for digest in runner.UV_RELEASE_SHA256.values():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        assert digest in command
    assert command.index("sha256sum -c") < command.index("tar -xzf")
    assert f"/download/{runner.UV_VERSION}/" in command
    assert "sync --locked" in command


def test_ci_installs_the_locked_environment() -> None:
    """L-9: CI tests exactly what uv.lock pins instead of a fresh pip resolution."""

    for workflow in WORKFLOWS:
        text = workflow.read_text(encoding="utf-8")
        assert "pip install -e" not in text, workflow.name
        if re.search(r"run: (?:pytest|ruff|mypy)", text):
            assert "uv sync --locked" in text, workflow.name


def test_dependabot_ci_is_bound_to_the_verified_head() -> None:
    directory = WORKFLOWS[0].parent
    verify = (directory / "dependabot-verify.yml").read_text()
    assert "pull_request:" in verify
    assert "dependabot/fetch-metadata@" in verify
    assert "secrets." not in verify and ": write" not in verify

    workflow = (directory / "dependabot-auto-merge.yml").read_text()
    assert 'workflows: ["Verify Dependabot PR"]' in workflow
    assert "workflow_run.actor.login == 'dependabot[bot]'" in workflow
    assert "workflow_run.head_repository.full_name == github.repository" in workflow
    assert "actions/checkout" not in workflow
    validate, jobs = workflow.split("\n  ci:\n")
    ci, merge = jobs.split("\n  merge:\n")
    assert '.user.login == "dependabot[bot]"' in validate
    assert ".head.sha == env.HEAD_SHA" in validate
    assert ".commit.verification.verified == true" in validate
    assert "needs.validate.outputs.ready == 'true'" in ci
    assert "uses: ./.github/workflows/pr-ci-jobs.yml" in ci
    assert "head_sha: ${{ github.event.workflow_run.head_sha }}" in ci
    assert "needs: ci" in merge
    assert ".headRefOid == env.HEAD_SHA" in merge
    assert '.context == "approved-pr-ci" and .state == "SUCCESS"' in merge
    assert '--auto --merge --match-head-commit "$HEAD_SHA"' in merge


def test_draft_run_names_keep_the_pr_number() -> None:
    directory = WORKFLOWS[0].parent
    for name in ("pr-review-approved.yml", "dependabot-verify.yml"):
        workflow = (directory / name).read_text()
        # An unquoted space followed by # starts a YAML comment.
        assert 'run-name: "' in workflow
        assert ' PR #${{ github.event.pull_request.number }}"' in workflow
