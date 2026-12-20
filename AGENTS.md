# AGENTS.md

Repository instructions for AI coding agents and contributors working on `aravhawk/TensorPoW`.

## Stack and Environment
- Python >= 3.12 managed with `uv` (`pyproject.toml`, `uv.lock`)
- Source code lives in `src/`, tests in `tests/`, scripts in `scripts/`, and protocol specification in `PROTOCOL_SPEC.md`

## Verification Commands
Run these before opening or updating any pull request:

```bash
uv run pytest
uv run ruff check src tests
uv run mypy src scripts
```

## Standing Boundaries
- Never commit plaintext secrets, `.env` files, or local credentials.
- Work on a dedicated branch and open a pull request rather than pushing directly to `main`.
- Every PR must include numbered Acceptance Criteria (`AC-001`, `AC-002`, ...) with exact command output or verified artifact proof.
- Keep consensus and determinism changes covered by `@pytest.mark.determinism` tests where applicable.
