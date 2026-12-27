# Contributing to TensorPoW

Thanks for helping. By taking part you agree to the
[Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately as
described in [SECURITY.md](SECURITY.md), not in issues or pull requests.

## Setup

Follow [Install](README.md#install), then optionally add the Git hooks (ruff and
mypy) from the activated environment:

```bash
pre-commit install
```

## Checks

Run the [verification commands](README.md#verification) before opening a pull
request, including determinism tests for every backend you have. While iterating,
run focused tests, for example `pytest tests/unit/test_wallet.py`.

## Guidelines

- [PROTOCOL_SPEC.md](PROTOCOL_SPEC.md) is authoritative. A change in consensus
  behavior must update the specification too.
- Cover behavior changes and bug fixes with tests. Mark consensus and determinism
  checks with `@pytest.mark.determinism` where applicable.
- Do not loosen, skip or delete an existing assertion to make a change pass. If
  an expectation is wrong, explain why in the pull request.
- Change dependencies in `pyproject.toml` and update `uv.lock` with `uv lock`.
  The `daytona` pin must stay aligned with
  `.github/requirements/daytona-runner.txt`.
- Never commit secrets, `.env` files, keystores or node data.

## Whitepaper

Edit [docs/whitepaper/tensorpow.md](docs/whitepaper/tensorpow.md), then run:

```bash
python docs/whitepaper/build_whitepaper.py
```

This regenerates the PDF and both BLAKE3 hashes (plus normalized Markdown, and
with Pandoc installed, HTML and Typst). The PDF hash is an input to the
[genesis ceremony](docs/genesis/ceremony.md), so commit the regenerated files
with the source change.

## Pull requests

1. Work on a branch and open a pull request against `main`.
2. Fill in the [pull request template](.github/pull_request_template.md),
   including numbered acceptance criteria (`AC-001`, `AC-002`, ...) with command
   output or a linked artifact as proof.
3. CI runs automatically on non-draft pull requests from branches in this
   repository by authors with write access. Other pull requests, including forks,
   run CI after a maintainer approves the exact head commit.

Contributions are accepted under the [Apache License 2.0](LICENSE), as set out in
section 5 of that license. See [NOTICE](NOTICE) for licensing scope.
