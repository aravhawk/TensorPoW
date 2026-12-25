# Cross-platform verification and soak

Use an Apple Silicon Mac with MPS and an SSH-accessible Ubuntu x86 host
with CUDA. Check out the revision under test on the Mac and follow the
[verification setup](../../README.md#verification). Install rsync on both
hosts and tmux on the Mac. Prepare a remote Python 3.12 environment with
CUDA-enabled PyTorch and the project dependencies.

Run from the repository root. Set `CUDA_HOST` to the SSH destination and
`TENSORPOW_REMOTE_PYTHON` to the absolute path of the remote interpreter.
The runner defaults to python3 on each host's PATH. Use paths without spaces.

**Use a dedicated remote directory.** Both quick verification and soak launch
use `rsync --delete`, which removes remote files absent from the local tree.
Keep the remote environment outside this directory.

```bash
export TENSORPOW_REMOTE_DIR=tensorpow-soak
export TENSORPOW_REMOTE_PYTHON
bash scripts/cross_platform_handoff.sh quick --cuda-host "${CUDA_HOST:?}" --skip-install
```

With both environments prepared, `--skip-install` avoids editable pip installs.
The quick run checks pytest, Ruff lint and formatting, and mypy on both hosts.
It also checks the local lockfile, runs CPU, MPS and CUDA determinism tests,
and compares 45-step smoke reports across all four platform labels.

## Six-hour release gate

After quick verification passes, launch the detached soak. Use the same
environment variables for every command.

```bash
bash scripts/cross_platform_handoff.sh launch-soak --cuda-host "${CUDA_HOST:?}"
```

Check progress and compare the completed reports with

```bash
bash scripts/cross_platform_handoff.sh check-soak --cuda-host "${CUDA_HOST:?}"
```

Both workers must exit successfully after six hours. The comparison requires
matching consensus fields for macOS CPU/MPS and Ubuntu CPU/CUDA.

To cancel an active soak, run

```bash
bash scripts/cross_platform_handoff.sh cancel-soak --cuda-host "${CUDA_HOST:?}"
```
