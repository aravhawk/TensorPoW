# TensorPoW

TensorPoW is the reference implementation of a GPU-native proof-of-work
blockchain protocol for Tensorcoin. The protocol is built around deterministic
INT8 tensor computation and a fruit/anchor block structure designed for
cross-backend consensus verification.

The implementation is written in Python 3.12+, with PyTorch for portable tensor
execution, Cython for hot paths, BLAKE3 for hashing, Ed25519 for signatures,
libp2p for peer networking, and RocksDB for durable node state.

## Architecture

- `src/tensorpow/crypto`: hashing, signatures, and address primitives.
- `src/tensorpow/pow`: deterministic tensor challenge generation, verification,
  and mining search.
- `src/tensorpow/chain`: fruit and anchor block formats.
- `src/tensorpow/consensus`: BlockDAG ordering, anchor difficulty adjustment,
  dynamic K, and finality.
- `src/tensorpow/state`: UTXO storage and Merkle commitments.
- `src/tensorpow/tx`: transaction serialization, validation, and scripts.
- `src/tensorpow/mempool`: hierarchical sharding and fee-floor policy.
- `src/tensorpow/net`: libp2p gossip, relay, and data-availability paths.
- `src/tensorpow/storage`: RocksDB-backed persistence.
- `src/tensorpow/node`, `src/tensorpow/miner`, `src/tensorpow/wallet`,
  `src/tensorpow/rpc`, and `src/tensorpow/cli`: full-node orchestration and
  operator-facing tools.

[PROTOCOL_SPEC.md](PROTOCOL_SPEC.md) is the authoritative protocol specification.

## Verification

From the repository root, use Python 3.12 and uv 0.13.6 as in
[PR CI](.github/workflows/pr-ci-jobs.yml). On Ubuntu install `libgmp-dev` first.

```bash
uv sync --locked --all-extras --python 3.12
source .venv/bin/activate
ruff check .
ruff format --check .
mypy src scripts
pytest tests
```

CI also runs determinism tests on Linux x86 and ARM CPUs, Apple Silicon
with MPS, and a Daytona H100. Run the command for each available backend
locally. The hosted CUDA job uses `scripts/run_daytona_cuda_ci.py`.

```bash
TENSORPOW_DETERMINISM_BACKEND=cpu pytest -m determinism tests/determinism
TENSORPOW_DETERMINISM_BACKEND=mps pytest -m determinism tests/determinism
TENSORPOW_DETERMINISM_BACKEND=cuda pytest -m determinism tests/determinism
```

## Release Readiness

The reference tree includes unit, integration, adversarial, determinism, lint,
format, type-check, and bounded cross-backend smoke coverage. Before any
irreversible mainnet funds are placed at risk, operators must complete the
external release gates in `docs/testnet/operator.md`,
`docs/genesis/ceremony.md`, and `docs/operations/cross-platform-handoff.md`: a
six-hour CPU/MPS/CPU/CUDA soak with matching consensus reports, a public
30-day/100-node testnet, public genesis publication, and first-fruit evidence.

## Operator Tools

- `tensorpow-mine`: deterministic mining smoke tool.
- `tensorpow-node`: node init/start/stop/status/peers CLI.
- `tensorpow-wallet`: encrypted keystore, address, balance, send, import, and
  export CLI.
- `scripts/soak_test.py`: deterministic multi-platform state soak runner.
- `scripts/cross_platform_handoff.sh`: macOS to Linux CUDA verification and soak
  runner.
- `scripts/testnet_ops.py`: testnet genesis, bootstrap config, faucet
  transaction, and explorer/faucet facade helpers.
- `scripts/genesis_ceremony.py`: deterministic genesis ceremony artifact
  builder.

Edit the [whitepaper source](docs/whitepaper/tensorpow.md) and run
`python docs/whitepaper/build_whitepaper.py` in the activated environment.
The builder regenerates normalized Markdown, the PDF and both BLAKE3 hashes.
With Pandoc installed it also exports HTML and Typst. Only the PDF hash
is used as the whitepaper input to the [genesis ceremony](docs/genesis/ceremony.md).

## License

Owner-controlled additions are licensed under the Apache License, Version 2.0.
See `LICENSE`.

This repository was first published under the MIT License,
`Copyright (c) 2024 Tensorcoin`. That historic copyright and permission
notice is preserved in `NOTICE` and `LICENSES/MIT-Tensorcoin-2024.txt`.
Apache 2.0 does not relicense that historic MIT-licensed material as
exclusively owner-controlled. See `NOTICE` for licensing scope.

