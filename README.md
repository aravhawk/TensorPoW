# TensorPoW

TensorPoW is the reference implementation of a GPU-native proof-of-work
blockchain protocol for Tensorcoin (TSC). Its work function is deterministic
INT8 matrix multiplication, and consensus is designed to give byte-identical
results on CPU, CUDA and MPS.

**Status: pre-launch.** No mainnet or public testnet is running. This repository
is for reading, running and testing the protocol, not for holding funds.

## How it works

- **Proof of work:** a 1024 x 1024 signed INT8 matrix multiplication with INT32
  accumulation, hashed with BLAKE3.
- **BlockDAG:** *fruits* carry transactions under a fixed work target. *Anchors*
  order them and commit chain state under an adjusting target.
- **Ledger:** pure UTXO with ML-DSA-65 signatures and `tsc` Bech32m addresses.
- **Supply:** capped at 21,000,000 TSC, with no premine.

It is written in Python 3.12+ using PyTorch, libp2p and RocksDB.
[PROTOCOL_SPEC.md](PROTOCOL_SPEC.md) is the authoritative specification.

## Signatures from genesis

Tensorcoin spends, founder keys and signed launch evidence use
[FIPS 204 ML-DSA-65](https://csrc.nist.gov/pubs/fips/204/final) through
[cryptography](https://cryptography.io/en/latest/hazmat/primitives/asymmetric/mldsa/).
Use the locked environment with an ML-DSA-capable OpenSSL provider. There is
no fallback to classical signatures. The libp2p transport still uses Ed25519
PeerIds. Peer identities cannot authorize spends.

Generate fresh wallets and ceremony artifacts for this pre-launch network.
Old keystores, test chains and signed evidence are incompatible. Recovery uses
a 32-byte ML-DSA seed. Never reuse a seed from another scheme. Addresses remain
lowercase `tsc` Bech32m encodings of the domain-separated hash of the raw
1,952-byte public key. Check the recipient's newly derived address before sending.

A standard witness carries a 3,309-byte signature and the public key. Re-signing
can change the witness ID while preserving the transaction ID. Fees use actual
serialized bytes. The 8 KiB base budget remains in force alongside physical
limits of 60 KiB per transaction and 64 KiB per fruit payload.

## Install

You need Git, [uv](https://docs.astral.sh/uv/) and Linux or macOS on Apple
Silicon. CI uses uv 0.13.6 and installs `libgmp-dev` on Ubuntu. A GPU is
optional.

```bash
git clone https://github.com/aravhawk/TensorPoW.git
cd TensorPoW
uv sync --locked --all-extras --python 3.12
source .venv/bin/activate
```

## Use

### Mine

A smoke test of the work function against a fixed template. It does not join a
network or earn coins.

```bash
tensorpow-mine --max-nonce 1000                 # best available backend
tensorpow-mine --backend cpu --max-nonce 1000   # or cuda, mps
```

It prints JSON with `"found": true`, the backend, nonce and digest.

### Wallet

```bash
tensorpow-wallet create --wallet ~/.tensorpow/wallet.json
tensorpow-wallet address --wallet ~/.tensorpow/wallet.json
```

The wallet prompts for a password; for scripts use `--password-stdin` or
`--password-env NAME`. `balance` and `send` also take `--utxos FILE`, a JSON list
of unspent outputs. `send` prints a signed transaction but does not broadcast it.
`import` and `export` handle seed recovery.

### Node

```bash
tensorpow-node init
tensorpow-node start
tensorpow-node status
tensorpow-node stop
```

State lives in `~/.tensorpow/node` (override with `--data-dir`). The CLI manages
the process lifecycle only: it does not yet connect to peers, validate blocks or
serve RPC. The full node, P2P and JSON-RPC pieces are available as library code
in `tensorpow.node`, `tensorpow.net` and `tensorpow.rpc`; RPC methods are
described in [docs/openrpc.json](docs/openrpc.json).

## Agent Setup / Install Prompt

Paste into Claude Code, Codex, Grok Bot or another coding agent:

```text
Set up and verify TensorPoW on this machine.

1. Clone https://github.com/aravhawk/TensorPoW.git and cd into it. Read README.md and AGENTS.md.
2. Make sure uv is installed (CI uses 0.13.6). On Ubuntu, also install libgmp-dev.
3. Run: uv sync --locked --all-extras --python 3.12 && source .venv/bin/activate
4. No .env file, API keys or secrets are needed.
5. Run: ruff check . && ruff format --check . && mypy src scripts && pytest tests
6. Run: TENSORPOW_DETERMINISM_BACKEND=cpu pytest -m determinism tests/determinism
   If this machine has CUDA or Apple MPS, run it again with cuda or mps.
7. Run: tensorpow-mine --max-nonce 1000

Report the exact result of each step. If something fails, show the error.
Do not edit code or weaken tests to make it pass.
```

## Verification

From the repository root, set up the locked environment as in
[Install](#install), then run the checks used by
[PR CI](.github/workflows/pr-ci-jobs.yml):

```bash
ruff check .
ruff format --check .
mypy src scripts
pytest tests
```

CI also runs determinism tests on Linux x86 and ARM CPUs, Apple Silicon with MPS,
and a Daytona H100 (through `scripts/run_daytona_cuda_ci.py`). Run the command
for each backend you have:

```bash
TENSORPOW_DETERMINISM_BACKEND=cpu pytest -m determinism tests/determinism
TENSORPOW_DETERMINISM_BACKEND=mps pytest -m determinism tests/determinism
TENSORPOW_DETERMINISM_BACKEND=cuda pytest -m determinism tests/determinism
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/tensorpow/crypto` | Hashing, signatures, addresses |
| `src/tensorpow/pow` | Tensor challenge, verification, mining search |
| `src/tensorpow/chain`, `consensus` | Block formats, BlockDAG ordering, difficulty, finality |
| `src/tensorpow/tx`, `state`, `storage` | Transactions and scripts, UTXO commitments, RocksDB |
| `src/tensorpow/mempool`, `net` | Sharding and fee floors; gossip, relay, data availability |
| `src/tensorpow/node`, `wallet`, `rpc`, `cli` | Node orchestration and user-facing tools |
| `src/tensorpow/codec` | Transaction and topology compression |
| `scripts/` | Soak, testnet, genesis, launch-gate and CI tooling |
| `tests/` | Unit, integration, adversarial, determinism and docs tests |

## Documentation

- [Protocol specification](PROTOCOL_SPEC.md)
- [Whitepaper](docs/whitepaper/tensorpow.pdf) ([source](docs/whitepaper/tensorpow.md))
- [JSON-RPC schema](docs/openrpc.json)
- [Public testnet operator guide](docs/testnet/operator.md)
- [Genesis ceremony runbook](docs/genesis/ceremony.md)
- [Cross-platform verification and soak](docs/operations/cross-platform-handoff.md)
- [Attack regression notes](docs/security)

## Before mainnet

Passing tests does not clear the project for real funds. These external gates
must be completed first:

- a six-hour CPU/MPS/CPU/CUDA soak with matching consensus reports
  ([runbook](docs/operations/cross-platform-handoff.md))
- a public testnet with 100 nodes for 30 days
  ([guide](docs/testnet/operator.md))
- public genesis publication and first-fruit evidence
  ([runbook](docs/genesis/ceremony.md))

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately as
described in [SECURITY.md](SECURITY.md), never in a public issue or pull request.

## License

Owner-controlled additions are licensed under the Apache License, Version 2.0.
See `LICENSE`.

This repository was first published under the MIT License,
`Copyright (c) 2024 Tensorcoin`. That historic copyright and permission
notice is preserved in `NOTICE` and `LICENSES/MIT-Tensorcoin-2024.txt`.
Apache 2.0 does not relicense that historic MIT-licensed material as
exclusively owner-controlled. See `NOTICE` for licensing scope.

### Daytona V2 H100 CI

CI still attempts H100 verification. If Daytona raises `FeatureNotEnabledError`
for `gpu_sandboxes` during launch, the job posts a skip notice and summary.
A skipped run provides no CUDA determinism result. Other errors still fail CI.

TODO: Remove `DAYTONA_ALLOW_GPU_SKIP` from both CI workflows and require H100
verification again when Daytona V2 GPU sandboxes ship.

The runner uses the existing repository secret `DAYTONA_API_KEY` and requests a
single H100 from Daytona V2. `DAYTONA_GPU_SNAPSHOT` now selects a registered
image name or ID. It defaults to `daytona-gpu`. For a custom name, set
`DAYTONA_GPU_SNAPSHOT_IMAGE` to the source container image. The profile script
checks the named image and can pull a missing custom image. V2 allocates the GPU
at launch. The runner waits for startup, verifies the device, and deletes the
sandbox on exit. A separate cleanup step finds leftovers by CI run and attempt.
