# TensorPoW

TensorPoW is the reference implementation of a GPU-native proof-of-work
blockchain protocol for Tensorcoin. The protocol is built around deterministic
INT8 tensor computation and a fruit/anchor block structure designed for
cross-backend consensus verification.

The implementation is written in Python 3.12+, with PyTorch for portable tensor
execution, Cython for hot paths, BLAKE3 for hashing, ML-DSA-65 for signatures,
libp2p for peer networking, and RocksDB for durable node state.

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

The protocol is specified in `PROTOCOL_SPEC.md`.

## Release Readiness

The reference tree includes unit, integration, adversarial, determinism, lint,
format, type-check, and bounded cross-backend smoke coverage. Before any
irreversible mainnet funds are placed at risk, operators must complete the
external release gates in `docs/testnet/operator.md`,
`docs/genesis/ceremony.md`, and `docs/operations/mac-mini-handoff.md`: a
six-hour CPU/MPS/CPU/CUDA soak with matching consensus reports, a public
30-day/100-node testnet, public genesis publication, and first-fruit evidence.

## Operator Tools

- `tensorpow-mine`: deterministic mining smoke tool.
- `tensorpow-node`: node init/start/stop/status/peers CLI.
- `tensorpow-wallet`: encrypted keystore, address, balance, send, import, and
  export CLI.
- `scripts/soak_test.py`: deterministic multi-platform state soak runner.
- `scripts/mac_mini_handoff.sh`: Mac mini to CUDA-PC verification and soak
  runner.
- `scripts/testnet_ops.py`: testnet genesis, bootstrap config, faucet
  transaction, and explorer/faucet facade helpers.
- `scripts/genesis_ceremony.py`: deterministic genesis ceremony artifact
  builder.

Whitepaper artifacts live under `docs/whitepaper/`; the reproducible normalized
source hash and PDF hash are committed for ceremony input verification.

## License

Owner-controlled additions are licensed under the Apache License, Version 2.0.
See `LICENSE`.

This repository was first published under the MIT License,
`Copyright (c) 2024 Tensorcoin`. That historic copyright and permission
notice is preserved in `NOTICE` and `LICENSES/MIT-Tensorcoin-2024.txt`.
Apache 2.0 does not relicense that historic MIT-licensed material as
exclusively owner-controlled. See `NOTICE` for licensing scope.

