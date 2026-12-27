# Security Policy

## Reporting a vulnerability

**Never report a security vulnerability in a public GitHub issue or a public
pull request.** Discussions and other public channels are off limits too.

Report privately through either channel:

- [GitHub Private Vulnerability Reporting](https://github.com/aravhawk/TensorPoW/security/advisories/new)
  (preferred)
- Email: <security@aravjain.dev>

Please include:

- the affected commit and component
- what an attacker can do and under which conditions
- steps or a minimal proof of concept to reproduce it
- your platform and compute backend (CPU, CUDA or MPS), if relevant

Test only against your own nodes, wallets and data.

## Scope

Everything in this repository is in scope. Of most interest:

- consensus splits, including different results across CPU, CUDA and MPS
- proof-of-work verification, difficulty, ordering or finality bypasses
- double spends, inflation beyond the supply cap, or invalid state transitions
- signature, address, keystore or seed handling flaws
- remote crashes or resource exhaustion through P2P or JSON-RPC
- CI workflow flaws that expose secrets or run untrusted code with privileges

## Supported versions

TensorPoW is pre-launch. Fixes are made on `main`; there are no separately
maintained release branches.

## Disclosure

Please keep the report private until a fix is on `main` and we have agreed on
when to disclose it.
