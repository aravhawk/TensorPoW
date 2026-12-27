"""Consensus PoW kernel determinism vectors."""

from __future__ import annotations

import os
from typing import cast

import pytest
import torch

from tensorpow.crypto.signatures import SIG_TYPE_ML_DSA_65_BIT
from tensorpow.pow.challenge import FORMAT_EPOCH, FruitPowHeader, build_challenge_matrices
from tensorpow.pow.kernel import (
    Backend,
    matmul_int8,
    pow_digest,
    resolve_backend,
)

REFERENCE_POW_DIGEST = "cd2ca590d8d712af701b497f4a7fc5a068c395960d0a54771b259307352549b6"


def _reference_header() -> FruitPowHeader:
    return FruitPowHeader(
        version=FORMAT_EPOCH,
        sig_type_supported=SIG_TYPE_ML_DSA_65_BIT,
        effective_parent_hashes=(bytes.fromhex("11" * 32), bytes.fromhex("22" * 32)),
        latest_anchor=bytes.fromhex("33" * 32),
        tx_merkle_root=bytes.fromhex("44" * 32),
        timestamp_ms=1_779_841_408_123,
        shard_id=(3 << 16) | 5,
        nonce=42,
        parent_bitmap=b"\x01",
    )


@pytest.mark.determinism
def test_pow_kernel_reference_digest_matches_requested_backend() -> None:
    backend = cast(Backend, os.environ.get("TENSORPOW_DETERMINISM_BACKEND", "cpu"))
    if backend == "mps":
        if not torch.backends.mps.is_available():
            pytest.skip("PyTorch found no usable MPS device (including unsupported virtual GPUs)")
        try:
            probe = torch.ones((2, 2), dtype=torch.int32, device="mps")
            (probe @ probe).cpu()
        except RuntimeError as exc:
            pytest.skip(f"MPS could not run an int32 matrix multiplication: {exc}")

    left, right = build_challenge_matrices(_reference_header())
    resolved_backend = resolve_backend(backend)

    if backend != "auto":
        assert resolved_backend == backend

    digest = pow_digest(matmul_int8(left, right, backend=backend))
    assert digest.hex() == REFERENCE_POW_DIGEST
    assert digest == pow_digest(matmul_int8(left, right, backend="cpu"))
