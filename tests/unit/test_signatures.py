"""Tests for TensorPoW ML-DSA-65 signature helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey

from tensorpow.crypto import signatures
from tensorpow.crypto.signatures import (
    ML_DSA_65_PRIVATE_KEY_BYTES,
    ML_DSA_65_PUBLIC_KEY_BYTES,
    ML_DSA_65_SIGNATURE_BYTES,
    SIG_TYPE_LEGACY,
    SIG_TYPE_ML_DSA_65,
    Keypair,
    sign,
    verify,
    verify_batch,
    verify_by_sig_type,
)

# OpenSSL 3.5 pkeyutl -sign -rawin -pkeyopt deterministic:1 with the
# TensorPoW context, seed 00..1f and the nine ASCII bytes below.
MESSAGE = b"TensorPoW"
SEED = bytes(range(32))
PUBLIC_KEY = signatures.public_key_from_seed(SEED)
SIGNATURE = bytes.fromhex(
    (Path(__file__).parents[1] / "determinism/vectors/ml_dsa_65.hex").read_text()
)


def _corrupt(value: bytes) -> bytes:
    return bytes((value[0] ^ 0x01,)) + value[1:]


@pytest.mark.determinism
def test_fips204_seed_and_known_signature() -> None:
    assert hashlib.sha256(PUBLIC_KEY).hexdigest() == (
        "d666806e11cee19a7c989f7445f90dd419cf4d2d51db8c0fdb4c0f0a542238c9"
    )
    assert verify(MESSAGE, SIGNATURE, PUBLIC_KEY)
    # Provider signing is hedged, so verify its output against the pinned public key.
    key = MLDSA65PublicKey.from_public_bytes(PUBLIC_KEY)
    signature = sign(MESSAGE, SEED)
    key.verify(signature, MESSAGE, b"TensorPoW/ML-DSA-65/v1")
    with pytest.raises(InvalidSignature):
        key.verify(signature, MESSAGE)
    with pytest.raises(InvalidSignature):
        key.verify(signature, MESSAGE, b"another protocol")
    assert verify(b"", sign(b"", SEED), PUBLIC_KEY)


def test_keypair_generate_returns_raw_key_bytes_and_round_trips() -> None:
    keypair = Keypair.generate()
    message = b"tensorpow signature smoke"
    signature = sign(message, keypair.private_key)

    assert len(keypair.public_key) == ML_DSA_65_PUBLIC_KEY_BYTES
    assert len(keypair.private_key) == ML_DSA_65_PRIVATE_KEY_BYTES
    assert len(signature) == ML_DSA_65_SIGNATURE_BYTES
    assert verify(message, signature, keypair.public_key)


def test_sign_rejects_malformed_inputs() -> None:
    with pytest.raises(TypeError):
        sign("message", SEED)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sign(b"message", "private")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sign(b"message", b"short")


def test_verify_rejects_malformed_inputs() -> None:
    with pytest.raises(TypeError):
        verify("message", SIGNATURE, PUBLIC_KEY)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify(MESSAGE, "signature", PUBLIC_KEY)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify(MESSAGE, SIGNATURE, "public")  # type: ignore[arg-type]

    assert not verify(MESSAGE, SIGNATURE[:-1], PUBLIC_KEY)
    assert not verify(MESSAGE, SIGNATURE, PUBLIC_KEY[:-1])
    assert not verify(b"wrong", SIGNATURE, PUBLIC_KEY)
    assert not verify(MESSAGE, _corrupt(SIGNATURE), PUBLIC_KEY)


def test_keypair_constructor_rejects_malformed_lengths_and_types() -> None:
    with pytest.raises(ValueError):
        Keypair(public_key=b"short", private_key=SEED)
    with pytest.raises(ValueError):
        Keypair(public_key=PUBLIC_KEY, private_key=b"short")
    with pytest.raises(TypeError):
        Keypair(public_key="public", private_key=SEED)  # type: ignore[arg-type]


def test_verify_batch_accepts_all_valid_items_and_empty_batch() -> None:
    keypair = Keypair.generate()
    items = []
    for index in range(12):
        message = f"batch message {index}".encode()
        items.append((message, sign(message, keypair.private_key), keypair.public_key))

    assert verify_batch([])
    assert verify_batch(items)


def test_verify_batch_rejects_one_bad_signature() -> None:
    keypair = Keypair.generate()
    items = []
    for index in range(12):
        message = f"batch message {index}".encode()
        items.append((message, sign(message, keypair.private_key), keypair.public_key))

    message, signature, public_key = items[5]
    items[5] = (message, _corrupt(signature), public_key)

    assert not verify_batch(items)


def test_verify_batch_validates_shape() -> None:
    with pytest.raises(TypeError):
        verify_batch(())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_batch([b"not-a-tuple"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        verify_batch([(b"message", b"signature")])  # type: ignore[list-item]


def test_verify_batch_short_circuits_after_first_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class FakePublicKey:
        def verify(self, signature: bytes, message: bytes, context: bytes) -> None:
            assert context == signatures.SIGNATURE_CONTEXT
            nonlocal calls
            calls += 1
            if signature == b"bad".ljust(ML_DSA_65_SIGNATURE_BYTES, b"\x00"):
                raise InvalidSignature

    def fake_load_public_key(public_key: bytes) -> FakePublicKey | None:
        return FakePublicKey()

    monkeypatch.setattr(signatures, "_load_public_key", fake_load_public_key)

    assert not verify_batch(
        [
            (b"message-0", b"good".ljust(ML_DSA_65_SIGNATURE_BYTES, b"\x00"), PUBLIC_KEY),
            (b"message-1", b"bad".ljust(ML_DSA_65_SIGNATURE_BYTES, b"\x00"), PUBLIC_KEY),
            (b"message-2", b"good".ljust(ML_DSA_65_SIGNATURE_BYTES, b"\x00"), PUBLIC_KEY),
        ]
    )
    assert calls == 2


def test_verify_batch_reuses_loaded_public_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = 0

    class FakePublicKey:
        def verify(self, signature: bytes, message: bytes, context: bytes) -> None:
            assert context == signatures.SIGNATURE_CONTEXT
            return None

    def fake_load_public_key(public_key: bytes) -> FakePublicKey | None:
        nonlocal loads
        loads += 1
        return FakePublicKey()

    monkeypatch.setattr(signatures, "_load_public_key", fake_load_public_key)

    assert verify_batch(
        [
            (b"message-0", SIGNATURE, PUBLIC_KEY),
            (b"message-1", SIGNATURE, PUBLIC_KEY),
            (b"message-2", SIGNATURE, PUBLIC_KEY),
        ]
    )
    assert loads == 1


def test_verify_by_sig_type_dispatches_ml_dsa_65_and_rejects_unknown_types() -> None:
    assert verify_by_sig_type(
        SIG_TYPE_ML_DSA_65,
        MESSAGE,
        SIGNATURE,
        PUBLIC_KEY,
    )
    assert not verify_by_sig_type(
        SIG_TYPE_LEGACY,
        MESSAGE,
        SIGNATURE,
        PUBLIC_KEY,
    )
    assert not verify_by_sig_type(
        255,
        MESSAGE,
        SIGNATURE,
        PUBLIC_KEY,
    )
    with pytest.raises(TypeError):
        verify_by_sig_type("0", MESSAGE, SIGNATURE, PUBLIC_KEY)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        verify_by_sig_type(False, MESSAGE, SIGNATURE, PUBLIC_KEY)


def test_verify_by_sig_type_uses_dispatch_table(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_verify(message: bytes, signature: bytes, public_key: bytes) -> bool:
        return message == b"message" and signature == b"signature" and public_key == b"public"

    monkeypatch.setitem(signatures._SIG_DISPATCH, 42, fake_verify)

    assert verify_by_sig_type(42, b"message", b"signature", b"public")
    assert not verify_by_sig_type(42, b"wrong", b"signature", b"public")


@pytest.mark.determinism
def test_rejects_malformed_fips204_encodings_and_legacy_material() -> None:
    # The final 61 bytes encode 55 hint slots and six cumulative counts.
    prefix = SIGNATURE[:-61]
    for malformed in (
        prefix + bytes(55) + bytes([56] * 6),
        prefix + bytes(55) + bytes([1, 0, 0, 0, 0, 0]),
        prefix + bytes([3, 3]) + bytes(53) + bytes([2] * 6),
        prefix + bytes([4, 3]) + bytes(53) + bytes([2] * 6),
        prefix + bytes(54) + b"\x01" + bytes(6),
        SIGNATURE + b"\x00",
        bytes(64),
    ):
        assert not verify(MESSAGE, malformed, PUBLIC_KEY)
        assert not verify_batch([(MESSAGE, malformed, PUBLIC_KEY)])
    for key in (PUBLIC_KEY + b"\x00", PUBLIC_KEY[:-1], _corrupt(PUBLIC_KEY), bytes(32)):
        assert not verify(MESSAGE, SIGNATURE, key)
        assert not verify_batch([(MESSAGE, SIGNATURE, key)])
    with pytest.raises(ValueError, match="does not match"):
        Keypair(PUBLIC_KEY, bytes(32))
    with pytest.raises(ValueError):
        sign(MESSAGE, SEED + b"\x00")
