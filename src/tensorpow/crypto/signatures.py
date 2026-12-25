"""ML-DSA-65 signatures and signature-type dispatch for TensorPoW."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import (
    MLDSA65PrivateKey,
    MLDSA65PublicKey,
)

SIG_TYPE_LEGACY: Final[int] = 0  # Retired before genesis. Never dispatched.
SIG_TYPE_ML_DSA_65: Final[int] = 1
SIG_TYPE_ML_DSA_65_BIT: Final[int] = 1 << SIG_TYPE_ML_DSA_65
ML_DSA_65_PUBLIC_KEY_BYTES: Final[int] = 1952
ML_DSA_65_PRIVATE_KEY_BYTES: Final[int] = 32  # FIPS 204 key-generation seed
ML_DSA_65_SIGNATURE_BYTES: Final[int] = 3309
SIGNATURE_CONTEXT: Final[bytes] = b"TensorPoW/ML-DSA-65/v1"

_Verifier = Callable[[bytes, bytes, bytes], bool]


def _require_bytes(name: str, value: bytes) -> None:
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be bytes")


def _require_exact_bytes(name: str, value: bytes, expected_len: int) -> None:
    _require_bytes(name, value)
    if len(value) != expected_len:
        raise ValueError(f"{name} must be {expected_len} bytes")


@dataclass(frozen=True, slots=True)
class Keypair:
    """Raw ML-DSA-65 keypair bytes."""

    public_key: bytes
    private_key: bytes = field(repr=False)

    def __post_init__(self) -> None:
        _require_exact_bytes("public_key", self.public_key, ML_DSA_65_PUBLIC_KEY_BYTES)
        _require_exact_bytes("private_key", self.private_key, ML_DSA_65_PRIVATE_KEY_BYTES)

        if self.public_key != public_key_from_seed(self.private_key):
            raise ValueError("public key does not match private seed")

    @classmethod
    def generate(cls) -> Keypair:
        private_key = MLDSA65PrivateKey.generate()
        return cls(
            public_key=private_key.public_key().public_bytes_raw(),
            private_key=private_key.private_bytes_raw(),
        )


def public_key_from_seed(seed: bytes) -> bytes:
    """Expand the recovery seed through the FIPS 204 provider."""
    _require_exact_bytes("seed", seed, ML_DSA_65_PRIVATE_KEY_BYTES)
    return MLDSA65PrivateKey.from_seed_bytes(seed).public_key().public_bytes_raw()


def sign(message: bytes, private_key: bytes) -> bytes:
    """Sign message with a raw 32-byte ML-DSA-65 private-key seed."""

    _require_bytes("message", message)
    _require_exact_bytes("private_key", private_key, ML_DSA_65_PRIVATE_KEY_BYTES)
    return MLDSA65PrivateKey.from_seed_bytes(private_key).sign(message, SIGNATURE_CONTEXT)


def verify(message: bytes, signature: bytes, public_key: bytes) -> bool:
    """Return whether signature is a valid ML-DSA-65 signature for message."""

    _require_bytes("message", message)
    _require_bytes("signature", signature)
    _require_bytes("public_key", public_key)
    if len(signature) != ML_DSA_65_SIGNATURE_BYTES:
        return False
    loaded_public_key = _load_public_key(public_key)
    if loaded_public_key is None:
        return False
    return _verify_with_loaded_public_key(message, signature, loaded_public_key)


def _load_public_key(public_key: bytes) -> MLDSA65PublicKey | None:
    if len(public_key) != ML_DSA_65_PUBLIC_KEY_BYTES:
        return None
    try:
        return MLDSA65PublicKey.from_public_bytes(public_key)
    except ValueError:
        return None


def _verify_with_loaded_public_key(
    message: bytes,
    signature: bytes,
    loaded_public_key: MLDSA65PublicKey,
) -> bool:
    try:
        # The provider implements FIPS 204 Verify, including canonical hint decoding.
        loaded_public_key.verify(signature, message, SIGNATURE_CONTEXT)
    except InvalidSignature:
        return False
    return True


def verify_batch(items: list[tuple[bytes, bytes, bytes]]) -> bool:
    """Return whether every ``(message, signature, public_key)`` item verifies."""

    if not isinstance(items, list):
        raise TypeError("items must be a list")

    loaded_public_keys: dict[bytes, MLDSA65PublicKey] = {}
    for item in items:
        if not isinstance(item, tuple):
            raise TypeError("batch item must be a tuple")
        if len(item) != 3:
            raise ValueError("batch item must contain message, signature, and public_key")
        message, signature, public_key = item
        _require_bytes("message", message)
        _require_bytes("signature", signature)
        _require_bytes("public_key", public_key)
        if len(signature) != ML_DSA_65_SIGNATURE_BYTES:
            return False

        loaded_public_key = loaded_public_keys.get(public_key)
        if loaded_public_key is None:
            loaded_public_key = _load_public_key(public_key)
            if loaded_public_key is None:
                return False
            loaded_public_keys[public_key] = loaded_public_key

        if not _verify_with_loaded_public_key(message, signature, loaded_public_key):
            return False
    return True


_SIG_DISPATCH: dict[int, _Verifier] = {
    SIG_TYPE_ML_DSA_65: verify,
}


def verify_by_sig_type(sig_type: int, message: bytes, signature: bytes, public_key: bytes) -> bool:
    """Verify signature through the protocol signature-type dispatch table."""

    if isinstance(sig_type, bool):
        raise TypeError("sig_type must be int, not bool")
    if not isinstance(sig_type, int):
        raise TypeError("sig_type must be int")

    verifier = _SIG_DISPATCH.get(sig_type)
    if verifier is None:
        return False
    return verifier(message, signature, public_key)
