"""Consensus byte budgets shared by transaction, state, mining and relay code."""

from typing import Final

from tensorpow.crypto.signatures import ML_DSA_65_PUBLIC_KEY_BYTES, ML_DSA_65_SIGNATURE_BYTES

MULTISIG_MAX_KEYS: Final = 15
HASHLOCK_MAX_PREIMAGE_BYTES: Final = 520
PKH_WITNESS_BYTES: Final = ML_DSA_65_SIGNATURE_BYTES + ML_DSA_65_PUBLIC_KEY_BYTES
TX_WITNESS_MAX_BYTES: Final = (
    2 + HASHLOCK_MAX_PREIMAGE_BYTES + MULTISIG_MAX_KEYS * ML_DSA_65_SIGNATURE_BYTES
)
TX_OUTPUT_PAYLOAD_MAX_BYTES: Final = 32 + 2 + MULTISIG_MAX_KEYS * ML_DSA_65_PUBLIC_KEY_BYTES

# Retain the 8 KiB budget for everything except the expansion of key/signature
# slots. Separately cap actual bytes, leaving room for coinbase and uint16 framing.
BASE_FIELD_BYTES: Final = 2048
BASE_PAYLOAD_BYTES: Final = 8192
MAX_TX_BYTES: Final = 60 * 1024
MAX_FRUIT_PAYLOAD_BYTES: Final = 64 * 1024
PUBLIC_KEY_EXPANSION: Final = ML_DSA_65_PUBLIC_KEY_BYTES - 32
SIGNATURE_EXPANSION: Final = ML_DSA_65_SIGNATURE_BYTES - 64


def witness_expansion(witness: bytes) -> int:
    """Count only fixed-size PKH or multisig slots, including inside hashlocks."""
    size = len(witness)
    if size < ML_DSA_65_SIGNATURE_BYTES:
        return 0
    if size != PKH_WITNESS_BYTES and size % ML_DSA_65_SIGNATURE_BYTES:
        preimage_len = int.from_bytes(witness[:2], "little")
        if preimage_len > HASHLOCK_MAX_PREIMAGE_BYTES:
            return 0
        size -= 2 + preimage_len
    if size == PKH_WITNESS_BYTES:
        return SIGNATURE_EXPANSION + PUBLIC_KEY_EXPANSION
    count, remainder = divmod(size, ML_DSA_65_SIGNATURE_BYTES)
    if remainder or not 1 <= count <= MULTISIG_MAX_KEYS:
        return 0
    return count * SIGNATURE_EXPANSION
