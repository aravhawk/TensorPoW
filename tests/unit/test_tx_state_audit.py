"""Audit tests for transactions, scripts, UTXO state, sync, addresses and the wallet."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import replace

import pytest

from tensorpow.crypto.address import (
    HRP,
    AddressDecodeError,
    _bech32m_encode,
    _convertbits,
    address_to_pubkey_hash,
    pubkey_to_address,
    validate_address,
)
from tensorpow.crypto.hash import derive_key, domain_hash, hash_bytes, keyed_hash
from tensorpow.crypto.signatures import (
    SIG_TYPE_LEGACY,
    SIG_TYPE_ML_DSA_65,
    sign,
    verify,
    verify_batch,
    verify_by_sig_type,
)
from tensorpow.state.sync import (
    UTXOReconciliationError,
    _diff_checksum,
    apply_utxo_diff,
    build_utxo_diff,
    request_utxo_diff,
)
from tensorpow.state.utxo import (
    EMPTY_UTXO_ROOT,
    MAX_SUPPLY_MATOMS,
    TEMPLATE_HASHLOCK,
    TEMPLATE_MULTISIG,
    TEMPLATE_PKH,
    UTXO,
    Outpoint,
    UTXOInclusionProof,
    UTXOSet,
)
from tensorpow.tx.script import (
    OP_CHECKLOCKHEIGHT,
    OP_CHECKLOCKTIME,
    OP_CHECKMULTISIG,
    OP_CHECKSIG,
    OP_DUP,
    OP_HASH256,
    OP_HASHLOCK,
    OP_PUSH,
    OP_VERIFY,
    SCRIPT_MAX_ELEMENT_BYTES,
    SCRIPT_MAX_OPS,
    SCRIPT_MAX_STACK_ITEMS,
    ScriptContext,
    ScriptError,
    encode_push,
    execute_script,
    verify_script,
    verify_template,
    verify_utxo_spend,
)
from tensorpow.tx.transaction import (
    FORMAT_EPOCH,
    MAX_TX_BYTES,
    TX_HEADER_BYTES,
    TX_WITNESS_MAX_BYTES,
    Input,
    Output,
    Transaction,
    TxDecodeError,
)
from tensorpow.wallet.wallet import (
    Wallet,
    WalletError,
    balance_for_address,
    utxo_from_json,
    utxo_to_json,
)

WALLET = Wallet.from_seed(bytes(range(32)))
OTHER = Wallet.from_seed(bytes(range(1, 33)))
THIRD = Wallet.from_seed(bytes(range(2, 34)))
MESSAGE = b"audit message"
CONTEXT = ScriptContext(message=MESSAGE)


def _tx(input_count: int = 1, witness: bytes = b"") -> Transaction:
    return Transaction(
        version=FORMAT_EPOCH,
        sig_type=SIG_TYPE_ML_DSA_65,
        locktime_ms=0,
        lockheight=0,
        inputs=tuple(
            Input(Outpoint(bytes([index + 1]) * 32, index), witness=witness)
            for index in range(input_count)
        ),
        outputs=(Output(7, TEMPLATE_PKH, payload=b"\x11" * 32),),
    )


def _utxo(tag: int, amount: int, wallet: Wallet = WALLET, **kwargs: int) -> UTXO:
    return UTXO(
        Outpoint(bytes([tag]) * 32, 0),
        amount,
        TEMPLATE_PKH,
        wallet.owner_pubkey_hash,
        **kwargs,
    )


# --------------------------------------------------------------------------- transactions


def test_transaction_round_trip_rejects_trailing_and_truncated_bytes() -> None:
    tx = _tx(input_count=2, witness=b"\xaa" * 5)
    encoded = tx.to_bytes()

    assert Transaction.from_bytes(encoded) == tx
    with pytest.raises(TxDecodeError):
        Transaction.from_bytes(encoded + b"\x00")
    for length in range(len(encoded)):
        with pytest.raises(TxDecodeError):
            Transaction.from_bytes(encoded[:length])


def test_transaction_decode_rejects_oversize_and_non_bytes() -> None:
    with pytest.raises(TxDecodeError):
        Transaction.from_bytes(bytes(MAX_TX_BYTES + 1))
    with pytest.raises(TxDecodeError):
        Transaction.from_bytes(bytearray(_tx().to_bytes()))  # type: ignore[arg-type]


@pytest.mark.parametrize("amount", [0, MAX_SUPPLY_MATOMS + 1, 2**64 - 1])
def test_transaction_decode_rejects_out_of_range_output_amount(amount: int) -> None:
    encoded = bytearray(
        Transaction.coinbase((Output(1, TEMPLATE_PKH, payload=bytes(32)),)).to_bytes()
    )
    amount_offset = TX_HEADER_BYTES + 2
    encoded[amount_offset : amount_offset + 8] = amount.to_bytes(8, "little")

    with pytest.raises(TxDecodeError):
        Transaction.from_bytes(bytes(encoded))


def test_transaction_decode_rejects_non_final_sequence_and_zero_outputs() -> None:
    encoded = bytearray(_tx().to_bytes())
    sequence_offset = TX_HEADER_BYTES + 36
    assert encoded[sequence_offset : sequence_offset + 4] == b"\xff" * 4
    encoded[sequence_offset : sequence_offset + 4] = bytes(4)
    with pytest.raises(TxDecodeError):
        Transaction.from_bytes(bytes(encoded))

    header_only = _tx(input_count=0).to_bytes()[:TX_HEADER_BYTES] + (0).to_bytes(2, "little")
    with pytest.raises(TxDecodeError):
        Transaction.from_bytes(header_only)


def test_output_amount_boundaries() -> None:
    assert Output(MAX_SUPPLY_MATOMS, TEMPLATE_PKH, payload=bytes(32)).amount_matoms == (
        MAX_SUPPLY_MATOMS
    )
    for bad in (0, -1, MAX_SUPPLY_MATOMS + 1):
        with pytest.raises(ValueError):
            Output(bad, TEMPLATE_PKH, payload=bytes(32))
    with pytest.raises(TypeError):
        Output(True, TEMPLATE_PKH, payload=bytes(32))


def test_output_template_payload_shapes() -> None:
    keys = (WALLET.public_key, OTHER.public_key)
    Output(1, TEMPLATE_MULTISIG, payload=bytes((2, 2)) + b"".join(keys))
    Output(1, TEMPLATE_HASHLOCK, payload=bytes(32) + bytes(32))
    bad_payloads = (
        (TEMPLATE_PKH, bytes(31)),
        (TEMPLATE_PKH, bytes(33)),
        (TEMPLATE_HASHLOCK, bytes(32)),
        (TEMPLATE_MULTISIG, bytes((0, 2)) + b"".join(keys)),
        (TEMPLATE_MULTISIG, bytes((3, 2)) + b"".join(keys)),
        (TEMPLATE_MULTISIG, bytes((1, 2)) + keys[0] + keys[0]),
        (TEMPLATE_MULTISIG, bytes((1, 16)) + b"".join(bytes([i]) * 1952 for i in range(16))),
        (TEMPLATE_MULTISIG, bytes((1, 2)) + keys[0]),
    )
    for template_id, payload in bad_payloads:
        with pytest.raises(ValueError):
            Output(1, template_id, payload=payload)
    with pytest.raises(ValueError):
        Output(1, 3, payload=bytes(32))


def test_transaction_size_and_witness_limits() -> None:
    largest = (520).to_bytes(2, "little") + bytes(TX_WITNESS_MAX_BYTES - 2)
    Input(Outpoint(bytes(32), 0), witness=largest)
    with pytest.raises(ValueError):
        Input(Outpoint(bytes(32), 0), witness=bytes(2049))
    with pytest.raises(ValueError):
        Input(Outpoint(bytes(32), 0), witness=bytes(TX_WITNESS_MAX_BYTES + 1))
    with pytest.raises(ValueError):
        _tx(input_count=4, witness=largest)


def test_tx_id_ignores_witnesses_and_wtx_id_commits_to_them() -> None:
    bare = _tx(input_count=2)
    signed = _tx(input_count=2, witness=b"\x01" * 96)

    assert signed.tx_id() == bare.tx_id()
    assert signed.wtx_id() != bare.wtx_id()
    assert signed.without_witnesses() == bare
    assert signed.tx_id() != signed.wtx_id()


def test_sighash_commits_to_index_amounts_and_not_witnesses() -> None:
    bare = _tx(input_count=2)
    signed = _tx(input_count=2, witness=b"\x01" * 96)

    assert bare.sighash(0, (5, 6)) == signed.sighash(0, (5, 6))
    assert bare.sighash(0, (5, 6)) != bare.sighash(1, (5, 6))
    assert bare.sighash(0, (5, 6)) != bare.sighash(0, (6, 5))
    assert bare.sighash(0, (5, 6)) != bare.tx_id()
    with pytest.raises(IndexError):
        bare.sighash(2, (5, 6))
    with pytest.raises(ValueError):
        bare.sighash(0, (5,))
    with pytest.raises(ValueError):
        bare.sighash(0, (5, -1))


# --------------------------------------------------------------------------- scripts


@pytest.mark.parametrize(
    "opcode",
    [
        OP_DUP,
        OP_HASH256,
        OP_CHECKSIG,
        OP_CHECKMULTISIG,
        OP_HASHLOCK,
        OP_CHECKLOCKTIME,
        OP_CHECKLOCKHEIGHT,
        OP_VERIFY,
    ],
)
def test_every_opcode_reports_stack_underflow(opcode: int) -> None:
    with pytest.raises(ScriptError):
        execute_script(bytes((opcode,)), CONTEXT)
    assert verify_script(bytes((opcode,)), CONTEXT) is False


def test_checksig_with_one_stack_item_underflows() -> None:
    with pytest.raises(ScriptError):
        execute_script(encode_push(WALLET.public_key) + bytes((OP_CHECKSIG,)), CONTEXT)


def test_script_op_count_boundary() -> None:
    at_limit = bytes((OP_DUP,)) * SCRIPT_MAX_OPS
    stack = execute_script(at_limit, CONTEXT, initial_stack=(b"\x01",))
    assert len(stack) == SCRIPT_MAX_OPS + 1

    with pytest.raises(ScriptError):
        execute_script(at_limit + bytes((OP_DUP,)), CONTEXT, initial_stack=(b"\x01",))


def test_script_stack_item_limit() -> None:
    full = (b"\x01",) * SCRIPT_MAX_STACK_ITEMS
    assert len(execute_script(b"", CONTEXT, initial_stack=full)) == SCRIPT_MAX_STACK_ITEMS
    with pytest.raises(ScriptError):
        execute_script(bytes((OP_DUP,)), CONTEXT, initial_stack=full)
    with pytest.raises(ScriptError):
        execute_script(b"", CONTEXT, initial_stack=(*full, b"\x01"))


def test_push_encoding_limits_and_truncation() -> None:
    largest = bytes(SCRIPT_MAX_ELEMENT_BYTES)
    assert execute_script(encode_push(largest), CONTEXT) == (largest,)
    with pytest.raises(ScriptError):
        encode_push(bytes(SCRIPT_MAX_ELEMENT_BYTES + 1))

    oversize = bytes((OP_PUSH,)) + (SCRIPT_MAX_ELEMENT_BYTES + 1).to_bytes(2, "little") + bytes(600)
    for script in (bytes((OP_PUSH,)), bytes((OP_PUSH, 1)), bytes((OP_PUSH, 5, 0, 1)), oversize):
        with pytest.raises(ScriptError):
            execute_script(script, CONTEXT)


def test_verify_script_requires_canonical_truthy_top() -> None:
    assert verify_script(encode_push(b"\x01"), CONTEXT) is True
    assert verify_script(b"", CONTEXT) is False
    assert verify_script(encode_push(b""), CONTEXT) is False
    assert verify_script(encode_push(b"\x00"), CONTEXT) is False
    assert verify_script(encode_push(b"\x02"), CONTEXT) is False
    assert verify_script(encode_push(b"\x01\x00"), CONTEXT) is False
    assert verify_script(bytes((0xFF,)), CONTEXT) is False


def test_script_lock_opcodes_boundaries() -> None:
    lock = encode_push((100).to_bytes(8, "little"))
    time_script = lock + bytes((OP_CHECKLOCKTIME,))
    height_script = lock + bytes((OP_CHECKLOCKHEIGHT,))

    assert not verify_script(time_script, ScriptContext(MESSAGE, current_time_ms=99))
    assert verify_script(time_script, ScriptContext(MESSAGE, current_time_ms=100))
    assert not verify_script(height_script, ScriptContext(MESSAGE, current_height=99))
    assert verify_script(height_script, ScriptContext(MESSAGE, current_height=100))
    assert verify_script(encode_push(bytes(8)) + bytes((OP_CHECKLOCKTIME,)), CONTEXT)
    with pytest.raises(ScriptError):
        execute_script(encode_push(bytes(7)) + bytes((OP_CHECKLOCKTIME,)), CONTEXT)


def test_pkh_template_signature_message_and_witness_length() -> None:
    witness = sign(MESSAGE, WALLET.private_key) + WALLET.public_key
    payload = WALLET.owner_pubkey_hash

    assert verify_template(TEMPLATE_PKH, payload, witness, MESSAGE)
    assert not verify_template(TEMPLATE_PKH, payload, witness, MESSAGE + b"!")
    assert not verify_template(TEMPLATE_PKH, payload, witness + b"\x00", MESSAGE)
    assert not verify_template(TEMPLATE_PKH, payload, witness[:-1], MESSAGE)
    assert not verify_template(TEMPLATE_PKH, OTHER.owner_pubkey_hash, witness, MESSAGE)
    foreign = sign(MESSAGE, OTHER.private_key) + OTHER.public_key
    assert not verify_template(TEMPLATE_PKH, payload, foreign, MESSAGE)


def test_template_locks_are_inclusive_at_maturity() -> None:
    witness = sign(MESSAGE, WALLET.private_key) + WALLET.public_key
    utxo = _utxo(1, 5, locktime_ms=1_000, lockheight=10)

    assert not verify_utxo_spend(utxo, witness, MESSAGE, current_time_ms=999, current_height=10)
    assert not verify_utxo_spend(utxo, witness, MESSAGE, current_time_ms=1_000, current_height=9)
    assert verify_utxo_spend(utxo, witness, MESSAGE, current_time_ms=1_000, current_height=10)
    with pytest.raises(TypeError):
        verify_utxo_spend(object(), witness, MESSAGE)  # type: ignore[arg-type]


def test_multisig_template_requires_ordered_distinct_signers() -> None:
    wallets = (WALLET, OTHER, THIRD)
    payload = bytes((2, 3)) + b"".join(wallet.public_key for wallet in wallets)
    sigs = [sign(MESSAGE, wallet.private_key) for wallet in wallets]

    assert verify_template(TEMPLATE_MULTISIG, payload, sigs[0] + sigs[1], MESSAGE)
    assert verify_template(TEMPLATE_MULTISIG, payload, sigs[0] + sigs[2], MESSAGE)
    assert verify_template(TEMPLATE_MULTISIG, payload, sigs[1] + sigs[2], MESSAGE)
    assert not verify_template(TEMPLATE_MULTISIG, payload, sigs[2] + sigs[0], MESSAGE)
    assert not verify_template(TEMPLATE_MULTISIG, payload, sigs[0] + sigs[0], MESSAGE)
    assert not verify_template(TEMPLATE_MULTISIG, payload, sigs[0], MESSAGE)
    assert not verify_template(TEMPLATE_MULTISIG, payload, b"".join(sigs), MESSAGE)
    assert not verify_template(TEMPLATE_MULTISIG, payload, sigs[0] + sigs[1], b"other")


def test_hashlock_template_preimage_and_inner_witness() -> None:
    preimage = b"open sesame"
    payload = hash_bytes(preimage) + WALLET.owner_pubkey_hash
    inner = sign(MESSAGE, WALLET.private_key) + WALLET.public_key

    def witness(candidate: bytes, declared_len: int | None = None) -> bytes:
        length = len(candidate) if declared_len is None else declared_len
        return length.to_bytes(2, "little") + candidate + inner

    assert verify_template(TEMPLATE_HASHLOCK, payload, witness(preimage), MESSAGE)
    assert not verify_template(TEMPLATE_HASHLOCK, payload, witness(b"wrong"), MESSAGE)
    assert not verify_template(TEMPLATE_HASHLOCK, payload, witness(preimage, 0xFFFF), MESSAGE)
    assert not verify_template(TEMPLATE_HASHLOCK, payload, b"\x00", MESSAGE)
    assert not verify_template(TEMPLATE_HASHLOCK, payload, witness(preimage)[:-1], MESSAGE)
    assert not verify_template(TEMPLATE_HASHLOCK, payload, inner, MESSAGE)
    assert not verify_template(TEMPLATE_HASHLOCK, payload[:32], witness(preimage), MESSAGE)


# --------------------------------------------------------------------------- UTXO set


def test_utxo_add_remove_restores_root_and_indexes() -> None:
    base = UTXOSet([_utxo(1, 5), _utxo(2, 6, OTHER)])
    root = base.merkle_root()
    extra = _utxo(3, 7, THIRD)

    base.add(extra)
    assert base.merkle_root() != root
    assert base.by_owner(THIRD.owner_pubkey_hash) == (extra,)
    assert base.remove(extra.outpoint) == extra

    assert base.merkle_root() == root
    assert len(base) == 2
    assert extra.outpoint not in base
    assert base.by_owner(THIRD.owner_pubkey_hash) == ()
    with pytest.raises(KeyError):
        base.remove(extra.outpoint)
    with pytest.raises(KeyError):
        base.add(_utxo(1, 9))


def test_utxo_root_is_order_independent_and_copy_is_isolated() -> None:
    utxos = [_utxo(1, 5), _utxo(2, 6), _utxo(3, 7)]
    forward = UTXOSet(utxos)
    backward = UTXOSet(reversed(utxos))
    assert forward.merkle_root() == backward.merkle_root()
    assert UTXOSet().merkle_root() == EMPTY_UTXO_ROOT

    clone = forward.copy()
    clone.remove(utxos[0].outpoint)
    assert utxos[0].outpoint in forward
    assert forward.merkle_root() == backward.merkle_root()
    assert clone.merkle_root() == UTXOSet(utxos[1:]).merkle_root()
    assert forward.by_owner(WALLET.owner_pubkey_hash) == tuple(utxos)


def test_utxo_inclusion_proof_binds_value_outpoint_and_root() -> None:
    utxos = [_utxo(1, 5), _utxo(2, 6)]
    utxo_set = UTXOSet(utxos)
    root = utxo_set.merkle_root()
    proof = utxo_set.inclusion_proof(utxos[0].outpoint)

    assert UTXOSet.verify_proof(utxos[0].outpoint, proof, root)
    assert not UTXOSet.verify_proof(utxos[1].outpoint, proof, root)
    assert not UTXOSet.verify_proof(utxos[0].outpoint, proof, EMPTY_UTXO_ROOT)
    forged = UTXOInclusionProof(
        outpoint=proof.outpoint,
        utxo=replace(proof.utxo, amount_matoms=MAX_SUPPLY_MATOMS),
        siblings=proof.siblings,
    )
    assert not UTXOSet.verify_proof(utxos[0].outpoint, forged, root)
    with pytest.raises(KeyError):
        utxo_set.inclusion_proof(_utxo(9, 1).outpoint)


def test_utxo_non_inclusion_proof_is_invalidated_by_insertion() -> None:
    absent = _utxo(9, 1)
    empty = UTXOSet()
    empty_proof = empty.non_inclusion_proof(absent.outpoint)
    assert empty_proof.empty_depth == 0
    assert UTXOSet.verify_proof(absent.outpoint, empty_proof, EMPTY_UTXO_ROOT)

    utxo_set = UTXOSet([_utxo(1, 5), _utxo(2, 6), _utxo(3, 7)])
    proof = utxo_set.non_inclusion_proof(absent.outpoint)
    assert UTXOSet.verify_proof(absent.outpoint, proof, utxo_set.merkle_root())

    utxo_set.add(absent)
    assert not UTXOSet.verify_proof(absent.outpoint, proof, utxo_set.merkle_root())
    assert not UTXOSet.verify_proof(absent.outpoint, empty_proof, utxo_set.merkle_root())
    with pytest.raises(KeyError):
        utxo_set.non_inclusion_proof(absent.outpoint)


def test_utxo_bytes_round_trip_and_strict_length() -> None:
    utxo = UTXO(
        Outpoint(b"\x05" * 32, 0xFFFFFFFF),
        MAX_SUPPLY_MATOMS,
        TEMPLATE_HASHLOCK,
        bytes(32),
        locktime_ms=2**64 - 1,
        lockheight=3,
        payload=b"\x07" * 64,
    )
    encoded = utxo.to_bytes()

    assert UTXO.from_bytes(encoded, expected_outpoint_key=utxo.outpoint_key()) == utxo
    with pytest.raises(ValueError):
        UTXO.from_bytes(encoded + b"\x00")
    with pytest.raises(ValueError):
        UTXO.from_bytes(encoded[:-1])
    with pytest.raises(ValueError):
        UTXO.from_bytes(encoded, expected_outpoint_key=bytes(32))
    with pytest.raises(ValueError):
        Outpoint(bytes(32), 2**32)
    with pytest.raises(ValueError):
        Outpoint.from_bytes(bytes(35))


# --------------------------------------------------------------------------- UTXO sync


def _reseal(payload: bytes | bytearray) -> bytes:
    return bytes(payload) + _diff_checksum(bytes(payload))


def test_utxo_diff_round_trip_with_removals_and_additions() -> None:
    shared, removed, added = _utxo(1, 5), _utxo(2, 6), _utxo(3, 7, OTHER)
    local = UTXOSet([shared, removed])
    target = UTXOSet([shared, added])
    diff = build_utxo_diff(local, target)

    result = apply_utxo_diff(local, diff, trusted_target_root=target.merkle_root())

    assert result.utxos() == target.utxos()
    assert local.utxos() == UTXOSet([shared, removed]).utxos()
    with pytest.raises(UTXOReconciliationError):
        apply_utxo_diff(local, diff, trusted_target_root=local.merkle_root())
    with pytest.raises(UTXOReconciliationError):
        apply_utxo_diff(target, diff, trusted_target_root=target.merkle_root())
    with pytest.raises(UTXOReconciliationError):
        build_utxo_diff(local, target, max_entries=1)


def test_utxo_diff_rejects_corruption_trailing_bytes_and_tampered_records() -> None:
    removed, added = _utxo(2, 6), _utxo(3, 7, OTHER)
    local, target = UTXOSet([removed]), UTXOSet([added])
    diff = build_utxo_diff(local, target)
    root = target.merkle_root()

    flipped = bytearray(diff)
    flipped[-1] ^= 1
    with pytest.raises(UTXOReconciliationError):
        apply_utxo_diff(local, bytes(flipped), trusted_target_root=root)
    with pytest.raises(UTXOReconciliationError):
        apply_utxo_diff(local, _reseal(diff[:-32] + b"\x00"), trusted_target_root=root)
    with pytest.raises(UTXOReconciliationError):
        apply_utxo_diff(local, diff[:40], trusted_target_root=root)

    tampered = bytearray(diff[:-32])
    value_hash_offset = bytes(tampered).index(removed.outpoint.to_bytes()) + 36
    tampered[value_hash_offset] ^= 1
    with pytest.raises(UTXOReconciliationError):
        apply_utxo_diff(local, _reseal(tampered), trusted_target_root=root)


def test_utxo_diff_malformed_addition_raises_reconciliation_error() -> None:
    added = _utxo(3, 7)
    target = UTXOSet([added])
    diff = build_utxo_diff(UTXOSet(), target)
    payload = bytearray(diff[:-32])
    amount_offset = bytes(payload).index(added.to_bytes()) + 36
    payload[amount_offset : amount_offset + 8] = bytes(8)

    with pytest.raises(UTXOReconciliationError):
        apply_utxo_diff(UTXOSet(), _reseal(payload), trusted_target_root=target.merkle_root())


def test_request_utxo_diff_checks_base_and_trusted_roots() -> None:
    local, target = UTXOSet([_utxo(1, 5)]), UTXOSet([_utxo(3, 7)])
    diff = build_utxo_diff(local, target)

    class Peer:
        def build_utxo_diff(self, local_root: bytes) -> bytes:
            return diff

    assert (
        request_utxo_diff(local.merkle_root(), Peer(), trusted_target_root=target.merkle_root())
        == diff
    )
    with pytest.raises(UTXOReconciliationError):
        request_utxo_diff(EMPTY_UTXO_ROOT, Peer(), trusted_target_root=target.merkle_root())
    with pytest.raises(UTXOReconciliationError):
        request_utxo_diff(local.merkle_root(), Peer(), trusted_target_root=EMPTY_UTXO_ROOT)
    with pytest.raises(TypeError):
        request_utxo_diff(
            local.merkle_root(),
            object(),  # type: ignore[arg-type]
            trusted_target_root=target.merkle_root(),
        )


# --------------------------------------------------------------------------- addresses


def test_address_decode_error_survives_generator_context_managers() -> None:
    @contextlib.contextmanager
    def passthrough() -> Iterator[None]:
        yield

    with pytest.raises(AddressDecodeError, match="separator"), passthrough():
        address_to_pubkey_hash("tsc")


def test_address_single_character_substitutions_are_rejected_and_located() -> None:
    address = WALLET.address
    assert address_to_pubkey_hash(address) == WALLET.owner_pubkey_hash
    for position in (4, 5, 20, 40, len(address) - 6, len(address) - 1):
        replacement = "q" if address[position] != "q" else "p"
        mutated = address[:position] + replacement + address[position + 1 :]
        assert not validate_address(mutated)
        with pytest.raises(AddressDecodeError) as exc_info:
            address_to_pubkey_hash(mutated)
        assert exc_info.value.error_position == position


def test_address_rejects_malformed_inputs() -> None:
    address = WALLET.address
    for bad in ("", "tsc1", address[:-1], address + "q", address.upper(), "x" * 91, " " + address):
        assert not validate_address(bad)
    assert not validate_address(None)  # type: ignore[arg-type]
    assert not validate_address(address.encode())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pubkey_to_address(bytes(31))
    with pytest.raises(TypeError):
        pubkey_to_address("00" * 32)  # type: ignore[arg-type]


def test_address_rejects_wrong_payload_length_and_non_canonical_padding() -> None:
    short = _bech32m_encode(HRP, _convertbits(bytes(31), 8, 5, pad=True))
    with pytest.raises(AddressDecodeError):
        address_to_pubkey_hash(short)

    groups = _convertbits(WALLET.owner_pubkey_hash, 8, 5, pad=True)
    assert groups[-1] & 1 == 0
    groups[-1] |= 1
    with pytest.raises(AddressDecodeError, match="padding"):
        address_to_pubkey_hash(_bech32m_encode(HRP, groups))

    other_hrp = _bech32m_encode("tsx", _convertbits(WALLET.owner_pubkey_hash, 8, 5, pad=True))
    with pytest.raises(AddressDecodeError, match="HRP"):
        address_to_pubkey_hash(other_hrp)


# --------------------------------------------------------------------------- hashing and signatures


def test_hash_helpers_domain_separation_and_argument_checks() -> None:
    assert domain_hash(0x20, b"x") != domain_hash(0x21, b"x")
    assert domain_hash(0x20, b"x") == hash_bytes(b"\x20x")
    assert keyed_hash(bytes(32), b"x") != keyed_hash(b"\x01" * 32, b"x")
    assert derive_key("a", b"x") != derive_key("b", b"x")
    with pytest.raises(ValueError):
        domain_hash(256, b"x")
    with pytest.raises(ValueError):
        domain_hash(-1, b"x")
    with pytest.raises(ValueError):
        keyed_hash(bytes(31), b"x")
    with pytest.raises(ValueError):
        derive_key("", b"x")
    with pytest.raises(TypeError):
        hash_bytes("x")  # type: ignore[arg-type]


def test_noncanonical_hints_and_legacy_keys_are_rejected() -> None:
    signature = sign(MESSAGE, WALLET.private_key)
    assert verify(MESSAGE, signature, WALLET.public_key)

    malleated = signature[:-1] + b"\xff"  # invalid cumulative hint count
    assert not verify(MESSAGE, malleated, WALLET.public_key)
    assert not verify(MESSAGE, signature[:-1], WALLET.public_key)
    assert not verify(MESSAGE, signature, bytes(31))
    assert not verify(MESSAGE, signature, OTHER.public_key)
    identity = b"\x01" + bytes(31)
    assert not verify(MESSAGE, bytes(32) + bytes(32), identity)
    assert not verify(MESSAGE, identity + bytes(32), identity)


def test_signature_batch_and_dispatch() -> None:
    good = (MESSAGE, sign(MESSAGE, WALLET.private_key), WALLET.public_key)
    bad = (b"other", good[1], WALLET.public_key)

    assert verify_batch([]) is True
    assert verify_batch([good, good]) is True
    assert verify_batch([good, bad]) is False
    assert verify_by_sig_type(SIG_TYPE_ML_DSA_65, *good) is True
    assert verify_by_sig_type(SIG_TYPE_LEGACY, *good) is False
    with pytest.raises(TypeError):
        verify_by_sig_type(False, *good)
    with pytest.raises(TypeError):
        verify_batch((good,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sign(MESSAGE, bytes(31))


# --------------------------------------------------------------------------- wallet


def test_wallet_spend_balances_inputs_outputs_and_fee() -> None:
    utxos = [_utxo(2, 7), _utxo(1, 5), _utxo(3, 100, OTHER)]

    tx = WALLET.create_signed_transaction(
        utxos=utxos, recipient_address=OTHER.address, amount_matoms=8, fee_matoms=1
    )

    assert [input_.previous_outpoint for input_ in tx.inputs] == [
        utxos[1].outpoint,
        utxos[0].outpoint,
    ]
    assert [output.amount_matoms for output in tx.outputs] == [8, 3]
    assert tx.outputs[0].payload == OTHER.owner_pubkey_hash
    assert tx.outputs[1].payload == WALLET.owner_pubkey_hash
    assert 5 + 7 - sum(output.amount_matoms for output in tx.outputs) == 1
    assert Transaction.from_bytes(tx.to_bytes()) == tx

    spent = (utxos[1], utxos[0])
    for index, (input_, utxo) in enumerate(zip(tx.inputs, spent, strict=True)):
        assert verify_utxo_spend(utxo, input_.witness, tx.sighash(index, (5, 7)))
        assert not verify_utxo_spend(utxo, input_.witness, tx.sighash(index, (5, 8)))


def test_wallet_exact_spend_has_no_change_and_insufficient_funds_fail() -> None:
    utxos = [_utxo(1, 5), _utxo(2, 7)]

    exact = WALLET.create_signed_transaction(
        utxos=utxos, recipient_address=OTHER.address, amount_matoms=11, fee_matoms=1
    )
    assert [output.amount_matoms for output in exact.outputs] == [11]
    assert len(exact.inputs) == 2

    with pytest.raises(WalletError, match="insufficient"):
        WALLET.create_signed_transaction(
            utxos=utxos, recipient_address=OTHER.address, amount_matoms=12, fee_matoms=1
        )
    with pytest.raises(WalletError):
        WALLET.create_signed_transaction(
            utxos=utxos, recipient_address=OTHER.address, amount_matoms=0
        )
    with pytest.raises(WalletError):
        WALLET.create_signed_transaction(
            utxos=utxos, recipient_address=OTHER.address, amount_matoms=MAX_SUPPLY_MATOMS + 1
        )
    with pytest.raises(WalletError):
        WALLET.create_signed_transaction(
            utxos=utxos, recipient_address=OTHER.address[:-1], amount_matoms=1
        )


def test_wallet_rejects_duplicate_outpoints_instead_of_double_counting() -> None:
    utxo = _utxo(1, 5)

    with pytest.raises(WalletError, match="duplicate"):
        WALLET.create_signed_transaction(
            utxos=[utxo, utxo], recipient_address=OTHER.address, amount_matoms=8, fee_matoms=1
        )
    with pytest.raises(WalletError, match="duplicate"):
        WALLET.balance_matoms([utxo, utxo])
    with pytest.raises(WalletError, match="duplicate"):
        balance_for_address([utxo, replace(utxo, amount_matoms=9)], WALLET.address)
    assert WALLET.balance_matoms([utxo]) == 5
    assert balance_for_address([utxo, _utxo(2, 6)], WALLET.address) == 11


def test_wallet_skips_immature_utxos_until_lock_boundary() -> None:
    locked = _utxo(1, 5, lockheight=10, locktime_ms=1_000)

    assert WALLET.balance_matoms([locked], current_height=9, current_time_ms=1_000) == 0
    assert WALLET.balance_matoms([locked], current_height=10, current_time_ms=999) == 0
    assert WALLET.balance_matoms([locked], current_height=10, current_time_ms=1_000) == 5
    with pytest.raises(WalletError, match="insufficient"):
        WALLET.create_signed_transaction(
            utxos=[locked], recipient_address=OTHER.address, amount_matoms=5, current_height=9
        )


def test_wallet_sign_transaction_requires_matching_spent_utxos() -> None:
    first, second = _utxo(1, 5), _utxo(2, 7)
    unsigned = Transaction(
        version=FORMAT_EPOCH,
        sig_type=SIG_TYPE_ML_DSA_65,
        locktime_ms=0,
        lockheight=0,
        inputs=(Input(first.outpoint), Input(second.outpoint)),
        outputs=(Output(12, TEMPLATE_PKH, payload=OTHER.owner_pubkey_hash),),
    )

    assert WALLET.sign_transaction(unsigned, [first, second]).tx_id() == unsigned.tx_id()
    with pytest.raises(WalletError):
        WALLET.sign_transaction(unsigned, [second, first])
    with pytest.raises(WalletError):
        WALLET.sign_transaction(unsigned, [first])
    with pytest.raises(WalletError):
        WALLET.sign_transaction(Transaction.coinbase(unsigned.outputs), [])


def test_wallet_utxo_json_round_trip_and_validation() -> None:
    utxo = _utxo(1, 5, lockheight=3)
    encoded = utxo_to_json(utxo)

    assert utxo_from_json(encoded) == utxo
    with pytest.raises(WalletError):
        utxo_from_json({**encoded, "amount_matoms": -1})
    with pytest.raises(WalletError):
        utxo_from_json({**encoded, "amount_matoms": True})
    with pytest.raises(WalletError):
        utxo_from_json({**encoded, "output_index": 2**32})
    with pytest.raises(WalletError):
        utxo_from_json({**encoded, "tx_id": "zz"})
