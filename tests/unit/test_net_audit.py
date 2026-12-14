"""Audit tests for the pure-logic networking modules (boundaries and error paths)."""

from __future__ import annotations

from dataclasses import replace

import pytest

import tensorpow.net.erlay as erlay
import tensorpow.net.graphene as graphene
from tensorpow.chain.blocks import Fruit, tx_merkle_root, wtx_id
from tensorpow.chain.headers import FruitHeader
from tensorpow.crypto.hash import hash_bytes
from tensorpow.crypto.signatures import SIG_TYPE_ED25519, SIG_TYPE_ED25519_BIT, sign
from tensorpow.mempool import ROOT_SHARD_ID, Mempool
from tensorpow.net.admission import (
    REASON_PEER_BANNED,
    REASON_PEER_RATE_LIMITED,
    AdmissionConfig,
    PeerAdmission,
)
from tensorpow.net.das import (
    DAS_CELL_BYTES,
    DAS_SAMPLES_PER_FRUIT,
    create_sample_proof,
    decode_sample_request,
    decode_sample_response,
    encode_sample_request,
    encode_sample_response,
    is_available,
    select_sample_requests,
    verify_sample,
)
from tensorpow.net.das import encode_payload as das_encode_payload
from tensorpow.net.erlay import ErlaySketch, ErlaySketchError
from tensorpow.net.graphene import announce_fruit, reconstruct_fruit
from tensorpow.net.turbine import (
    TURBINE_DATA_SHARDS,
    TURBINE_PARITY_SHARDS,
    TurbineChunk,
    TurbinePeer,
    decode_payload,
    derive_relay_tree,
    encode_payload,
    select_dropout_peers,
)
from tensorpow.pow.challenge import FORMAT_EPOCH
from tensorpow.state.utxo import TEMPLATE_PKH, UTXO, Outpoint, UTXOSet
from tensorpow.tx.script import pubkey_hash
from tensorpow.tx.transaction import Input, Output, Transaction

PUB1 = bytes.fromhex("343010a1aba8774dd1e6f4f0c3349bae6824908a1e64cd638dc2ed1bc625af1d")
PRIV1 = bytes.fromhex("cd4f7f79a2b8168f5cbeccb55d415492fd3504e52ed4fe7b02ea404fede9a40b")
PKH1 = pubkey_hash(PUB1)
SEED = bytes.fromhex("5a" * 32)
TOTAL_SHARDS = TURBINE_DATA_SHARDS + TURBINE_PARITY_SHARDS


# --------------------------------------------------------------------------- graphene


def test_graphene_reconstruct_returns_none_when_mempool_candidates_collide_on_iblt_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two mempool txs sharing an 8-byte IBLT key must fall back, not raise."""

    txs = tuple(_relay_tx(seed) for seed in range(5))
    fruit = _fruit(tuple(tx.to_bytes() for tx in txs))
    mempool = _mempool(txs)
    sketch = announce_fruit(fruit)
    assert reconstruct_fruit(sketch, mempool) == fruit

    first, second = (wtx_id(tx.to_bytes()) for tx in txs[:2])
    real_iblt_key = graphene._iblt_key

    def colliding_iblt_key(transaction_id: bytes) -> bytes:
        return real_iblt_key(first if transaction_id == second else transaction_id)

    monkeypatch.setattr(graphene, "_iblt_key", colliding_iblt_key)

    assert reconstruct_fruit(sketch, mempool) is None


def test_graphene_single_transaction_fruit_round_trips() -> None:
    txs = (_relay_tx(7),)
    fruit = _fruit(tuple(tx.to_bytes() for tx in txs))

    assert reconstruct_fruit(announce_fruit(fruit), _mempool(txs)) == fruit


def test_graphene_rejects_every_truncation_and_wrong_length_fields() -> None:
    txs = tuple(_relay_tx(seed) for seed in range(3))
    fruit = _fruit(tuple(tx.to_bytes() for tx in txs))
    mempool = _mempool(txs)
    sketch = announce_fruit(fruit)

    for cut in range(len(sketch)):
        assert reconstruct_fruit(sketch[:cut], mempool) is None

    wrong_uncompressed = bytearray(sketch)
    wrong_uncompressed[2:6] = (len(fruit.serialize()) + 1).to_bytes(4, "little")
    assert reconstruct_fruit(bytes(wrong_uncompressed), mempool) is None

    huge_body_len = bytearray(sketch)
    huge_body_len[6:10] = (0xFFFFFFFF).to_bytes(4, "little")
    assert reconstruct_fruit(bytes(huge_body_len), mempool) is None

    assert reconstruct_fruit(bytearray(sketch), mempool) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- turbine


@pytest.mark.parametrize("payload_length", [0, 1, 15, 16, 17, 255, 1000])
def test_turbine_recovers_from_exactly_the_minimum_chunk_count(payload_length: int) -> None:
    payload = bytes((index * 7 + 3) % 256 for index in range(payload_length))
    chunks = encode_payload(payload)
    assert len(chunks) == TOTAL_SHARDS

    data_only = chunks[:TURBINE_DATA_SHARDS]
    parity_heavy = chunks[TURBINE_PARITY_SHARDS:]
    interleaved = tuple(chunk for chunk in chunks if chunk.index % 3 != 0)

    assert len(interleaved) == TURBINE_DATA_SHARDS
    for quorum in (data_only, parity_heavy, interleaved, tuple(reversed(parity_heavy))):
        assert len(quorum) == TURBINE_DATA_SHARDS
        assert decode_payload(quorum) == payload


def test_turbine_rejects_one_chunk_below_quorum_and_duplicates() -> None:
    chunks = encode_payload(b"turbine quorum boundary" * 9)

    with pytest.raises(ValueError, match="not enough chunks"):
        decode_payload(chunks[: TURBINE_DATA_SHARDS - 1])
    with pytest.raises(ValueError, match="duplicate chunk index"):
        decode_payload((*chunks[:TURBINE_DATA_SHARDS], chunks[0]))
    with pytest.raises(ValueError, match="must not be empty"):
        decode_payload(())


@pytest.mark.parametrize("corrupt_index", [0, TURBINE_DATA_SHARDS - 1, TOTAL_SHARDS - 1])
def test_turbine_never_returns_a_payload_for_a_corrupted_chunk(corrupt_index: int) -> None:
    payload = bytes(range(200))
    chunks = list(encode_payload(payload))
    original = chunks[corrupt_index]
    chunks[corrupt_index] = replace(
        original,
        data=bytes((original.data[0] ^ 0x01,)) + original.data[1:],
    )

    with pytest.raises(ValueError):
        decode_payload(chunks)


def test_turbine_rejects_nonzero_padding_and_inconsistent_metadata() -> None:
    payload = b"\x01" * 17
    chunks = encode_payload(payload)
    shard_size = len(chunks[0].data)
    assert shard_size == 2

    forged_payload = payload + b"\xff" * (shard_size * TURBINE_DATA_SHARDS - len(payload))
    forged = tuple(
        replace(chunk, payload_length=len(payload)) for chunk in encode_payload(forged_payload)
    )
    with pytest.raises(ValueError):
        decode_payload(forged)

    with pytest.raises(ValueError, match="inconsistent payload length"):
        decode_payload((*chunks[:-1], replace(chunks[-1], payload_length=18)))
    with pytest.raises(ValueError, match="chunk index outside shard set"):
        replace(chunks[0], index=TOTAL_SHARDS)
    with pytest.raises(ValueError, match="does not match payload"):
        TurbineChunk(
            index=0,
            data_shard_count=TURBINE_DATA_SHARDS,
            parity_shard_count=TURBINE_PARITY_SHARDS,
            payload_length=17,
            data=b"\x00",
        )


def test_turbine_relay_tree_reaches_every_peer_exactly_once() -> None:
    peers = tuple(
        TurbinePeer(
            peer_id=index.to_bytes(2, "big"),
            latency_ms=1 + index % 7,
            bandwidth_bytes_per_ms=1 + (index * 37) % 9000,
        )
        for index in range(1, 64)
    )

    tree = derive_relay_tree(SEED, peers, max_fanout=3)
    children = [child for assignment in tree.assignments for child in assignment.child_peer_ids]

    assert sorted([tree.root_peer_id, *children]) == sorted(peer.peer_id for peer in peers)
    assert all(len(assignment.child_peer_ids) <= 3 for assignment in tree.assignments)
    assert derive_relay_tree(SEED, tuple(reversed(peers)), max_fanout=3) == tree

    lone = derive_relay_tree(SEED, peers[:1])
    assert lone.root_peer_id == peers[0].peer_id
    assert lone.assignments == ()


def test_turbine_dropout_selection_boundaries() -> None:
    peers = tuple(
        TurbinePeer(peer_id=bytes((index,)), latency_ms=5, bandwidth_bytes_per_ms=100)
        for index in range(1, 11)
    )
    protected = (peers[0].peer_id, peers[1].peer_id)

    assert select_dropout_peers(SEED, peers, 0) == ()
    assert set(select_dropout_peers(SEED, peers, 100)) == {peer.peer_id for peer in peers}
    dropped = select_dropout_peers(SEED, peers, 100, protected_peer_ids=protected)
    assert len(dropped) == 8
    assert not set(dropped) & set(protected)
    assert len(select_dropout_peers(SEED, peers, 39)) == 3
    with pytest.raises(ValueError):
        select_dropout_peers(SEED, peers, 101)


# ------------------------------------------------------------------------------ erlay


def test_erlay_wire_round_trip_and_strict_length_checks() -> None:
    sketch = ErlaySketch.from_short_ids(ROOT_SHARD_ID, (3, 99, 2**63 + 5), capacity=4)
    wire = sketch.to_bytes()

    assert ErlaySketch.from_bytes(wire) == sketch
    with pytest.raises(ErlaySketchError):
        ErlaySketch.from_bytes(wire + b"\x00")
    for cut in range(len(wire)):
        with pytest.raises(ErlaySketchError):
            ErlaySketch.from_bytes(wire[:cut])


def test_erlay_decodes_empty_single_and_full_capacity_differences() -> None:
    capacity = 4
    common = (11, 22, 33)

    def sketch(short_ids: tuple[int, ...]) -> ErlaySketch:
        return ErlaySketch.from_short_ids(ROOT_SHARD_ID, short_ids, capacity=capacity)

    assert sketch(common).difference(sketch(common)).decode_short_ids() == ()
    assert sketch(common).difference(sketch((*common, 44))).decode_short_ids() == (44,)
    assert sketch(()).difference(sketch((2**64 - 1,))).decode_short_ids() == (2**64 - 1,)
    full = (5, 6, 2**40, 2**64 - 2)
    assert sketch((*common, *full[:2])).difference(
        sketch((*common, *full[2:]))
    ).decode_short_ids() == tuple(sorted(full))


def test_erlay_rejects_difference_one_above_capacity() -> None:
    capacity = 4
    local = ErlaySketch.from_short_ids(ROOT_SHARD_ID, (), capacity=capacity)
    remote = ErlaySketch.from_short_ids(ROOT_SHARD_ID, (1, 2, 3, 4, 5), capacity=capacity)

    with pytest.raises(ErlaySketchError):
        local.difference(remote).decode_short_ids()


def test_erlay_rejects_sketches_above_the_decode_capacity_before_decoding() -> None:
    oversized = ErlaySketch.from_short_ids(ROOT_SHARD_ID, (1, 2, 3), capacity=64)

    with pytest.raises(ErlaySketchError):
        ErlaySketch.from_bytes(oversized.to_bytes())
    with pytest.raises(ErlaySketchError):
        oversized.decode_short_ids()
    with pytest.raises(ErlaySketchError):
        oversized.difference(ErlaySketch.from_short_ids(ROOT_SHARD_ID, (1,), capacity=32))


def test_erlay_rejects_unsplittable_sketch_without_exhausting_split_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An arbitrary peer sketch must be rejected cheaply, not after 512 trace maps."""

    capacity = 4
    syndromes = tuple(
        int.from_bytes(hash_bytes(b"audit erlay junk" + bytes((index,)))[:8], "little")
        for index in range(2 * capacity)
    )
    junk = ErlaySketch(shard_id=ROOT_SHARD_ID, capacity=capacity, syndromes=syndromes)
    trace_calls = 0
    real_trace_mod = erlay._poly_trace_mod

    def counting_trace_mod(
        base: tuple[int, ...],
        modulus: tuple[int, ...],
    ) -> tuple[int, ...]:
        nonlocal trace_calls
        trace_calls += 1
        if trace_calls > 16:
            raise AssertionError("unsplittable sketch burned repeated trace-map attempts")
        return real_trace_mod(base, modulus)

    monkeypatch.setattr(erlay, "_poly_trace_mod", counting_trace_mod)

    with pytest.raises(ErlaySketchError):
        junk.decode_short_ids()
    assert trace_calls <= 16


# -------------------------------------------------------------------------------- das


def test_das_all_samples_verify_and_wire_round_trip_for_small_payloads() -> None:
    for payload in (b"", b"x", bytes(range(256)) * 3 + b"tail"):
        encoding = das_encode_payload(payload)
        fruit_hash = hash_bytes(b"audit fruit" + payload)
        requests = select_sample_requests(fruit_hash, encoding.commitment)
        assert len(requests) == DAS_SAMPLES_PER_FRUIT

        for request in requests:
            assert request.row < encoding.commitment.extended_side
            assert request.column < encoding.commitment.extended_side
            assert decode_sample_request(encode_sample_request(request)) == request
            proof = create_sample_proof(encoding, request)
            wire = encode_sample_response(proof)
            assert decode_sample_response(wire) == proof
            assert verify_sample(request, encoding.commitment, decode_sample_response(wire))


def test_das_verify_rejects_tampered_cells_and_mismatched_requests() -> None:
    encoding = das_encode_payload(bytes(range(256)) * 5)
    fruit_hash = hash_bytes(b"audit tamper")
    first, second = select_sample_requests(fruit_hash, encoding.commitment, 2)
    proof = create_sample_proof(encoding, first)
    assert verify_sample(first, encoding.commitment, proof)

    flipped = bytes((proof.row_cells[first.column][0] ^ 1,)) + proof.row_cells[first.column][1:]
    row_cells = list(proof.row_cells)
    row_cells[first.column] = flipped
    column_cells = list(proof.column_cells)
    column_cells[first.row] = flipped
    assert not verify_sample(
        first,
        encoding.commitment,
        replace(proof, row_cells=tuple(row_cells), column_cells=tuple(column_cells)),
    )
    assert not verify_sample(first, encoding.commitment, replace(proof, row_cells=tuple(row_cells)))

    other_encoding = das_encode_payload(bytes(range(256)) * 5 + b"!")
    assert not verify_sample(first, other_encoding.commitment, proof)
    if (second.row, second.column) != (first.row, first.column):
        assert not verify_sample(second, encoding.commitment, proof)
    forged_request = replace(first, row=(first.row + 1) % encoding.commitment.extended_side)
    assert not verify_sample(forged_request, encoding.commitment, proof)


def test_das_decoders_reject_trailing_truncated_and_oversized_counts() -> None:
    encoding = das_encode_payload(b"das wire bounds")
    request = select_sample_requests(hash_bytes(b"audit wire"), encoding.commitment, 1)[0]
    request_wire = encode_sample_request(request)
    response_wire = encode_sample_response(create_sample_proof(encoding, request))

    for bad_request in (b"", request_wire[:-1], request_wire + b"\x00"):
        with pytest.raises(ValueError):
            decode_sample_request(bad_request)
    with pytest.raises(ValueError):
        decode_sample_response(response_wire + b"\x00")
    for cut in range(0, len(response_wire), 97):
        with pytest.raises(ValueError):
            decode_sample_response(response_wire[:cut])

    for row_count in (0, 1, 0xFFFFFFFF):
        forged = bytearray(response_wire)
        forged[8:12] = row_count.to_bytes(4, "little")
        with pytest.raises(ValueError):
            decode_sample_response(bytes(forged))

    huge_siblings = bytearray(response_wire)
    sibling_count_offset = 12 + DAS_CELL_BYTES + 8
    huge_siblings[sibling_count_offset : sibling_count_offset + 4] = (0xFFFFFFFF).to_bytes(
        4, "little"
    )
    with pytest.raises(ValueError):
        decode_sample_response(bytes(huge_siblings))


def test_das_availability_threshold_boundaries() -> None:
    assert not is_available(())
    assert is_available((True, True, True, False))
    assert not is_available((True, True, False))
    assert is_available((False,), threshold_pct=0)
    assert not is_available((True,) * 9 + (False,), threshold_pct=100)


# -------------------------------------------------------------------------- admission


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_admission_token_bucket_burst_refill_and_cap() -> None:
    clock = _Clock()
    admission = PeerAdmission(
        AdmissionConfig(pow_verify_rate_per_second=2.0, pow_verify_burst=3),
        clock=clock,
    )

    assert [admission.consume_pow_budget("p") for _ in range(3)] == [None, None, None]
    assert admission.consume_pow_budget("p") == REASON_PEER_RATE_LIMITED
    clock.now += 0.25
    assert admission.consume_pow_budget("p") == REASON_PEER_RATE_LIMITED
    clock.now += 0.25
    assert admission.consume_pow_budget("p") is None
    assert admission.consume_pow_budget("p") == REASON_PEER_RATE_LIMITED

    clock.now += 10_000.0
    assert [admission.consume_pow_budget("p") for _ in range(4)] == [
        None,
        None,
        None,
        REASON_PEER_RATE_LIMITED,
    ]
    assert admission.consume_pow_budget("other") is None
    assert admission.consume_pow_budget(None) is None


def test_admission_clock_regression_does_not_mint_or_burn_tokens() -> None:
    clock = _Clock()
    admission = PeerAdmission(
        AdmissionConfig(pow_verify_rate_per_second=1.0, pow_verify_burst=1),
        clock=clock,
    )

    assert admission.consume_pow_budget("p") is None
    clock.now -= 500.0
    assert admission.consume_pow_budget("p") == REASON_PEER_RATE_LIMITED
    clock.now += 1.0
    assert admission.consume_pow_budget("p") is None


def test_admission_ban_expires_exactly_at_the_deadline_and_strikes_reset() -> None:
    clock = _Clock()
    admission = PeerAdmission(
        AdmissionConfig(ban_seconds=60.0, malformed_strike_limit=3),
        clock=clock,
    )

    admission.strike("p")
    admission.strike("p")
    assert not admission.is_banned("p")
    admission.strike("p")
    assert admission.is_banned("p")
    assert admission.consume_pow_budget("p") == REASON_PEER_BANNED

    clock.now += 59.999
    assert admission.check_peer("p") == REASON_PEER_BANNED
    clock.now = 1060.0
    assert admission.check_peer("p") is None
    assert admission.consume_pow_budget("p") is None

    admission.strike("p")
    admission.strike("p")
    assert not admission.is_banned("p")
    admission.strike("p")
    assert admission.is_banned("p")
    assert not admission.is_banned("never-seen")


def test_admission_pow_slots_are_released_after_use_and_on_error() -> None:
    admission = PeerAdmission(AdmissionConfig(max_concurrent_pow_verifications=1))

    with admission.pow_slot() as outer:
        assert outer is True
        with admission.pow_slot() as inner:
            assert inner is False
    with pytest.raises(RuntimeError), admission.pow_slot() as acquired:
        assert acquired is True
        raise RuntimeError("verification failed")
    with admission.pow_slot() as again:
        assert again is True


def test_admission_eviction_keeps_active_bans_while_unbanned_peers_exist() -> None:
    clock = _Clock()
    admission = PeerAdmission(AdmissionConfig(max_tracked_peers=3), clock=clock)

    admission.ban("bad")
    for index in range(50):
        assert admission.consume_pow_budget(f"sybil-{index}") is None

    assert admission.is_banned("bad")
    assert len(admission._peers) == 3


def test_admission_new_peer_is_limited_and_bannable_when_table_is_full_of_bans() -> None:
    """A full table of banned peers must not make newcomers unlimited and unbannable."""

    clock = _Clock()
    admission = PeerAdmission(
        AdmissionConfig(
            max_tracked_peers=2,
            pow_verify_burst=1,
            pow_verify_rate_per_second=0.001,
        ),
        clock=clock,
    )
    admission.ban("old-ban")
    clock.now += 1.0
    admission.ban("new-ban")

    assert admission.consume_pow_budget("newcomer") is None
    assert admission.consume_pow_budget("newcomer") == REASON_PEER_RATE_LIMITED
    admission.ban("newcomer")

    assert admission.is_banned("newcomer")
    assert admission.is_banned("new-ban")
    assert len(admission._peers) == 2


# ---------------------------------------------------------------------------- helpers


def _fruit(transactions: tuple[bytes, ...]) -> Fruit:
    header = FruitHeader(
        version=FORMAT_EPOCH,
        sig_type_supported=SIG_TYPE_ED25519_BIT,
        parent_selected=bytes.fromhex("11" * 32),
        parent_bitmap=b"",
        latest_anchor=bytes.fromhex("22" * 32),
        tx_merkle_root=tx_merkle_root(transactions),
        timestamp_ms=1,
        shard_id=0,
        nonce=2,
    )
    return Fruit(header=header, transactions=transactions)


def _relay_tx(seed: int) -> Transaction:
    utxo = _utxo(seed)
    unsigned = Transaction(
        version=FORMAT_EPOCH,
        sig_type=SIG_TYPE_ED25519,
        locktime_ms=0,
        lockheight=0,
        inputs=(Input(utxo.outpoint),),
        outputs=(Output(999, TEMPLATE_PKH, payload=PKH1),),
    )
    signature = sign(unsigned.sighash(0, (utxo.amount_matoms,)), PRIV1)
    return Transaction(
        version=unsigned.version,
        sig_type=unsigned.sig_type,
        locktime_ms=unsigned.locktime_ms,
        lockheight=unsigned.lockheight,
        inputs=(Input(utxo.outpoint, witness=signature + PUB1),),
        outputs=unsigned.outputs,
    )


def _mempool(txs: tuple[Transaction, ...]) -> Mempool:
    mempool = Mempool(
        utxo_view=UTXOSet(
            _utxo(input_.previous_outpoint.output_index) for tx in txs for input_ in tx.inputs
        )
    )
    for tx in txs:
        assert mempool.add_tx(tx).accepted
    return mempool


def _utxo(seed: int) -> UTXO:
    return UTXO(
        outpoint=Outpoint(bytes([seed]) * 32, seed),
        amount_matoms=1_000,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=PKH1,
        payload=PKH1,
    )
