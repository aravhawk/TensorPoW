"""Audit tests for mempool, shard tree, PoW, codecs, and RocksDB storage edge cases."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
import pytest
from blake3 import blake3

import tensorpow.codec.learned as learned_codec
import tensorpow.codec.template as template_codec
import tensorpow.pow.miner as miner_module
from tensorpow.codec.learned import LearnedCodecError
from tensorpow.codec.template import TemplateCodecError
from tensorpow.codec.topology import (
    CODEC_RAW,
    CODEC_TOPOLOGY,
    TopologyCodecError,
    compress_anchor_topology,
    decompress_anchor_topology,
)
from tensorpow.crypto.hash import DOMAIN_POW_MATRIX_A, DOMAIN_POW_MATRIX_B
from tensorpow.crypto.signatures import (
    SIG_TYPE_ML_DSA_65,
    SIG_TYPE_ML_DSA_65_BIT,
    public_key_from_seed,
    sign,
)
from tensorpow.mempool.mempool import (
    FEE_FLOOR_WINDOW_FRUITS,
    Mempool,
    burned_fee_matoms,
)
from tensorpow.mempool.shard_tree import (
    MAX_FRUIT_PAYLOAD_BYTES,
    ROOT_SHARD_ID,
    SHARD_SPLIT_WINDOW_ANCHORS,
    ShardTree,
    ShardTreeDecodeError,
    ShardUtilizationSample,
    apply_merge,
    apply_split,
    child_shard_ids,
    encode_shard_id,
    require_shard_id,
    should_split,
)
from tensorpow.pow.challenge import (
    FORMAT_EPOCH,
    GENESIS_PARENT_HASH,
    U64_MAX,
    FruitPowHeader,
    build_challenge_matrices,
    pow_preimage,
    with_nonce,
)
from tensorpow.pow.kernel import target_allows_digest
from tensorpow.pow.miner import mine
from tensorpow.state.utxo import TEMPLATE_PKH, UTXO, Outpoint, UTXOSet
from tensorpow.storage.rocksdb import (
    COLUMN_DAG,
    COLUMN_FEE_FLOORS,
    STORAGE_META_KEY,
    BatchDelete,
    BatchPut,
    RocksDBStore,
    StorageBatch,
    StorageError,
)
from tensorpow.tx.script import pubkey_hash
from tensorpow.tx.transaction import Input, Output, Transaction

PRIV1 = bytes.fromhex("cd4f7f79a2b8168f5cbeccb55d415492fd3504e52ed4fe7b02ea404fede9a40b")
PUB1 = public_key_from_seed(PRIV1)
PKH1 = pubkey_hash(PUB1)


# --------------------------------------------------------------------------- mempool


def test_conflict_tracking_is_released_by_remove_and_evict() -> None:
    utxo = _utxo(1, amount=10_000)
    first = _signed_tx((utxo,), fee=100)
    second = _signed_tx((utxo,), fee=5_000)
    mempool = Mempool(utxo_view=UTXOSet((utxo,)))

    assert mempool.add_tx(first)
    assert mempool.add_tx(second).reason == "conflict"
    assert mempool.remove(first.tx_id()) == first
    assert mempool.add_tx(second)
    assert mempool.add_tx(first).reason == "conflict"

    entry = mempool.get_entry(second.tx_id())
    assert entry is not None
    assert mempool.evict_below_floor(ROOT_SHARD_ID, entry.fee_rate_matoms_per_kb + 1) == (
        second.tx_id(),
    )
    assert len(mempool) == 0
    assert mempool.entries() == ()
    mempool.set_fee_floor(ROOT_SHARD_ID, 0)
    assert mempool.add_tx(first)
    assert [item.tx_id for item in mempool.entries()] == [first.tx_id()]


def test_rejected_multi_input_tx_does_not_reserve_its_outpoints() -> None:
    known = _utxo(2, amount=10_000)
    unknown = _utxo(3, amount=10_000)
    two_input = _signed_tx((known, unknown), fee=100)
    single = _signed_tx((known,), fee=100)
    mempool = Mempool(utxo_view=UTXOSet((known,)))

    assert mempool.add_tx(two_input).reason == "missing_input"
    assert len(mempool) == 0
    assert mempool.add_tx(single)


def test_multi_input_tx_reserves_and_releases_every_outpoint() -> None:
    left = _utxo(4, amount=10_000)
    right = _utxo(5, amount=10_000)
    both = _signed_tx((left, right), fee=300)
    only_right = _signed_tx((right,), fee=300)
    mempool = Mempool(utxo_view=UTXOSet((left, right)))

    result = mempool.add_tx(both)
    assert result.accepted
    assert result.fee_matoms == 300
    assert result.fee_rate_matoms_per_kb == 300 * 1000 // len(both.to_bytes())
    assert mempool.add_tx(only_right).reason == "conflict"
    assert mempool.remove(both.tx_id()) == both
    assert mempool.add_tx(only_right)
    assert mempool.add_tx(_signed_tx((left,), fee=300))


def test_add_tx_reports_non_bytes_input_as_malformed() -> None:
    utxo = _utxo(6, amount=10_000)
    tx = _signed_tx((utxo,), fee=100)
    mempool = Mempool(utxo_view=UTXOSet((utxo,)))

    for bad in (bytearray(tx.to_bytes()), memoryview(tx.to_bytes()), None, "tx", 7):
        result = mempool.add_tx(bad)  # type: ignore[arg-type]
        assert not result.accepted
        assert result.reason == "malformed"
    assert mempool.add_tx(tx.to_bytes() + b"\x00").reason == "malformed"
    assert mempool.add_tx(tx.to_bytes()[:-1]).reason == "malformed"
    assert mempool.add_tx(b"").reason == "malformed"
    assert len(mempool) == 0
    assert mempool.add_tx(tx.to_bytes())


def test_select_for_fruit_skips_oversize_entries_and_respects_floor_and_budget() -> None:
    big_utxos = (_utxo(7, amount=10_000), _utxo(8, amount=10_000))
    small_utxo = _utxo(9, amount=10_000)
    big = _signed_tx(big_utxos, fee=9_000)
    small = _signed_tx((small_utxo,), fee=200)
    mempool = Mempool(utxo_view=UTXOSet((*big_utxos, small_utxo)))
    assert mempool.add_tx(big)
    assert mempool.add_tx(small)
    big_size, small_size = len(big.to_bytes()), len(small.to_bytes())
    assert big_size > small_size

    assert mempool.select_for_fruit(ROOT_SHARD_ID) == [big, small]
    assert mempool.select_for_fruit(ROOT_SHARD_ID, payload_budget=big_size - 1) == [small]
    assert mempool.select_for_fruit(ROOT_SHARD_ID, payload_budget=big_size) == [big]
    assert mempool.select_for_fruit(ROOT_SHARD_ID, payload_budget=small_size - 1) == []
    assert mempool.select_for_fruit(ROOT_SHARD_ID, payload_budget=0) == []
    with pytest.raises(ValueError):
        mempool.select_for_fruit(ROOT_SHARD_ID, payload_budget=MAX_FRUIT_PAYLOAD_BYTES + 1)
    with pytest.raises(ValueError):
        mempool.select_for_fruit(ROOT_SHARD_ID, payload_budget=-1)

    small_entry = mempool.get_entry(small.tx_id())
    assert small_entry is not None
    mempool.set_fee_floor(ROOT_SHARD_ID, small_entry.fee_rate_matoms_per_kb)
    assert mempool.select_for_fruit(ROOT_SHARD_ID) == [big, small]
    mempool.set_fee_floor(ROOT_SHARD_ID, small_entry.fee_rate_matoms_per_kb + 1)
    assert mempool.select_for_fruit(ROOT_SHARD_ID) == [big]
    assert mempool.contains(small.tx_id())


def test_mempool_routes_by_low_tx_id_bit_after_split() -> None:
    tree = apply_split(ShardTree(), ROOT_SHARD_ID)
    utxos = tuple(_utxo(seed, amount=10_000) for seed in range(20, 28))
    mempool = Mempool(shard_tree=tree, utxo_view=UTXOSet(utxos))
    seen: set[int] = set()
    for utxo in utxos:
        tx = _signed_tx((utxo,), fee=100)
        expected = encode_shard_id(1, tx.tx_id()[0] & 1)
        other = encode_shard_id(1, (tx.tx_id()[0] & 1) ^ 1)
        assert mempool.add_tx(tx, shard_id=other).reason == "wrong_shard"
        assert mempool.add_tx(tx, shard_id=ROOT_SHARD_ID).reason == "wrong_shard"
        assert mempool.add_tx(tx, shard_id=0xFFFFFFFF).reason == "bad_shard"
        result = mempool.add_tx(tx, shard_id=expected)
        assert result.accepted
        assert result.shard_id == expected
        assert tx in mempool.select_for_fruit(expected)
        assert tx not in mempool.select_for_fruit(other)
        seen.add(expected)
    assert seen == set(tree.leaf_shard_ids)


def test_fee_floor_ewma_matches_spec_and_window_drops_oldest_fruits() -> None:
    mempool = Mempool(initial_fee_floors={ROOT_SHARD_ID: 800})

    # recent_rate = floor(3 * 1000 / 7) = 428; next = floor((7 * 800 + 428) / 8) = 753.
    assert mempool.record_confirmed_fruit(ROOT_SHARD_ID, 3, 7) == 753
    assert mempool.recent_fee_rate(ROOT_SHARD_ID) == 428
    # Zero payload bytes must not divide by zero: rate = floor(3 * 1000 / max(1, 0)).
    empty = Mempool()
    assert empty.record_confirmed_fruit(ROOT_SHARD_ID, 3, 0) == 3000 // 8
    assert empty.recent_fee_rate(ROOT_SHARD_ID) == 3000

    for _ in range(FEE_FLOOR_WINDOW_FRUITS):
        mempool.record_confirmed_fruit(ROOT_SHARD_ID, 0, 100)
    assert len(mempool.fee_floor_history(ROOT_SHARD_ID)) == FEE_FLOOR_WINDOW_FRUITS
    assert mempool.recent_fee_rate(ROOT_SHARD_ID) == 0
    assert all(
        sample.floor_eligible_fees_matoms == 0
        for sample in mempool.fee_floor_history(ROOT_SHARD_ID)
    )
    assert mempool.fee_floor(ROOT_SHARD_ID) == 0
    with pytest.raises(ValueError):
        mempool.record_confirmed_fruit(ROOT_SHARD_ID, 0, MAX_FRUIT_PAYLOAD_BYTES + 1)
    assert len(mempool.fee_floor_history(ROOT_SHARD_ID)) == FEE_FLOOR_WINDOW_FRUITS


def test_burned_fee_floors_and_rejects_bad_sizes() -> None:
    assert burned_fee_matoms(999, 1) == 0
    assert burned_fee_matoms(1000, 1) == 1
    assert burned_fee_matoms(1, 1999) == 1
    assert burned_fee_matoms(0, 8192) == 0
    with pytest.raises(ValueError):
        burned_fee_matoms(1, 0)
    with pytest.raises(TypeError):
        burned_fee_matoms(True, 1)


# ------------------------------------------------------------------------ shard tree


def test_shard_tree_deserialize_rejects_noncanonical_encodings() -> None:
    left, right = child_shard_ids(ROOT_SHARD_ID)
    good = ShardTree((left, right)).serialize()
    assert ShardTree.deserialize(good).leaf_shard_ids == (left, right)

    def enc(*ids: int, count: int | None = None) -> bytes:
        total = len(ids) if count is None else count
        return total.to_bytes(4, "little") + b"".join(i.to_bytes(4, "little") for i in ids)

    bad_inputs = (
        b"",
        good[:-1],
        good + b"\x00",
        enc(),
        enc(right, left),
        enc(left, left),
        enc(left),
        enc(ROOT_SHARD_ID, left, right),
        enc(left, right, *child_shard_ids(right)),
        enc((1 << 16) | 2, right),
        enc(17 << 16),
        enc(left, right, count=0xFFFFFFFF),
        enc(left, right, count=1),
    )
    for data in bad_inputs:
        with pytest.raises(ShardTreeDecodeError):
            ShardTree.deserialize(data)


def test_split_then_merge_restores_tree_and_routing_stays_a_partition() -> None:
    root = ShardTree()
    left, right = child_shard_ids(ROOT_SHARD_ID)
    split = apply_split(apply_split(root, ROOT_SHARD_ID), right)
    right_children = child_shard_ids(right)
    assert split.leaf_shard_ids == tuple(sorted((left, *right_children)))
    assert split.state_root() != root.state_root()
    assert ShardTree.deserialize(split.serialize()) == split

    for value in range(64):
        tx_hash = bytes([value]) + bytes([value ^ 0x5A]) * 31
        matches = [
            leaf
            for leaf in split.leaf_shard_ids
            if (leaf & 0xFFFF) == int.from_bytes(tx_hash, "little") & ((1 << (leaf >> 16)) - 1)
        ]
        assert matches == [split.route_tx(tx_hash)]
        if value & 1 == 0:
            assert split.route_tx(tx_hash) == left
        else:
            assert split.route_tx(tx_hash) == encode_shard_id(2, value & 3)

    with pytest.raises(ValueError):
        apply_merge(split, (left, right))
    with pytest.raises(ValueError):
        apply_split(split, right)
    merged = apply_merge(apply_merge(split, (right_children[1], right_children[0])), (left, right))
    assert merged == root
    assert merged.state_root() == root.state_root()


def test_shard_id_and_split_threshold_boundaries() -> None:
    assert require_shard_id(encode_shard_id(16, 0xFFFF)) == (16 << 16) | 0xFFFF
    for bad in ((1 << 16) | 2, 17 << 16, 0x1_0000_0000, -1):
        with pytest.raises(ValueError):
            require_shard_id(bad)
    with pytest.raises(TypeError):
        require_shard_id(True)

    # 80% of 65536 is 52428.8 bytes. Check both adjacent integers.
    at = [ShardUtilizationSample(ROOT_SHARD_ID, 52429)] * SHARD_SPLIT_WINDOW_ANCHORS
    below = [*at[:-1], ShardUtilizationSample(ROOT_SHARD_ID, 52428)]
    assert should_split(ROOT_SHARD_ID, at)
    assert not should_split(ROOT_SHARD_ID, below)
    assert not should_split(ROOT_SHARD_ID, at[:-1])
    assert should_split(ROOT_SHARD_ID, [*below, *at])
    with pytest.raises(ValueError):
        ShardUtilizationSample(ROOT_SHARD_ID, MAX_FRUIT_PAYLOAD_BYTES + 1)


# ------------------------------------------------------------------------------- pow


def test_target_comparison_is_little_endian_and_inclusive() -> None:
    one = (1).to_bytes(32, "little")
    high = (1 << 248).to_bytes(32, "little")
    assert one[0] == 1 and high[31] == 1
    assert target_allows_digest(one, high)
    assert not target_allows_digest(high, one)
    assert target_allows_digest(high, high)
    assert not target_allows_digest(((1 << 248) + 1).to_bytes(32, "little"), high)
    assert target_allows_digest(bytes(32), bytes(32))
    assert not target_allows_digest(one, bytes(32))
    for bad in (bytes(31), bytes(33)):
        with pytest.raises(ValueError):
            target_allows_digest(bad, high)
        with pytest.raises(ValueError):
            target_allows_digest(one, bad)
    with pytest.raises(TypeError):
        target_allows_digest(bytearray(32), high)  # type: ignore[arg-type]


def test_challenge_matrices_are_signed_xof_bytes_of_the_preimage() -> None:
    header = _pow_header()
    left, right = build_challenge_matrices(header, matrix_dim=8)
    preimage = pow_preimage(header)
    for domain, matrix in ((DOMAIN_POW_MATRIX_A, left), (DOMAIN_POW_MATRIX_B, right)):
        raw = blake3(bytes((domain,)) + preimage).digest(length=64)
        expected = [byte - 256 if byte >= 128 else byte for byte in raw]
        assert matrix.reshape(-1).tolist() == expected
        assert str(matrix.dtype) == "torch.int8"
    assert left.tolist() != right.tolist()

    bumped = with_nonce(header, U64_MAX)
    assert pow_preimage(bumped)[-8:] == b"\xff" * 8
    assert pow_preimage(bumped)[:-8] == preimage[:-8]
    assert build_challenge_matrices(bumped, matrix_dim=8)[0].tolist() != left.tolist()
    with pytest.raises(ValueError):
        build_challenge_matrices(header, matrix_dim=0)


def test_mine_tries_exactly_the_inclusive_nonce_range(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[int] = []

    def fake_digest(header: FruitPowHeader, *, backend: str = "auto") -> bytes:
        tried.append(header.nonce)
        return b"\xff" * 32 if header.nonce != 12 else (5).to_bytes(32, "little")

    monkeypatch.setattr(miner_module, "pow_digest_for_header", fake_digest)
    monkeypatch.setattr(miner_module, "resolve_backend", lambda backend: "cpu")
    target = (5).to_bytes(32, "little")

    assert mine(_pow_header(), target, Event(), start_nonce=10, max_nonce=11) is None
    assert tried == [10, 11]
    tried.clear()
    found = mine(_pow_header(), target, Event(), start_nonce=10, max_nonce=12)
    assert found is not None
    assert (found.nonce, found.attempts, found.header.nonce) == (12, 3, 12)
    assert tried == [10, 11, 12]
    tried.clear()
    assert mine(_pow_header(), target, Event(), start_nonce=U64_MAX) is None
    assert tried == [U64_MAX]


# ---------------------------------------------------------------------------- codecs


def test_topology_codec_small_sets_use_raw_and_reject_malformed_objects() -> None:
    for count in range(4):
        commitments = tuple(bytes([index + 1]) * 32 for index in range(count))
        encoded = compress_anchor_topology(commitments)
        assert encoded[:2] == CODEC_RAW.to_bytes(2, "little")
        assert decompress_anchor_topology(encoded) == commitments
        with pytest.raises(TopologyCodecError):
            decompress_anchor_topology(encoded + b"\x00")
        for cut in range(len(encoded)):
            with pytest.raises(TopologyCodecError):
                decompress_anchor_topology(encoded[:cut])

    affine = tuple(bytes([(index * 3 + 1) & 0xFF]) * 32 for index in range(8))
    factored = compress_anchor_topology(affine)
    assert factored[:2] == CODEC_TOPOLOGY.to_bytes(2, "little")
    assert decompress_anchor_topology(factored) == affine
    raw = len(affine).to_bytes(4, "little") + b"".join(affine)
    raw_object = (
        CODEC_RAW.to_bytes(2, "little")
        + len(raw).to_bytes(4, "little")
        + len(raw).to_bytes(4, "little")
        + raw
    )
    with pytest.raises(TopologyCodecError):
        decompress_anchor_topology(raw_object)


def test_topology_codec_mutations_only_raise_value_errors() -> None:
    affine = tuple(bytes([(index * 5 + 2) & 0xFF]) * 32 for index in range(6))
    plain = tuple(bytes([index + 1, 9 - index]) * 16 for index in range(3))
    for commitments in (affine, plain):
        encoded = compress_anchor_topology(commitments)
        for position in range(len(encoded)):
            for flip in (0x01, 0x80, 0xFF):
                mutated = bytearray(encoded)
                mutated[position] ^= flip
                data = bytes(mutated)
                try:
                    decoded = decompress_anchor_topology(data)
                except ValueError:
                    continue
                assert compress_anchor_topology(decoded) == data
                assert decoded != commitments


def test_template_codec_mutations_and_truncations_raise_only_codec_errors() -> None:
    tx = _signed_tx((_utxo(40, amount=10_000), _utxo(41, amount=10_000)), fee=100)
    encoded = template_codec.compress_tx(tx)
    assert template_codec.decompress_tx(encoded) == tx
    with pytest.raises(TemplateCodecError):
        template_codec.decompress_tx(encoded + b"\x00")
    for cut in range(0, len(encoded), 3):
        with pytest.raises(TemplateCodecError):
            template_codec.decompress_tx(encoded[:cut])
    for position in range(0, len(encoded), 2):
        mutated = bytearray(encoded)
        mutated[position] ^= 0x41
        data = bytes(mutated)
        try:
            decoded = template_codec.decompress_tx(data)
        except TemplateCodecError:
            continue
        assert template_codec.compress_tx(decoded) == data
        assert decoded != tx


def test_template_codec_rejects_oversized_length_fields_without_decoding() -> None:
    tx = _signed_tx((_utxo(42, amount=10_000),), fee=100)
    encoded = template_codec.compress_tx(tx)
    huge = (0xFFFFFFFF).to_bytes(4, "little")
    for data in (
        encoded[:2] + huge + encoded[6:],
        encoded[:6] + huge + encoded[10:],
        encoded[:15] + huge + encoded[19:],
        encoded[:15] + (len(tx.to_bytes()) * 50).to_bytes(4, "little") + encoded[19:],
    ):
        with pytest.raises(TemplateCodecError):
            template_codec.decompress_tx(data)
    with pytest.raises(ValueError):
        template_codec.decompress_tx(encoded + bytes(1 << 16))


def test_learned_codec_mutations_and_truncations_raise_only_codec_errors() -> None:
    tx = _signed_tx((_utxo(43, amount=10_000),), fee=100)
    weights = learned_codec._weights_from_arrays(
        np.arange(-8, 8, dtype=np.int8), np.array(-128, dtype=np.int8)
    )
    expected = weights.weights_hash

    def compress(value: Transaction) -> bytes:
        return learned_codec.compress_tx(value, weights, expected_weights_hash=expected)

    def decompress(data: bytes) -> Transaction:
        return learned_codec.decompress_tx(data, weights, expected_weights_hash=expected)

    encoded = compress(tx)
    assert decompress(encoded) == tx
    with pytest.raises(LearnedCodecError):
        decompress(encoded + b"\x00")
    oversized_len = encoded[:6] + (0xFFFFFFFF).to_bytes(4, "little") + encoded[10:]
    with pytest.raises(LearnedCodecError):
        decompress(oversized_len)
    for cut in range(0, len(encoded), 7):
        with pytest.raises(LearnedCodecError):
            decompress(encoded[:cut])
    for position in range(0, min(len(encoded), 64)):
        mutated = bytearray(encoded)
        mutated[position] ^= 0x41
        data = bytes(mutated)
        try:
            decoded = decompress(data)
        except LearnedCodecError:
            continue
        assert compress(decoded) == data
        assert decoded != tx


# --------------------------------------------------------------------------- storage


def test_storage_fee_floor_bounds_and_corrupt_values(tmp_path: Path) -> None:
    store = RocksDBStore(tmp_path / "db")
    try:
        store.put_fee_floor(0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF)
        store.put_fee_floor(0, 0)
        assert store.fee_floor(0xFFFFFFFF) == 0xFFFFFFFFFFFFFFFF
        assert store.fee_floor(0) == 0
        assert store.fee_floor(1) is None
        for shard_id, floor in ((1 << 32, 0), (0, 1 << 64), (-1, 0), (0, -1)):
            with pytest.raises(ValueError):
                store.put_fee_floor(shard_id, floor)
        with pytest.raises(TypeError):
            store.put_fee_floor(True, 1)
        store.put(COLUMN_FEE_FLOORS, (2).to_bytes(4, "little"), b"\x01" * 7)
        with pytest.raises(StorageError):
            store.fee_floor(2)
        store.put(COLUMN_FEE_FLOORS, (2).to_bytes(4, "little"), b"\x01" * 9)
        with pytest.raises(StorageError):
            store.fee_floor(2)
    finally:
        store.close()


def test_storage_prefix_iteration_keys_and_batch_validation(tmp_path: Path) -> None:
    store = RocksDBStore(tmp_path / "db")
    try:
        keys = (b"a", b"a\x00", b"a\xff", b"a\xff\x00", b"b", b"b\x00")
        store.write_batch(StorageBatch(puts=tuple(BatchPut(COLUMN_DAG, k, k[::-1]) for k in keys)))
        assert [k for k, _ in store.items_with_prefix(COLUMN_DAG, b"a")] == list(keys[:4])
        assert list(store.items_with_prefix(COLUMN_DAG, b"a\xff")) == [
            (b"a\xff", b"\xffa"),
            (b"a\xff\x00", b"\x00\xffa"),
        ]
        assert list(store.items_with_prefix(COLUMN_DAG, b"c")) == []
        assert list(store.items_with_prefix(COLUMN_DAG, b"a\xff\x00\x00")) == []
        all_keys = [k for k, _ in store.items(COLUMN_DAG)]
        assert all_keys == sorted((*keys, STORAGE_META_KEY))
        assert [k for k, _ in store.items_with_prefix(COLUMN_DAG, b"")] == all_keys

        store.write_batch(StorageBatch(deletes=(BatchDelete(COLUMN_DAG, b"a"),)))
        assert store.get(COLUMN_DAG, b"a") is None
        assert store.get(COLUMN_DAG, b"a\x00") == b"\x00a"
        store.write_batch(StorageBatch())
        with pytest.raises(ValueError):
            store.put(COLUMN_DAG, b"", b"v")
        with pytest.raises(ValueError):
            store.get("nope", b"k")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            store.put(COLUMN_DAG, b"k", bytearray(b"v"))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            store.write_batch(StorageBatch(puts=(BatchDelete(COLUMN_DAG, b"k"),)))  # type: ignore[arg-type]
    finally:
        store.close()


def test_storage_rejects_unknown_format_on_reopen(tmp_path: Path) -> None:
    path = tmp_path / "db"
    store = RocksDBStore(path)
    store.put(COLUMN_DAG, STORAGE_META_KEY, b"TPSTOR\x01")
    store.close()
    with pytest.raises(StorageError):
        RocksDBStore(path)


def test_checkpoint_onto_live_database_path_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "db"
    store = RocksDBStore(path)
    try:
        store.put(COLUMN_DAG, b"k", b"value")
        with pytest.raises(FileExistsError):
            store.create_checkpoint(path)
        with pytest.raises(ValueError):
            store.create_checkpoint(path, replace=True)
        with pytest.raises(ValueError):
            store.create_checkpoint(tmp_path, replace=True)
        assert path.is_dir()
        assert store.get(COLUMN_DAG, b"k") == b"value"
    finally:
        store.close()
    reopened = RocksDBStore(path)
    try:
        assert reopened.get(COLUMN_DAG, b"k") == b"value"
    finally:
        reopened.close()


# --------------------------------------------------------------------------- helpers


def _pow_header(nonce: int = 0) -> FruitPowHeader:
    return FruitPowHeader(
        version=FORMAT_EPOCH,
        sig_type_supported=SIG_TYPE_ML_DSA_65_BIT,
        effective_parent_hashes=(bytes([1]) * 32,),
        latest_anchor=GENESIS_PARENT_HASH,
        tx_merkle_root=bytes([2]) * 32,
        timestamp_ms=123,
        shard_id=0,
        nonce=nonce,
    )


def _utxo(seed: int, *, amount: int) -> UTXO:
    return UTXO(
        outpoint=Outpoint(bytes([seed]) * 32, 0),
        amount_matoms=amount,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=PKH1,
    )


def _signed_tx(utxos: tuple[UTXO, ...], *, fee: int) -> Transaction:
    amounts = tuple(utxo.amount_matoms for utxo in utxos)
    outputs = (Output(sum(amounts) - fee, TEMPLATE_PKH, payload=PKH1),)
    unsigned = Transaction(
        version=FORMAT_EPOCH,
        sig_type=SIG_TYPE_ML_DSA_65,
        locktime_ms=0,
        lockheight=0,
        inputs=tuple(Input(utxo.outpoint) for utxo in utxos),
        outputs=outputs,
    )
    return Transaction(
        version=FORMAT_EPOCH,
        sig_type=SIG_TYPE_ML_DSA_65,
        locktime_ms=0,
        lockheight=0,
        inputs=tuple(
            Input(utxo.outpoint, witness=sign(unsigned.sighash(index, amounts), PRIV1) + PUB1)
            for index, utxo in enumerate(utxos)
        ),
        outputs=outputs,
    )
