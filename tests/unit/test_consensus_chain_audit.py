"""Audit tests for consensus/ and chain/ core logic plus genesis artifacts."""

from __future__ import annotations

import json
import random

import pytest

from tensorpow.chain.blocks import (
    ANCHOR_HEADER_BYTES,
    Anchor,
    BlockDecodeError,
    FeeFloorEntry,
    Fruit,
    anchor_reward_root,
    fee_floor_set_root,
    fruit_set_root,
    parent_candidate_root,
    tx_merkle_root,
)
from tensorpow.chain.headers import (
    PARENT_BITMAP_MAX_BYTES,
    AnchorHeader,
    FruitHeader,
    HeaderDecodeError,
)
from tensorpow.chain.merkle import ordered_merkle_root
from tensorpow.consensus.anchor_daa import (
    ANCHOR_INITIAL_TARGET_LE,
    ANCHOR_INTERVAL_MS,
    ANCHOR_MAX_TARGET_LE,
    ANCHOR_MIN_TARGET_LE,
    WTEMA_MAX_ADJUSTMENT_FACTOR,
    WTEMA_WINDOW_ANCHORS,
    AnchorRecord,
    anchor_work_weight,
    int_to_target,
    next_anchor_target,
    target_to_int,
)
from tensorpow.consensus.finality import (
    FINALITY_ECONOMIC_BLUE_DEPTH,
    FINALITY_FAST_BLUE_DEPTH,
    FINALITY_SETTLEMENT_ANCHOR_DEPTH,
    FINALITY_SETTLEMENT_BLUE_DEPTH,
    FinalityTier,
    anchor_depth,
    blue_depth,
    estimate_finality_seconds,
    finality_tier_from_depths,
    satisfied_finality_tiers,
)
from tensorpow.consensus.ghostdag import BlockDAG, topological_order
from tensorpow.consensus.rewards import (
    HALVING_INTERVAL_ANCHORS,
    INITIAL_EPOCH_SUBSIDY_MATOMS,
    fruit_subsidy_assignments,
    interval_subsidy_matoms,
    reward_pools,
)
from tensorpow.consensus.shard_policy import (
    CoveredFruitStats,
    FeeSample,
    ShardPolicyState,
    next_fee_floor,
    next_shard_policy_state,
)
from tensorpow.crypto.hash import DOMAIN_SHARD_TREE, domain_hash
from tensorpow.crypto.signatures import SIG_TYPE_ML_DSA_65_BIT
from tensorpow.genesis import (
    GENESIS_CHAIN_ID_MAINNET,
    GENESIS_CHAIN_ID_TESTNET,
    GenesisArtifact,
    GenesisError,
    GenesisInputs,
    artifact_from_json,
    build_genesis_artifact,
)
from tensorpow.mempool import ROOT_SHARD_ID, ShardTree
from tensorpow.mempool.mempool import FEE_FLOOR_WINDOW_FRUITS
from tensorpow.pow.challenge import FORMAT_EPOCH, GENESIS_PARENT_HASH
from tensorpow.state.utxo import MAX_SUPPLY_MATOMS, TEMPLATE_PKH
from tensorpow.tx.transaction import Output


def _h(index: int) -> bytes:
    return index.to_bytes(32, "big")


def _fruit_header(**overrides: object) -> FruitHeader:
    fields: dict[str, object] = {
        "version": FORMAT_EPOCH,
        "sig_type_supported": SIG_TYPE_ML_DSA_65_BIT,
        "parent_selected": _h(1),
        "parent_bitmap": b"",
        "latest_anchor": _h(2),
        "tx_merkle_root": _h(3),
        "timestamp_ms": 7,
        "shard_id": 0,
        "nonce": 9,
    }
    fields.update(overrides)
    return FruitHeader(**fields)  # type: ignore[arg-type]


def _fruit(transactions: tuple[bytes, ...] = (b"coinbase", b"tx-1")) -> Fruit:
    return Fruit(
        header=_fruit_header(tx_merkle_root=tx_merkle_root(transactions)),
        transactions=transactions,
    )


def _anchor(
    *,
    fees: tuple[FeeFloorEntry, ...] = (FeeFloorEntry(0, 5), FeeFloorEntry(1 << 16, 9)),
    rewards: tuple[Output, ...] = (),
) -> Anchor:
    covered = (_h(1), _h(2))
    candidates = (_h(4), _h(3))
    shard_tree = b"shard-tree"
    header = AnchorHeader(
        version=FORMAT_EPOCH,
        parent_anchor=_h(99),
        fruit_set_root=fruit_set_root(covered),
        parent_candidate_root=parent_candidate_root(candidates),
        shard_tree_state_root=domain_hash(DOMAIN_SHARD_TREE, shard_tree),
        fee_floor_set_root=fee_floor_set_root(fees),
        anchor_reward_root=anchor_reward_root(rewards),
        timestamp_ms=2,
        nonce=3,
    )
    return Anchor(
        header=header,
        covered_fruit_hashes=covered,
        parent_candidate_hashes=candidates,
        shard_tree_bytes=shard_tree,
        fee_floor_entries=fees,
        anchor_reward_outputs=rewards,
    )


# --------------------------------------------------------------------------- merkle


def test_merkle_root_binds_order_count_item_boundaries_and_domain() -> None:
    domain = DOMAIN_SHARD_TREE
    empty = ordered_merkle_root(domain, ())
    assert len(empty) == 32
    assert ordered_merkle_root(domain, (b"a", b"b")) != ordered_merkle_root(domain, (b"b", b"a"))
    # Item boundaries are length-committed, so regrouping bytes changes the root.
    assert ordered_merkle_root(domain, (b"ab", b"c")) != ordered_merkle_root(domain, (b"a", b"bc"))
    # Odd levels are padded with an empty tag, never by duplicating the last node.
    odd = ordered_merkle_root(domain, (b"a", b"b", b"c"))
    assert odd != ordered_merkle_root(domain, (b"a", b"b", b"c", b"c"))
    assert odd != ordered_merkle_root(domain, (b"a", b"b"))
    assert ordered_merkle_root(domain, (b"",)) != empty
    assert ordered_merkle_root(domain, (b"a",)) != ordered_merkle_root(domain + 1, (b"a",))
    assert ordered_merkle_root(domain, [b"a", b"b"]) == ordered_merkle_root(domain, (b"a", b"b"))


def test_merkle_root_rejects_duplicates_and_non_bytes_items() -> None:
    domain = DOMAIN_SHARD_TREE
    assert ordered_merkle_root(domain, (b"a", b"a")) != ordered_merkle_root(domain, (b"a",))
    with pytest.raises(ValueError, match="duplicate"):
        ordered_merkle_root(domain, (b"a", b"a"), reject_duplicates=True)
    with pytest.raises(TypeError):
        ordered_merkle_root(domain, b"ab")
    with pytest.raises(TypeError):
        ordered_merkle_root(domain, ("a",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ordered_merkle_root(domain, {b"a"})  # type: ignore[arg-type]


# -------------------------------------------------------------------------- headers


def test_fruit_header_bitmap_and_shard_id_boundaries_round_trip() -> None:
    max_bitmap = bytes(PARENT_BITMAP_MAX_BYTES - 1) + b"\x80"
    header = _fruit_header(parent_bitmap=max_bitmap, shard_id=(16 << 16) | 0xFFFF)
    assert FruitHeader.deserialize(header.serialize()) == header

    with pytest.raises(ValueError, match="max length"):
        _fruit_header(parent_bitmap=bytes(PARENT_BITMAP_MAX_BYTES) + b"\x01")
    with pytest.raises(ValueError, match="depth"):
        _fruit_header(shard_id=17 << 16)
    with pytest.raises(ValueError, match="path"):
        _fruit_header(shard_id=(1 << 16) | 2)
    assert _fruit_header(shard_id=(1 << 16) | 1).shard_id == (1 << 16) | 1
    with pytest.raises(ValueError, match="path"):
        _fruit_header(shard_id=1)
    for field in ("timestamp_ms", "nonce"):
        with pytest.raises(ValueError, match="uint"):
            _fruit_header(**{field: 1 << 64})
        with pytest.raises(ValueError, match="uint"):
            _fruit_header(**{field: -1})


def test_fruit_header_decode_rejects_non_canonical_and_truncated_bytes() -> None:
    header = _fruit_header(parent_bitmap=b"\x05")
    data = header.serialize()
    bitmap_len_offset = 2 + 2 + 32

    # A trailing zero bitmap byte is a second encoding of the same parent set.
    padded = (
        data[:bitmap_len_offset]
        + (2).to_bytes(2, "little")
        + b"\x05\x00"
        + data[bitmap_len_offset + 3 :]
    )
    with pytest.raises(HeaderDecodeError, match="minimally"):
        FruitHeader.deserialize(padded)
    # Shard id with a path outside its depth.
    bad_shard = data[:-12] + (1).to_bytes(4, "little") + data[-8:]
    with pytest.raises(HeaderDecodeError, match="path"):
        FruitHeader.deserialize(bad_shard)
    with pytest.raises(HeaderDecodeError, match="FORMAT_EPOCH"):
        FruitHeader.deserialize((FORMAT_EPOCH + 1).to_bytes(2, "little") + data[2:])
    with pytest.raises(HeaderDecodeError, match="trailing"):
        FruitHeader.deserialize(data + b"\x00")
    for length in range(len(data)):
        with pytest.raises(HeaderDecodeError):
            FruitHeader.deserialize(data[:length])
    with pytest.raises(TypeError):
        FruitHeader.deserialize(bytearray(data))  # type: ignore[arg-type]


def test_effective_parent_hashes_follow_lsb_first_bitmap_order() -> None:
    candidates = tuple(_h(10 + index) for index in range(10))
    header = _fruit_header(parent_bitmap=bytes((0b0000_0101, 0b0000_0010)))

    assert header.effective_parent_hashes(candidates) == (
        _h(1),
        candidates[0],
        candidates[2],
        candidates[9],
    )
    assert _fruit_header().effective_parent_hashes(()) == (_h(1),)
    # Bit 9 is set but only nine candidates (indexes 0..8) exist.
    with pytest.raises(ValueError, match="beyond"):
        header.effective_parent_hashes(candidates[:9])
    # Two bitmap bytes cannot be needed for eight candidates.
    with pytest.raises(ValueError, match="longer"):
        header.effective_parent_hashes(candidates[:8])
    # The selected parent may not be selected again through the bitmap.
    with pytest.raises(ValueError, match="duplicates"):
        _fruit_header(parent_bitmap=b"\x01").effective_parent_hashes((_h(1),))
    with pytest.raises(ValueError):
        header.effective_parent_hashes((*candidates[:9], b"short"))


def test_anchor_header_has_fixed_width_and_strict_decoding() -> None:
    header = _anchor().header
    data = header.serialize()

    assert len(data) == ANCHOR_HEADER_BYTES
    assert AnchorHeader.deserialize(data) == header
    assert AnchorHeader.deserialize(data).header_hash() == header.header_hash()
    with pytest.raises(HeaderDecodeError, match="trailing"):
        AnchorHeader.deserialize(data + b"\x00")
    with pytest.raises(HeaderDecodeError, match="truncated"):
        AnchorHeader.deserialize(data[:-1])
    with pytest.raises(HeaderDecodeError, match="FORMAT_EPOCH"):
        AnchorHeader.deserialize((FORMAT_EPOCH + 1).to_bytes(2, "little") + data[2:])
    # Every field is hash-committed: flipping any byte changes the header hash.
    for offset in range(2, len(data)):
        mutated = data[:offset] + bytes((data[offset] ^ 1,)) + data[offset + 1 :]
        assert AnchorHeader.deserialize(mutated).header_hash() != header.header_hash()


# --------------------------------------------------------------------------- blocks


def test_anchor_decode_wraps_invalid_fee_floor_entry_as_block_decode_error() -> None:
    anchor = _anchor(fees=(FeeFloorEntry(0, 5),))
    data = anchor.serialize()
    entry_offset = (
        2
        + ANCHOR_HEADER_BYTES
        + 4
        + 32 * len(anchor.covered_fruit_hashes)
        + 4
        + 32 * len(anchor.parent_candidate_hashes)
        + 4
        + len(anchor.shard_tree_bytes)
        + 4
    )
    assert data[entry_offset : entry_offset + 4] == (0).to_bytes(4, "little")
    # Depth 0xFFFF exceeds SHARD_MAX_DEPTH, so the entry is malformed body bytes.
    mutated = data[:entry_offset] + b"\xff\xff\xff\xff" + data[entry_offset + 4 :]

    with pytest.raises(BlockDecodeError):
        Anchor.deserialize(mutated)


def test_anchor_body_size_matches_serialization_with_reward_outputs() -> None:
    rewards = (
        Output(1, TEMPLATE_PKH, payload=bytes.fromhex("05" * 32)),
        Output(2, TEMPLATE_PKH, payload=bytes.fromhex("06" * 32)),
    )
    anchor = _anchor(rewards=rewards)
    data = anchor.serialize()

    assert anchor.body_size_bytes() == len(data)
    assert _anchor().body_size_bytes() == len(_anchor().serialize())
    decoded = Anchor.deserialize(data)
    assert decoded == anchor
    assert decoded.anchor_reward_outputs == rewards
    assert decoded.block_hash() == anchor.header.header_hash()


@pytest.mark.parametrize("kind", ["anchor", "fruit"])
def test_block_decoding_is_canonical_under_truncation_and_bit_flips(kind: str) -> None:
    decode = Anchor.deserialize if kind == "anchor" else Fruit.deserialize
    data = (
        _anchor(rewards=(Output(1, TEMPLATE_PKH, payload=bytes.fromhex("05" * 32)),)).serialize()
        if kind == "anchor"
        else _fruit().serialize()
    )
    assert decode(data).serialize() == data

    for length in range(len(data)):
        with pytest.raises(ValueError):
            decode(data[:length])
    with pytest.raises(BlockDecodeError, match="trailing"):
        decode(data + b"\x00")

    accepted = 0
    for offset in range(len(data)):
        for bit in (0x01, 0x80):
            mutated = data[:offset] + bytes((data[offset] ^ bit,)) + data[offset + 1 :]
            try:
                decoded = decode(mutated)
            except ValueError:
                continue
            # Anything accepted must be the unique encoding of the decoded value.
            assert decoded.serialize() == mutated
            assert decoded.block_hash() != decode(data).block_hash()
            accepted += 1
    # Only header fields without a body commitment (timestamps, nonces, ...) survive.
    assert 0 < accepted < 2 * len(data)


def test_anchor_decode_rejects_unsorted_or_duplicate_covered_fruits() -> None:
    anchor = _anchor()
    data = anchor.serialize()
    start = 2 + ANCHOR_HEADER_BYTES + 4
    first, second = data[start : start + 32], data[start + 32 : start + 64]
    assert (first, second) == anchor.covered_fruit_hashes

    with pytest.raises(BlockDecodeError):
        Anchor.deserialize(data[:start] + second + first + data[start + 64 :])
    with pytest.raises(BlockDecodeError, match="duplicates"):
        Anchor.deserialize(data[:start] + first + first + data[start + 64 :])


def test_fruit_tx_merkle_root_commits_order_and_witness_bytes() -> None:
    assert tx_merkle_root((b"a", b"b")) != tx_merkle_root((b"b", b"a"))
    assert tx_merkle_root((b"a", b"b")) != tx_merkle_root((b"ab",))
    assert tx_merkle_root((b"a",)) != tx_merkle_root((b"a", b""))
    fruit = _fruit((b"coinbase", b"tx-1", b"tx-2"))
    with pytest.raises(ValueError, match="tx_merkle_root"):
        Fruit(header=fruit.header, transactions=(b"coinbase", b"tx-2", b"tx-1"))
    with pytest.raises(TypeError):
        Fruit(header=fruit.header, transactions=[b"coinbase"])  # type: ignore[arg-type]


# ------------------------------------------------------------------------- ghostdag


def _random_dag(seed: int, size: int) -> tuple[BlockDAG, list[bytes]]:
    rng = random.Random(seed)
    dag = BlockDAG()
    hashes: list[bytes] = []
    for index in range(size):
        fruit_hash = ((index + 1) * 0x9E3779B97F4A7C15 % (1 << 256)).to_bytes(32, "little")
        recent = hashes[-6:]
        parents = tuple(rng.sample(recent, k=min(len(recent), rng.randint(1, 3))))
        dag.add_fruit(fruit_hash, parents, timestamp_ms=index + 1)
        hashes.append(fruit_hash)
    return dag, hashes


@pytest.mark.parametrize("k", [0, 1, 3])
def test_ghostdag_partitions_past_and_orders_parents_before_children(k: int) -> None:
    dag, hashes = _random_dag(seed=20261208, size=60)
    tip = hashes[-1]
    metadata = dag.ghostdag_metadata(k)

    for fruit_hash in hashes:
        data = metadata[fruit_hash]
        past = set(dag.ancestors(fruit_hash)) | {fruit_hash}
        assert data.blues | data.reds == past
        assert not data.blues & data.reds
        assert fruit_hash in data.blues
        assert data.blue_score == len(data.blues)
        if data.selected_parent is not None:
            assert data.selected_parent in dag.get_block(fruit_hash).parents
            assert metadata[data.selected_parent].blues <= data.blues

    order = topological_order(dag, tip, k)
    position = {fruit_hash: index for index, fruit_hash in enumerate(order)}
    assert set(order) == set(dag.ancestors(tip)) | {tip}
    assert len(order) == len(position)
    for fruit_hash in order:
        for parent in dag.get_block(fruit_hash).parents:
            assert position[parent] < position[fruit_hash]


def test_ghostdag_metadata_is_independent_of_insertion_and_query_order() -> None:
    root, left, right, merge, tail = _h(1), _h(5), _h(3), _h(7), _h(9)
    incremental = BlockDAG()
    incremental.add_fruit(root, timestamp_ms=1)
    incremental.add_fruit(left, (root,), timestamp_ms=2)
    assert incremental.ghostdag_data(left, 0).blue_score == 2
    incremental.add_fruit(right, (root,), timestamp_ms=3)
    incremental.add_fruit(merge, (left, right), timestamp_ms=4)
    partial = incremental.ghostdag_metadata(0)
    incremental.add_fruit(tail, (merge,), timestamp_ms=5)

    batch = BlockDAG()
    batch.add_fruit(root, timestamp_ms=1)
    batch.add_fruit(right, (root,), timestamp_ms=3)
    batch.add_fruit(left, (root,), timestamp_ms=2)
    batch.add_fruit(merge, (right, left), timestamp_ms=4)
    batch.add_fruit(tail, (merge,), timestamp_ms=5)

    assert incremental.ghostdag_metadata(0) == batch.ghostdag_metadata(0)
    assert incremental.ghostdag_metadata(2) == batch.ghostdag_metadata(2)
    # Equal blue work: the lexicographically smaller parent hash is selected.
    merged = batch.ghostdag_data(merge, 0)
    assert merged.selected_parent == right
    assert merged.reds == frozenset((left,))
    assert batch.ghostdag_data(merge, 1).reds == frozenset()
    # Returned metadata is a snapshot: later blocks and caller mutation do not leak.
    assert tail not in partial
    partial.clear()
    assert incremental.ghostdag_metadata(0) == batch.ghostdag_metadata(0)


def test_blockdag_rejects_bad_timestamps_parents_and_k() -> None:
    dag = BlockDAG()
    dag.add_fruit(_h(1), timestamp_ms=5)
    with pytest.raises(ValueError, match="timestamp"):
        dag.add_fruit(_h(2), (_h(1),), timestamp_ms=5)
    with pytest.raises(KeyError):
        dag.add_fruit(_h(2), (_h(3),), timestamp_ms=6)
    with pytest.raises(KeyError):
        dag.add_fruit(_h(2), (_h(2),), timestamp_ms=6)
    with pytest.raises(ValueError, match="already exists"):
        dag.add_fruit(_h(1), timestamp_ms=9)
    with pytest.raises(ValueError, match="duplicates"):
        dag.add_fruit(_h(2), (_h(1), _h(1)), timestamp_ms=6)
    # A rejected block leaves no trace behind.
    assert len(dag) == 1
    assert _h(2) not in dag
    with pytest.raises(ValueError, match="non-negative"):
        dag.ghostdag_metadata(-1)
    with pytest.raises(TypeError):
        dag.ghostdag_metadata("1")  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        dag.ghostdag_data(_h(4), 1)


# ------------------------------------------------------------------------- finality


def test_finality_tiers_at_exact_thresholds_are_consistent() -> None:
    blue_values = (
        0,
        FINALITY_FAST_BLUE_DEPTH - 1,
        FINALITY_FAST_BLUE_DEPTH,
        FINALITY_ECONOMIC_BLUE_DEPTH - 1,
        FINALITY_ECONOMIC_BLUE_DEPTH,
        FINALITY_SETTLEMENT_BLUE_DEPTH - 1,
        FINALITY_SETTLEMENT_BLUE_DEPTH,
    )
    anchor_values = (
        0,
        1,
        FINALITY_SETTLEMENT_ANCHOR_DEPTH - 1,
        FINALITY_SETTLEMENT_ANCHOR_DEPTH,
    )
    for blue in blue_values:
        for anchors in anchor_values:
            strongest = finality_tier_from_depths(blue, anchors, seen=True)
            satisfied = satisfied_finality_tiers(blue, anchors, seen=True)
            assert strongest in satisfied
            assert FinalityTier.SEEN in satisfied
            assert FinalityTier.NONE not in satisfied
            is_settled = (
                blue >= FINALITY_SETTLEMENT_BLUE_DEPTH
                and anchors >= FINALITY_SETTLEMENT_ANCHOR_DEPTH
            )
            assert (strongest is FinalityTier.SETTLEMENT) == is_settled
            assert (FinalityTier.SETTLEMENT in satisfied) == is_settled
            assert (FinalityTier.FAST in satisfied) == (blue >= FINALITY_FAST_BLUE_DEPTH)
            assert (FinalityTier.ECONOMIC in satisfied) == (blue >= FINALITY_ECONOMIC_BLUE_DEPTH)
            assert (FinalityTier.ANCHOR_SECURED in satisfied) == (anchors >= 1)
            assert finality_tier_from_depths(blue, anchors, seen=False) is FinalityTier.NONE
    with pytest.raises(ValueError):
        finality_tier_from_depths(-1, 0, seen=True)
    with pytest.raises(ValueError):
        satisfied_finality_tiers(0, -1, seen=True)


def test_blue_depth_boundaries_on_a_linear_chain() -> None:
    dag = BlockDAG()
    dag.add_fruit(_h(1), timestamp_ms=1)
    for index in range(2, 8):
        dag.add_fruit(_h(index), (_h(index - 1),), timestamp_ms=index)
    tip = _h(7)

    assert blue_depth(dag, tip, tip, 3) == 0
    assert blue_depth(dag, _h(6), tip, 3) == 1
    assert blue_depth(dag, _h(1), tip, 3) == 6
    # A descendant of the queried tip is not confirmed by that tip.
    assert blue_depth(dag, tip, _h(3), 3) == 0
    with pytest.raises(KeyError):
        blue_depth(dag, _h(99), tip, 3)
    with pytest.raises(KeyError):
        blue_depth(dag, _h(1), _h(99), 3)
    assert anchor_depth(4, 4) == 1
    assert anchor_depth(0, 0) == 1
    assert anchor_depth(None, 0) == 0
    with pytest.raises(ValueError):
        anchor_depth(5, 4)
    with pytest.raises(ValueError):
        anchor_depth(-1, 4)


def test_estimate_finality_seconds_accepts_integer_rates_beyond_float_range() -> None:
    huge_rate = 10**400

    assert estimate_finality_seconds(FinalityTier.FAST, huge_rate) == 0.0
    assert estimate_finality_seconds(FinalityTier.ECONOMIC, huge_rate) == 0.0
    assert estimate_finality_seconds(FinalityTier.SETTLEMENT, huge_rate) == (
        FINALITY_SETTLEMENT_ANCHOR_DEPTH * ANCHOR_INTERVAL_MS / 1000
    )
    assert estimate_finality_seconds(FinalityTier.FAST, 5) == 1.0
    for bad_rate in (0, -1, float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            estimate_finality_seconds(FinalityTier.FAST, bad_rate)
    with pytest.raises(TypeError):
        estimate_finality_seconds(FinalityTier.FAST, True)


# -------------------------------------------------------------------------- rewards


def test_interval_subsidy_distributes_each_epoch_pool_exactly() -> None:
    interval = HALVING_INTERVAL_ANCHORS
    total = 0
    epoch = 0
    while True:
        pool = INITIAL_EPOCH_SUBSIDY_MATOMS >> epoch
        first_height = epoch * interval + 1
        if pool == 0:
            assert interval_subsidy_matoms(first_height) == 0
            assert interval_subsidy_matoms(first_height + interval - 1) == 0
            break
        base, remainder = divmod(pool, interval)
        assert interval_subsidy_matoms(first_height + interval - 1) == base
        if remainder:
            assert interval_subsidy_matoms(first_height) == base + 1
            assert interval_subsidy_matoms(first_height + remainder - 1) == base + 1
            assert interval_subsidy_matoms(first_height + remainder) == base
        else:
            assert interval_subsidy_matoms(first_height) == base
        total += pool
        epoch += 1
    assert epoch > 1
    assert total <= MAX_SUPPLY_MATOMS
    assert interval_subsidy_matoms(interval) > interval_subsidy_matoms(interval + 1)
    assert interval_subsidy_matoms((1 << 64) - 1) == 0


def test_interval_subsidy_never_exceeds_remaining_supply() -> None:
    full = interval_subsidy_matoms(1)
    assert interval_subsidy_matoms(1, MAX_SUPPLY_MATOMS - full) == full
    assert interval_subsidy_matoms(1, MAX_SUPPLY_MATOMS - full + 1) == full - 1
    assert interval_subsidy_matoms(1, MAX_SUPPLY_MATOMS) == 0
    with pytest.raises(ValueError):
        interval_subsidy_matoms(1, MAX_SUPPLY_MATOMS + 1)
    with pytest.raises(ValueError):
        interval_subsidy_matoms(0)
    with pytest.raises(ValueError):
        interval_subsidy_matoms(1, -1)
    with pytest.raises(TypeError):
        interval_subsidy_matoms(True)


@pytest.mark.parametrize("target", [ANCHOR_MIN_TARGET_LE, ANCHOR_INITIAL_TARGET_LE])
@pytest.mark.parametrize("subsidy", [0, 1, 7, 499_429_223])
def test_reward_split_conserves_subsidy_and_is_order_independent(
    target: bytes, subsidy: int
) -> None:
    keys = {_h(30): _h(2), _h(10): _h(2), _h(20): _h(1), _h(40): _h(3), _h(50): _h(1)}
    fruit_pool, anchor_pool = reward_pools(
        fruit_count=len(keys), interval_subsidy=subsidy, anchor_target=target
    )
    assert fruit_pool + anchor_pool == subsidy
    assert 0 <= fruit_pool <= subsidy

    assignments = fruit_subsidy_assignments(keys, interval_subsidy=subsidy, anchor_target=target)
    reordered = fruit_subsidy_assignments(
        dict(reversed(list(keys.items()))), interval_subsidy=subsidy, anchor_target=target
    )
    assert assignments == reordered
    assert set(assignments) == set(keys)
    assert sum(assignments.values()) == fruit_pool
    assert max(assignments.values()) - min(assignments.values()) <= 1
    # Remainder units go to the lowest (reward_key, fruit_hash) pairs first.
    ranked = sorted(keys, key=lambda fruit_hash: (keys[fruit_hash], fruit_hash))
    amounts = [assignments[fruit_hash] for fruit_hash in ranked]
    assert amounts == sorted(amounts, reverse=True)


def test_reward_pools_with_no_fruits_pay_the_anchor_and_weight_is_positive() -> None:
    assert reward_pools(
        fruit_count=0, interval_subsidy=11, anchor_target=ANCHOR_INITIAL_TARGET_LE
    ) == (0, 11)
    assert anchor_work_weight(ANCHOR_MAX_TARGET_LE) == 1
    assert anchor_work_weight(ANCHOR_MIN_TARGET_LE) >= anchor_work_weight(ANCHOR_INITIAL_TARGET_LE)
    # At the easiest anchor target one fruit and the anchor weigh the same.
    assert reward_pools(fruit_count=1, interval_subsidy=11, anchor_target=ANCHOR_MAX_TARGET_LE) == (
        5,
        6,
    )
    assert (
        fruit_subsidy_assignments({}, interval_subsidy=11, anchor_target=ANCHOR_MAX_TARGET_LE) == {}
    )
    with pytest.raises(ValueError):
        reward_pools(fruit_count=-1, interval_subsidy=1, anchor_target=ANCHOR_MAX_TARGET_LE)
    with pytest.raises(ValueError):
        fruit_subsidy_assignments(
            {b"short": _h(1)}, interval_subsidy=1, anchor_target=ANCHOR_MAX_TARGET_LE
        )


# ----------------------------------------------------------------------- anchor DAA


def _history(intervals: list[int], target: bytes) -> list[AnchorRecord]:
    records = [AnchorRecord(_h(1), GENESIS_PARENT_HASH, 1_000, target)]
    for offset, interval in enumerate(intervals):
        previous = records[-1]
        records.append(
            AnchorRecord(
                _h(offset + 2),
                previous.anchor_hash,
                previous.timestamp_ms + interval,
                target,
            )
        )
    return records


def _spec_target(intervals: list[int], previous_target: int) -> int:
    low = ANCHOR_INTERVAL_MS // WTEMA_MAX_ADJUSTMENT_FACTOR
    high = ANCHOR_INTERVAL_MS * WTEMA_MAX_ADJUSTMENT_FACTOR
    ratio = 1 << 64
    for interval in intervals[-WTEMA_WINDOW_ANCHORS:]:
        sample = min(max(interval, low), high) * (1 << 64) // ANCHOR_INTERVAL_MS
        ratio = (7 * ratio + sample) // 8
    adjusted = max(1, previous_target * ratio // (1 << 64))
    adjusted = min(
        max(adjusted, -(-previous_target // WTEMA_MAX_ADJUSTMENT_FACTOR)),
        previous_target * WTEMA_MAX_ADJUSTMENT_FACTOR,
    )
    return min(
        max(adjusted, target_to_int(ANCHOR_MIN_TARGET_LE)), target_to_int(ANCHOR_MAX_TARGET_LE)
    )


@pytest.mark.parametrize(
    "intervals",
    [
        [1],
        [ANCHOR_INTERVAL_MS],
        [1, 10**9, 59_999, 60_001, 15_000, 240_000],
        [45_000] * (WTEMA_WINDOW_ANCHORS - 1),
        [45_000] * WTEMA_WINDOW_ANCHORS,
        [240_001] + [30_000] * WTEMA_WINDOW_ANCHORS,
        [10**9] * (WTEMA_WINDOW_ANCHORS + 40),
    ],
)
def test_next_anchor_target_matches_spec_fold_over_the_window(intervals: list[int]) -> None:
    mid = (target_to_int(ANCHOR_MIN_TARGET_LE) + target_to_int(ANCHOR_MAX_TARGET_LE)) // 2
    for previous in (
        target_to_int(ANCHOR_INITIAL_TARGET_LE),
        target_to_int(ANCHOR_MIN_TARGET_LE),
        target_to_int(ANCHOR_MAX_TARGET_LE),
        mid,
    ):
        result = target_to_int(next_anchor_target(_history(intervals, int_to_target(previous))))
        assert result == _spec_target(intervals, previous)
        assert target_to_int(ANCHOR_MIN_TARGET_LE) <= result <= target_to_int(ANCHOR_MAX_TARGET_LE)
        assert result <= previous * WTEMA_MAX_ADJUSTMENT_FACTOR
        assert result * WTEMA_MAX_ADJUSTMENT_FACTOR >= previous


def test_next_anchor_target_rejects_broken_history_inside_the_window() -> None:
    records = _history([60_000, 60_000], ANCHOR_INITIAL_TARGET_LE)
    tip = records[-1]
    stalled = AnchorRecord(_h(9), tip.anchor_hash, tip.timestamp_ms, tip.target)
    with pytest.raises(ValueError, match="strictly increasing"):
        next_anchor_target([*records, stalled])
    orphan = AnchorRecord(_h(9), _h(77), records[-1].timestamp_ms + 1, records[0].target)
    with pytest.raises(ValueError, match="parent_anchor"):
        next_anchor_target([*records, orphan])
    with pytest.raises(ValueError, match="duplicate"):
        next_anchor_target([records[0], records[1], records[0]])
    with pytest.raises(ValueError):
        int_to_target(target_to_int(ANCHOR_MAX_TARGET_LE) + 1)
    with pytest.raises(ValueError):
        int_to_target(target_to_int(ANCHOR_MIN_TARGET_LE) - 1)
    with pytest.raises(ValueError):
        AnchorRecord(_h(1), GENESIS_PARENT_HASH, 1 << 64, ANCHOR_INITIAL_TARGET_LE)


# --------------------------------------------------------------------- shard policy


def test_next_fee_floor_uses_floor_division_and_tolerates_zero_payload() -> None:
    samples = (FeeSample(0, 10, 3), FeeSample(1, 5, 4))
    recent = 15 * 1000 // 7
    assert next_fee_floor(100, samples) == (7 * 100 + recent) // 8
    assert next_fee_floor(0, ()) == 0
    assert next_fee_floor(9, ()) == 7
    assert next_fee_floor(0, (FeeSample(0, 8, 0),)) == 8 * 1000 // 8
    assert next_fee_floor(1, (FeeSample(0, 0, 500),)) == 0


def test_fee_window_evicts_oldest_samples_and_sequences_only_leaf_fruits() -> None:
    state = ShardPolicyState.genesis(ShardTree(), {ROOT_SHARD_ID: 0})
    non_leaf = (1 << 16) | 1
    covered = [CoveredFruitStats(ROOT_SHARD_ID, 1, index) for index in range(3)]
    covered.insert(1, CoveredFruitStats(non_leaf, 1, 999))

    after = next_shard_policy_state(state, covered)
    window = after.fee_windows[ROOT_SHARD_ID]
    assert [sample.sequence for sample in window] == [0, 1, 2]
    assert [sample.fees_matoms for sample in window] == [0, 1, 2]
    assert after.next_sequence == 3
    assert non_leaf not in after.fee_windows
    assert state.next_sequence == 0
    assert not state.fee_windows[ROOT_SHARD_ID]

    burst = [CoveredFruitStats(ROOT_SHARD_ID, 1, 0) for _ in range(FEE_FLOOR_WINDOW_FRUITS)]
    rolled = next_shard_policy_state(after, burst)
    rolled_window = rolled.fee_windows[ROOT_SHARD_ID]
    assert len(rolled_window) == FEE_FLOOR_WINDOW_FRUITS
    assert rolled_window[0].sequence == 3
    assert rolled_window[-1].sequence == FEE_FLOOR_WINDOW_FRUITS + 2
    assert rolled.floor_entries() == ((ROOT_SHARD_ID, rolled.fee_floors[ROOT_SHARD_ID]),)


# -------------------------------------------------------------------------- genesis


def _genesis_inputs(chain_id: str = GENESIS_CHAIN_ID_TESTNET) -> GenesisInputs:
    return GenesisInputs.create(
        chain_id=chain_id,
        whitepaper_hash=_h(1),
        bitcoin_block_hash=_h(2),
        ethereum_block_hash=_h(3),
        founder_pubkey_hash=_h(4),
    )


def test_genesis_artifact_is_deterministic_and_round_trips_through_json() -> None:
    artifact = build_genesis_artifact(_genesis_inputs())
    document = json.loads(artifact.to_json_bytes())

    assert artifact_from_json(document) == artifact
    assert build_genesis_artifact(_genesis_inputs()).to_json_bytes() == artifact.to_json_bytes()
    assert Anchor.deserialize(artifact.anchor.serialize()) == artifact.anchor
    assert artifact.anchor.header.parent_anchor == GENESIS_PARENT_HASH
    assert artifact.anchor.genesis_commitment == artifact.inputs.commitment()
    # The genesis identifier commits the whole body, including the ceremony inputs.
    mainnet = build_genesis_artifact(_genesis_inputs(GENESIS_CHAIN_ID_MAINNET))
    assert mainnet.inputs.commitment() != artifact.inputs.commitment()
    assert mainnet.anchor.header == artifact.anchor.header
    assert mainnet.anchor.block_hash() != artifact.anchor.block_hash()
    assert build_genesis_artifact(_genesis_inputs(), nonce=1).block_hash != artifact.block_hash


def test_genesis_json_rejects_tampered_and_non_canonical_documents() -> None:
    artifact = build_genesis_artifact(_genesis_inputs())
    document = json.loads(artifact.to_json_bytes())

    def tampered(**changes: object) -> dict[str, object]:
        return {**document, **changes}

    def tampered_inputs(**changes: object) -> dict[str, object]:
        return {**document, "inputs": {**document["inputs"], **changes}}

    bad_documents = [
        tampered(anchor_hash="00" * 32),
        tampered(anchor_header_hash="00" * 32),
        tampered(genesis_commitment="00" * 32),
        tampered(anchor_hash=document["anchor_hash"].upper()),
        tampered(anchor_hex=document["anchor_hex"] + "00"),
        tampered(anchor_hex=document["anchor_hex"][:-2]),
        tampered(anchor_hex=" " + document["anchor_hex"]),
        tampered(anchor_hex="zz"),
        tampered(anchor_hex=""),
        tampered(inputs="not-an-object"),
        tampered_inputs(chain_id="tensorpow-devnet"),
        tampered_inputs(era_marker="tensorpow-2025"),
        tampered_inputs(whitepaper_hash="11" * 32),
        tampered_inputs(whitepaper_hash="11" * 31),
        tampered_inputs(whitepaper_hash="AA" * 32),
        tampered_inputs(empty_utxo_root="11" * 32),
        tampered_inputs(initial_shard_tree_root="11" * 32),
        tampered_inputs(initial_fee_floor_root="11" * 32),
        tampered_inputs(founder_pubkey_hash=7),
        {key: value for key, value in document.items() if key != "anchor_hash"},
    ]
    for bad in bad_documents:
        with pytest.raises(GenesisError):
            artifact_from_json(bad)
    # Another network's inputs never verify against this network's anchor.
    other = build_genesis_artifact(_genesis_inputs(GENESIS_CHAIN_ID_MAINNET))
    with pytest.raises(GenesisError):
        GenesisArtifact(inputs=other.inputs, anchor=artifact.anchor)
    with pytest.raises(GenesisError):
        GenesisArtifact(inputs=artifact.inputs, anchor=_anchor())
