"""Anchors that arrive before their covered fruits are held in a bounded buffer.

An anchor whose PoW and fruit-independent checks pass but which names covered fruits
not stored yet (directly or through a held parent anchor) is held and connected once
the fruits arrive. The buffer is capped by count and bytes; anything failing another
check is rejected outright, never held. In particular ``utxo_state_root``, the anchor
reward pool and the set of already-claimed fruit coinbases all depend only on the
parent's post-state, so they are checked before holding whenever the parent is
connected, and as soon as a held parent connects otherwise.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import tensorpow.node.node as node_module
from tensorpow.chain.blocks import Anchor
from tensorpow.consensus.anchor_daa import ANCHOR_INITIAL_TARGET_LE
from tensorpow.consensus.rewards import interval_subsidy_matoms, reward_pools
from tensorpow.crypto.hash import HASH_LEN_BYTES
from tensorpow.genesis import GENESIS_CHAIN_ID_TESTNET
from tensorpow.node import TensorPowConfig, TensorPowNode
from tensorpow.pow.challenge import GENESIS_PARENT_HASH, PowHeader
from tensorpow.pow.kernel import FRUIT_TARGET_LE, Backend
from tensorpow.state.utxo import EMPTY_UTXO_ROOT, TEMPLATE_PKH
from tensorpow.tx.transaction import Output
from tests.unit.test_node import (
    _anchor,
    _anchor_many,
    _canonical_anchor,
    _coinbase_tx,
    _fruit,
    _genesis_anchor,
    _node,
)


def _node_with_verifier(data_dir: Path, verdict: bool, calls: list[bytes]) -> TensorPowNode:
    def verifier(_header: PowHeader, target: bytes, _backend: Backend) -> bool:
        calls.append(target)
        return verdict

    return TensorPowNode(
        TensorPowConfig(
            data_dir=data_dir,
            chain_id=GENESIS_CHAIN_ID_TESTNET,
            expected_genesis_hash=_genesis_anchor().block_hash(),
        ),
        pow_verifier=verifier,
    )


def _phantom(seed: int) -> bytes:
    """A covered-fruit hash that never arrives."""

    return bytes([seed]) * HASH_LEN_BYTES


def _phantom_anchor(
    seed: int,
    *,
    parent_anchor: bytes,
    timestamp_ms: int,
    utxo_state_root: bytes = EMPTY_UTXO_ROOT,
    anchor_reward_outputs: tuple[Output, ...] = (),
) -> Anchor:
    return _anchor(
        _phantom(seed),
        parent_anchor=parent_anchor,
        timestamp_ms=timestamp_ms,
        utxo_state_root=utxo_state_root,
        anchor_reward_outputs=anchor_reward_outputs,
    )


def _overclaim(
    anchor_height: int,
    minted_supply: int,
    *,
    anchor_target: bytes = ANCHOR_INITIAL_TARGET_LE,
    fruit_count: int = 1,
) -> Output:
    """An anchor reward output one matom over the anchor pool at ``anchor_height``."""

    _fruit_pool, anchor_pool = reward_pools(
        fruit_count=fruit_count,
        interval_subsidy=interval_subsidy_matoms(anchor_height, minted_supply),
        anchor_target=anchor_target,
    )
    return Output(anchor_pool + 1, TEMPLATE_PKH, payload=bytes([0x77]) * HASH_LEN_BYTES)


_WRONG_ROOT = bytes([0x01]) * HASH_LEN_BYTES


def _held(node: TensorPowNode) -> list[bytes]:
    return list(node._pending_anchors)


def test_held_anchor_chain_connects_when_covered_fruits_arrive_once(tmp_path: Path) -> None:
    genesis = _genesis_anchor()
    honest = _fruit(
        (_coinbase_tx(90).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=GENESIS_PARENT_HASH,
        timestamp_ms=1,
        nonce=90,
    )
    rival = _fruit(
        (_coinbase_tx(91).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=GENESIS_PARENT_HASH,
        timestamp_ms=2,
        nonce=91,
    )
    builder = _node(tmp_path / "builder")
    try:
        assert builder.process_anchor(genesis)
        assert builder.process_fruit(honest)
        assert builder.process_fruit(rival)
        a1 = _canonical_anchor(
            builder, (honest.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=3
        )
        assert builder.process_anchor(a1)
        a2 = _canonical_anchor(
            builder, (rival.block_hash(),), parent_anchor=a1.block_hash(), timestamp_ms=4
        )
        assert builder.process_anchor(a2)
        expected_root = builder.utxo_set.merkle_root()
    finally:
        builder.close()

    anchor_pow_checks: list[bytes] = []
    node = _node_with_verifier(tmp_path / "node", True, anchor_pow_checks)
    try:
        assert node.process_anchor(genesis)

        held_a1 = node.process_anchor(a1)
        assert (held_a1.accepted, held_a1.pending, held_a1.reason) == (
            False,
            True,
            "missing_covered_fruit",
        )
        assert held_a1.object_hash == a1.block_hash()
        # A2's own covered fruit is missing too, and its parent is only held.
        held_a2 = node.process_anchor(a2)
        assert held_a2.pending and held_a2.reason == "missing_covered_fruit"
        assert _held(node) == [a1.block_hash(), a2.block_hash()]
        anchor_checks_before = [t for t in anchor_pow_checks if t != FRUIT_TARGET_LE]
        assert len(anchor_checks_before) == 2

        # A2's fruit arrives first: A2 still waits for its held parent.
        assert node.process_fruit(rival)
        assert node.get_block(a2.block_hash()) is None
        assert node._pending_anchors[a2.block_hash()].missing_fruits == set()

        # A1's fruit arrives: A1 connects, then A2 connects, without any redelivery.
        assert node.process_fruit(honest)
        assert _held(node) == []
        assert node._pending_by_fruit == {}
        assert node._pending_anchor_bytes == 0
        assert node.get_block(a1.block_hash()) == a1.serialize()
        assert node.get_block(a2.block_hash()) == a2.serialize()
        assert node.store.get(node_module.COLUMN_DAG, node_module.ANCHOR_TIP_KEY) == (
            a2.block_hash()
        )
        assert node.utxo_set.merkle_root() == expected_root
        # Held anchors were PoW-verified once, on arrival; retries do not re-verify.
        assert [t for t in anchor_pow_checks if t != FRUIT_TARGET_LE] == anchor_checks_before
    finally:
        node.close()


def test_pending_buffer_is_bounded_by_count_evicting_earliest_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node_module, "MAX_PENDING_ANCHORS", 3)
    genesis = _genesis_anchor()
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        flood = [
            _phantom_anchor(0x60 + i, parent_anchor=genesis.block_hash(), timestamp_ms=2 + i)
            for i in range(20)
        ]
        for anchor in flood:
            result = node.process_anchor(anchor)
            assert result.pending, result
            assert len(node._pending_anchors) <= 3
        # Equal work (same parent): the earliest held are evicted first.
        assert _held(node) == [anchor.block_hash() for anchor in flood[-3:]]
        assert set(node._pending_by_fruit) == {_phantom(0x60 + i) for i in range(17, 20)}
        assert node._pending_anchor_bytes == sum(a.body_size_bytes() for a in flood[-3:])
    finally:
        node.close()


def test_pending_buffer_is_bounded_by_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    genesis = _genesis_anchor()
    flood = [
        _phantom_anchor(0x30 + i, parent_anchor=genesis.block_hash(), timestamp_ms=2 + i)
        for i in range(6)
    ]
    body = flood[0].body_size_bytes()
    assert all(anchor.body_size_bytes() == body for anchor in flood)
    monkeypatch.setattr(node_module, "MAX_PENDING_ANCHOR_BYTES", 2 * body + body // 2)
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        for anchor in flood:
            assert node.process_anchor(anchor).pending
            assert node._pending_anchor_bytes <= node_module.MAX_PENDING_ANCHOR_BYTES
        assert _held(node) == [anchor.block_hash() for anchor in flood[-2:]]
    finally:
        node.close()


def test_lower_work_anchor_is_refused_when_pending_buffer_is_full(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node_module, "MAX_PENDING_ANCHORS", 2)
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(92).to_bytes(),), latest_anchor=genesis.block_hash())
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(fruit)
        a1 = _canonical_anchor(
            node, (fruit.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=3
        )
        assert node.process_anchor(a1)
        a1_root = node.utxo_set.merkle_root()
        high = [
            _phantom_anchor(
                0x50 + i,
                parent_anchor=a1.block_hash(),
                timestamp_ms=4 + i,
                utxo_state_root=a1_root,
            )
            for i in range(3)
        ]
        assert node.process_anchor(high[0]).pending
        assert node.process_anchor(high[1]).pending

        low = _phantom_anchor(0x5F, parent_anchor=genesis.block_hash(), timestamp_ms=9)
        refused = node.process_anchor(low)
        assert not refused.accepted and not refused.pending
        assert refused.reason == node_module.REASON_ANCHOR_PENDING_FULL
        assert _held(node) == [high[0].block_hash(), high[1].block_hash()]

        # Equal work displaces the earliest-held entry.
        assert node.process_anchor(high[2]).pending
        assert _held(node) == [high[1].block_hash(), high[2].block_hash()]
    finally:
        node.close()


def test_eviction_drops_held_descendants_and_never_a_newcomers_ancestors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node_module, "MAX_PENDING_ANCHORS", 3)
    genesis = _genesis_anchor()
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        parent = _phantom_anchor(0x41, parent_anchor=genesis.block_hash(), timestamp_ms=2)
        child = _phantom_anchor(0x42, parent_anchor=parent.block_hash(), timestamp_ms=3)
        sibling = _phantom_anchor(0x43, parent_anchor=genesis.block_hash(), timestamp_ms=4)
        for anchor in (parent, child, sibling):
            assert node.process_anchor(anchor).pending

        # The grandchild's held ancestors are protected, so the sibling is evicted even
        # though the parent was held earlier with the same work.
        grandchild = _phantom_anchor(0x44, parent_anchor=child.block_hash(), timestamp_ms=5)
        assert node.process_anchor(grandchild).pending
        assert _held(node) == [parent.block_hash(), child.block_hash(), grandchild.block_hash()]

        # A new low-height anchor evicts the earliest lowest-work entry, the parent,
        # and its whole held subtree goes with it.
        cousin = _phantom_anchor(0x45, parent_anchor=genesis.block_hash(), timestamp_ms=6)
        assert node.process_anchor(cousin).pending
        assert _held(node) == [cousin.block_hash()]
        assert set(node._pending_by_fruit) == {_phantom(0x45)}
        assert node._pending_anchor_bytes == cousin.body_size_bytes()
    finally:
        node.close()


def test_only_missing_covered_fruit_failures_are_held(tmp_path: Path) -> None:
    genesis = _genesis_anchor()
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        stale = _phantom_anchor(
            0x21, parent_anchor=genesis.block_hash(), timestamp_ms=genesis.header.timestamp_ms
        )
        stale_result = node.process_anchor(stale)
        assert stale_result.reason == "anchor_time_not_increasing"
        assert not stale_result.pending

        orphan = _phantom_anchor(0x22, parent_anchor=_phantom(0x23), timestamp_ms=2)
        assert node.process_anchor(orphan).reason == "missing_anchor_parent"

        # A parent candidate that is neither stored nor a missing covered fruit.
        bad_candidate = _anchor_many(
            (_phantom(0x24),),
            parent_anchor=genesis.block_hash(),
            parent_candidate_hashes=(_phantom(0x25),),
        )
        assert node.process_anchor(bad_candidate).reason == "missing_parent_candidate"
        assert _held(node) == []
    finally:
        node.close()

    calls: list[bytes] = []
    no_pow = _node_with_verifier(tmp_path / "no-pow", False, calls)
    try:
        assert no_pow.process_anchor(genesis)
        unproven = _phantom_anchor(0x26, parent_anchor=genesis.block_hash(), timestamp_ms=2)
        result = no_pow.process_anchor(unproven)
        assert result.reason == "anchor_pow_invalid"
        assert not result.pending
        assert _held(no_pow) == []
    finally:
        no_pow.close()


def test_wrong_utxo_root_on_connected_parent_is_rejected_not_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node_module, "MAX_PENDING_ANCHORS", 1)
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(94).to_bytes(),), latest_anchor=genesis.block_hash())
    bad_root = _anchor(
        fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        timestamp_ms=2,
        utxo_state_root=_WRONG_ROOT,
    )
    bad_child = _phantom_anchor(0x29, parent_anchor=bad_root.block_hash(), timestamp_ms=3)
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)

        # The covered fruit is missing, but the root commits to genesis's post-state,
        # which is known: the anchor is rejected outright and never buffered.
        rejected = node.process_anchor(bad_root)
        assert (rejected.accepted, rejected.pending, rejected.reason) == (
            False,
            False,
            "bad_utxo_state_root",
        )
        assert _held(node) == []
        assert node._pending_by_fruit == {}
        assert node._pending_anchor_bytes == 0
        # Its child therefore has no parent to wait behind.
        orphan = node.process_anchor(bad_child)
        assert orphan.reason == "missing_anchor_parent" and not orphan.pending
        assert _held(node) == []

        # A valid waiting anchor fills the (one-slot) buffer; an equal-work bad-root
        # anchor must not evict it.
        waiting = _phantom_anchor(0x2A, parent_anchor=genesis.block_hash(), timestamp_ms=4)
        assert node.process_anchor(waiting).pending
        evictor = _phantom_anchor(
            0x2B,
            parent_anchor=genesis.block_hash(),
            timestamp_ms=5,
            utxo_state_root=_WRONG_ROOT,
        )
        refused = node.process_anchor(evictor)
        assert refused.reason == "bad_utxo_state_root" and not refused.pending
        assert _held(node) == [waiting.block_hash()]
        assert set(node._pending_by_fruit) == {_phantom(0x2A)}

        # The fruit arrives: nothing was held for it, and nothing connects.
        assert node.process_fruit(fruit)
        assert node.get_block(bad_root.block_hash()) is None
        assert _held(node) == [waiting.block_hash()]
        # A good anchor for the same fruit is still accepted normally.
        good = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=6)
        assert node.process_anchor(good)
    finally:
        node.close()


def test_held_child_with_wrong_root_is_dropped_when_its_parent_connects(
    tmp_path: Path,
) -> None:
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(95).to_bytes(),), latest_anchor=genesis.block_hash())
    parent = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=2)
    builder = _node(tmp_path / "builder")
    try:
        assert builder.process_anchor(genesis)
        assert builder.process_fruit(fruit)
        assert builder.process_anchor(parent)
        parent_root = builder.utxo_set.merkle_root()
    finally:
        builder.close()
    assert parent_root != _WRONG_ROOT

    # Both children still wait for their own (never-arriving) covered fruits when the
    # parent connects, so only the parent-state check can tell them apart.
    bad_child = _phantom_anchor(
        0x2C, parent_anchor=parent.block_hash(), timestamp_ms=3, utxo_state_root=_WRONG_ROOT
    )
    bad_grandchild = _phantom_anchor(
        0x2D, parent_anchor=bad_child.block_hash(), timestamp_ms=4, utxo_state_root=_WRONG_ROOT
    )
    good_child = _phantom_anchor(
        0x2E, parent_anchor=parent.block_hash(), timestamp_ms=5, utxo_state_root=parent_root
    )
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_anchor(parent).pending
        # With the parent only held, its post-state is unknown: the children are held.
        for anchor in (bad_child, bad_grandchild, good_child):
            assert node.process_anchor(anchor).pending
        assert _held(node) == [
            parent.block_hash(),
            bad_child.block_hash(),
            bad_grandchild.block_hash(),
            good_child.block_hash(),
        ]

        assert node.process_fruit(fruit)
        assert node.get_block(parent.block_hash()) == parent.serialize()
        # The wrong-root child and its held descendant are dropped on retry; the valid
        # child stays held for its own fruit, now with its parent-state checks done.
        assert _held(node) == [good_child.block_hash()]
        assert node._pending_anchors[good_child.block_hash()].parent_state_checked
        assert set(node._pending_by_fruit) == {_phantom(0x2E)}
        assert node._pending_anchor_bytes == good_child.body_size_bytes()
        assert node.get_block(bad_child.block_hash()) is None
        assert node.get_block(bad_grandchild.block_hash()) is None
    finally:
        node.close()


def test_anchor_reward_too_large_on_connected_parent_is_rejected_not_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node_module, "MAX_PENDING_ANCHORS", 1)
    genesis = _genesis_anchor()
    # Right root, but the reward exceeds the anchor pool, which depends only on the
    # parent's minted supply, the height, the target and the covered-fruit count.
    overclaim = _phantom_anchor(
        0x31,
        parent_anchor=genesis.block_hash(),
        timestamp_ms=2,
        anchor_reward_outputs=(_overclaim(1, 0),),
    )
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        rejected = node.process_anchor(overclaim)
        assert (rejected.accepted, rejected.pending, rejected.reason) == (
            False,
            False,
            "anchor_reward_too_large",
        )
        assert _held(node) == []
        assert node._pending_by_fruit == {}
        assert node._pending_anchor_bytes == 0

        # A valid waiting anchor fills the (one-slot) buffer; an equal-work overclaim
        # must not evict it.
        waiting = _phantom_anchor(0x32, parent_anchor=genesis.block_hash(), timestamp_ms=3)
        assert node.process_anchor(waiting).pending
        evictor = _phantom_anchor(
            0x33,
            parent_anchor=genesis.block_hash(),
            timestamp_ms=4,
            anchor_reward_outputs=(_overclaim(1, 0),),
        )
        refused = node.process_anchor(evictor)
        assert refused.reason == "anchor_reward_too_large" and not refused.pending
        assert _held(node) == [waiting.block_hash()]
        assert set(node._pending_by_fruit) == {_phantom(0x32)}
        assert node._pending_anchor_bytes == waiting.body_size_bytes()
    finally:
        node.close()


def test_already_claimed_fruit_on_connected_parent_is_rejected_not_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node_module, "MAX_PENDING_ANCHORS", 1)
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(96).to_bytes(),), latest_anchor=genesis.block_hash())
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(fruit)
        a1 = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=2)
        assert node.process_anchor(a1)
        a1_root = node.utxo_set.merkle_root()

        # Right root; one covered fruit is missing, but the other's coinbase was already
        # claimed by A1, which the parent's post-state records without any fruit body.
        reclaim = _anchor_many(
            (fruit.block_hash(), _phantom(0x34)),
            parent_anchor=a1.block_hash(),
            parent_candidate_hashes=(_phantom(0x34),),
            timestamp_ms=3,
            utxo_state_root=a1_root,
        )
        rejected = node.process_anchor(reclaim)
        assert (rejected.accepted, rejected.pending, rejected.reason) == (
            False,
            False,
            "fruit_coinbase_already_claimed",
        )
        assert _held(node) == []
        assert node._pending_by_fruit == {}
        assert node._pending_anchor_bytes == 0

        # A valid waiting anchor fills the (one-slot) buffer; an equal-work re-claim
        # must not evict it.
        waiting = _phantom_anchor(
            0x35, parent_anchor=a1.block_hash(), timestamp_ms=4, utxo_state_root=a1_root
        )
        assert node.process_anchor(waiting).pending
        evictor = _anchor_many(
            (fruit.block_hash(), _phantom(0x36)),
            parent_anchor=a1.block_hash(),
            parent_candidate_hashes=(_phantom(0x36),),
            timestamp_ms=5,
            utxo_state_root=a1_root,
        )
        refused = node.process_anchor(evictor)
        assert refused.reason == "fruit_coinbase_already_claimed" and not refused.pending
        assert _held(node) == [waiting.block_hash()]
        assert set(node._pending_by_fruit) == {_phantom(0x35)}
    finally:
        node.close()


def test_held_children_failing_reward_checks_are_dropped_when_parent_connects(
    tmp_path: Path,
) -> None:
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(97).to_bytes(),), latest_anchor=genesis.block_hash())
    parent = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=2)
    builder = _node(tmp_path / "builder")
    try:
        assert builder.process_anchor(genesis)
        assert builder.process_fruit(fruit)
        assert builder.process_anchor(parent)
        parent_root = builder.utxo_set.merkle_root()
        parent_state = builder._branch_state_view(parent.block_hash())
        assert parent_state is not None
        parent_minted = parent_state.minted_supply
        # The DAA moves the target after genesis; the child's pool uses its own target.
        child_height, child_target, _work = builder._anchor_position(
            _phantom_anchor(0x37, parent_anchor=parent.block_hash(), timestamp_ms=3)
        )
        assert child_height == 2 and child_target is not None
    finally:
        builder.close()

    # Every child still waits for its own (never-arriving) covered fruit when the
    # parent connects, and all carry the right root: only the reward checks against the
    # parent's post-state tell them apart.
    overclaim_child = _phantom_anchor(
        0x37,
        parent_anchor=parent.block_hash(),
        timestamp_ms=3,
        utxo_state_root=parent_root,
        anchor_reward_outputs=(_overclaim(2, parent_minted, anchor_target=child_target),),
    )
    overclaim_grandchild = _phantom_anchor(
        0x38, parent_anchor=overclaim_child.block_hash(), timestamp_ms=4
    )
    reclaim_child = _anchor_many(
        (fruit.block_hash(), _phantom(0x39)),
        parent_anchor=parent.block_hash(),
        parent_candidate_hashes=(_phantom(0x39),),
        timestamp_ms=5,
        utxo_state_root=parent_root,
    )
    good_child = _phantom_anchor(
        0x3A, parent_anchor=parent.block_hash(), timestamp_ms=6, utxo_state_root=parent_root
    )
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_anchor(parent).pending
        for anchor in (overclaim_child, overclaim_grandchild, reclaim_child, good_child):
            assert node.process_anchor(anchor).pending
        assert len(_held(node)) == 5

        assert node.process_fruit(fruit)
        assert node.get_block(parent.block_hash()) == parent.serialize()
        assert _held(node) == [good_child.block_hash()]
        assert node._pending_anchors[good_child.block_hash()].parent_state_checked
        assert set(node._pending_by_fruit) == {_phantom(0x3A)}
        assert node._pending_anchor_bytes == good_child.body_size_bytes()
    finally:
        node.close()


def test_held_anchor_failing_full_validation_is_dropped_with_descendants(
    tmp_path: Path,
) -> None:
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(93).to_bytes(),), latest_anchor=genesis.block_hash())
    # The root is right, but the fee floor depends on the covered fruits' load, so the
    # mismatch is only caught once the fruit arrives.
    bad_floor = _anchor(
        fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        timestamp_ms=2,
        fee_floor_matoms_per_kb=5,
    )
    child = _phantom_anchor(0x27, parent_anchor=bad_floor.block_hash(), timestamp_ms=3)
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_anchor(bad_floor).pending
        assert node.process_anchor(child).pending
        assert node.process_fruit(fruit)
        assert node.get_block(bad_floor.block_hash()) is None
        assert _held(node) == []
        assert node._pending_by_fruit == {}
        assert node._pending_anchor_bytes == 0
        # A good anchor for the same fruit is still accepted normally.
        good = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=4)
        assert node.process_anchor(good)
    finally:
        node.close()


def test_sync_from_clears_pending_anchors(tmp_path: Path) -> None:
    genesis = _genesis_anchor()
    source = _node(tmp_path / "source")
    target = _node(tmp_path / "target")
    try:
        assert source.process_anchor(genesis)
        assert target.process_anchor(genesis)
        held = _phantom_anchor(0x28, parent_anchor=genesis.block_hash(), timestamp_ms=2)
        assert target.process_anchor(held).pending
        target.sync_from(source)
        assert _held(target) == []
        assert target._pending_by_fruit == {}
        assert target._pending_anchor_bytes == 0
    finally:
        source.close()
        target.close()
