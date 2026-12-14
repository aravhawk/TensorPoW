"""Audit tests for the node's pending-anchor buffer and duplicate handling.

The pending buffer is local policy, not consensus, but it must stay consistent: an
anchor that is refused must leave the buffer exactly as it found it, and resubmitting
something already held or stored must not change any accounting.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import tensorpow.node.node as node_module
from tensorpow.node import TensorPowNode
from tests.unit.test_node import (
    _anchor,
    _anchor_many,
    _canonical_anchor,
    _coinbase_tx,
    _fruit,
    _genesis_anchor,
    _node,
)
from tests.unit.test_node_pending_anchors import _held, _phantom, _phantom_anchor


def _pending_index(node: TensorPowNode) -> dict[bytes, set[bytes]]:
    return {fruit_hash: set(waiting) for fruit_hash, waiting in node._pending_by_fruit.items()}


def test_refused_anchor_does_not_evict_held_anchors_on_the_way(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newcomer that needs two evictions but only outranks one must change nothing."""

    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(93).to_bytes(),), latest_anchor=genesis.block_hash())
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(fruit)
        a1 = _canonical_anchor(
            node, (fruit.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=3
        )
        assert node.process_anchor(a1)

        # Held: one low-work anchor (height 1) and one higher-work anchor (height 2).
        low = _phantom_anchor(0x61, parent_anchor=genesis.block_hash(), timestamp_ms=4)
        high = _phantom_anchor(
            0x62,
            parent_anchor=a1.block_hash(),
            timestamp_ms=5,
            utxo_state_root=node.utxo_set.merkle_root(),
        )
        assert node.process_anchor(low).pending
        assert node.process_anchor(high).pending
        held_bytes = low.body_size_bytes() + high.body_size_bytes()
        assert node._pending_anchor_bytes == held_bytes
        index_before = _pending_index(node)
        original_waiters = node._pending_by_fruit.copy()

        # A larger height-1 anchor: evicting ``low`` (equal work) is not enough to fit
        # it, and ``high`` outranks it, so it must be refused.
        big = _anchor_many(
            (_phantom(0x63), _phantom(0x64)),
            parent_anchor=genesis.block_hash(),
            parent_candidate_hashes=(_phantom(0x63),),
            timestamp_ms=6,
        )
        assert big.body_size_bytes() > low.body_size_bytes()
        monkeypatch.setattr(node_module, "MAX_PENDING_ANCHOR_BYTES", held_bytes)

        refused = node.process_anchor(big)

        assert not refused.accepted and not refused.pending
        assert refused.reason == node_module.REASON_ANCHOR_PENDING_FULL
        assert _held(node) == [low.block_hash(), high.block_hash()]
        assert node._pending_anchor_bytes == held_bytes
        assert _pending_index(node) == index_before
        # Refusal must leave the existing index in place without rebuilding its sets.
        for fruit_hash, waiting in original_waiters.items():
            assert node._pending_by_fruit[fruit_hash] is waiting
    finally:
        node.close()


def test_resubmitting_a_held_anchor_does_not_double_count_it(tmp_path: Path) -> None:
    genesis = _genesis_anchor()
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        held = _phantom_anchor(0x71, parent_anchor=genesis.block_hash(), timestamp_ms=2)
        assert node.process_anchor(held).pending
        index_before = _pending_index(node)

        again = node.process_anchor(held)

        assert not again.accepted and not again.pending
        assert again.reason == "duplicate_pending_anchor"
        assert _held(node) == [held.block_hash()]
        assert node._pending_anchor_bytes == held.body_size_bytes()
        assert _pending_index(node) == index_before
    finally:
        node.close()


def test_duplicate_fruit_and_anchor_are_rejected_without_changing_state(
    tmp_path: Path,
) -> None:
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(94).to_bytes(),), latest_anchor=genesis.block_hash())
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(fruit)
        anchor = _canonical_anchor(
            node, (fruit.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=3
        )
        assert node.process_anchor(anchor)
        status_before = node.status()
        root_before = node.utxo_set.merkle_root()

        assert node.process_fruit(fruit).reason == "duplicate_fruit"
        assert node.process_anchor(anchor).reason == "duplicate_anchor"
        assert node.process_anchor(genesis).reason == "genesis_not_first"

        assert node.status() == status_before
        assert node.utxo_set.merkle_root() == root_before
        assert _held(node) == []
    finally:
        node.close()


def test_fruit_arrival_clears_the_waiting_index_for_a_connected_anchor(
    tmp_path: Path,
) -> None:
    """Connecting a held anchor leaves no stale entry in either pending index."""

    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(95).to_bytes(),), latest_anchor=genesis.block_hash())
    reference = _node(tmp_path / "reference")
    node = _node(tmp_path / "node")
    try:
        assert reference.process_anchor(genesis)
        assert reference.process_fruit(fruit)
        anchor = _canonical_anchor(
            reference,
            (fruit.block_hash(),),
            parent_anchor=genesis.block_hash(),
            timestamp_ms=3,
        )
        assert reference.process_anchor(anchor)

        assert node.process_anchor(genesis)
        assert node.process_anchor(anchor).pending
        assert _pending_index(node) == {fruit.block_hash(): {anchor.block_hash()}}
        assert node.process_fruit(fruit)

        assert _held(node) == []
        assert _pending_index(node) == {}
        assert node._pending_anchor_bytes == 0
        assert node.status() == reference.status()
        assert node.utxo_set.merkle_root() == reference.utxo_set.merkle_root()
    finally:
        node.close()
        reference.close()


def _persisted_active_state(
    node: TensorPowNode,
) -> tuple[bytes | None, int, dict[bytes, bytes], dict[bytes, bytes]]:
    """Return what the store says the active chain is (tip, height, UTXOs, claims)."""

    return (
        node.store.get(node_module.COLUMN_DAG, node_module.ANCHOR_TIP_KEY),
        node._anchor_height(),
        dict(node.store.items(node_module.COLUMN_UTXO)),
        dict(
            node.store.items_with_prefix(
                node_module.COLUMN_DAG, node_module.FRUIT_COINBASE_CLAIMED_PREFIX
            )
        ),
    )


def test_reorg_leaves_the_same_persisted_state_as_never_having_been_on_the_old_branch(
    tmp_path: Path,
) -> None:
    """Rollback is symmetric with apply: no stale UTXO or coinbase claim survives."""

    genesis = _genesis_anchor()
    old_fruit = _fruit((_coinbase_tx(41).to_bytes(),), latest_anchor=genesis.block_hash())
    old_anchor = _anchor(old_fruit.block_hash(), parent_anchor=genesis.block_hash())
    side_fruit = _fruit(
        (_coinbase_tx(42).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=old_fruit.block_hash(),
        timestamp_ms=2,
        nonce=42,
    )
    side_anchor = _anchor(
        side_fruit.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=3
    )
    side_child_fruit = _fruit(
        (_coinbase_tx(43).to_bytes(),),
        latest_anchor=side_anchor.block_hash(),
        parent_selected=side_fruit.block_hash(),
        timestamp_ms=4,
        nonce=43,
    )

    reorged = _node(tmp_path / "reorged")
    direct = _node(tmp_path / "direct")
    try:
        # ``reorged`` activates the old branch first, then switches to the side branch.
        assert reorged.process_anchor(genesis)
        assert reorged.process_fruit(old_fruit)
        assert reorged.process_anchor(old_anchor)
        assert reorged.process_fruit(side_fruit)
        assert reorged.process_anchor(side_anchor)
        assert reorged.process_fruit(side_child_fruit)
        side_child_anchor = _canonical_anchor(
            reorged,
            (side_child_fruit.block_hash(),),
            parent_anchor=side_anchor.block_hash(),
            timestamp_ms=5,
        )
        assert reorged.process_anchor(side_child_anchor)

        # ``direct`` builds the side branch first; the old anchor arrives as a loser.
        assert direct.process_anchor(genesis)
        assert direct.process_fruit(old_fruit)
        assert direct.process_fruit(side_fruit)
        assert direct.process_anchor(side_anchor)
        assert direct.process_fruit(side_child_fruit)
        assert direct.process_anchor(side_child_anchor)
        before_loser = _persisted_active_state(direct)
        assert direct.process_anchor(old_anchor)
        assert _persisted_active_state(direct) == before_loser

        expected = _persisted_active_state(direct)
        assert expected[0] == side_child_anchor.block_hash()
        assert expected[1] == 2
        assert _persisted_active_state(reorged) == expected
        assert reorged.utxo_set.merkle_root() == direct.utxo_set.merkle_root()
        expected_root = direct.utxo_set.merkle_root()
    finally:
        reorged.close()
        direct.close()

    # The reorged node's on-disk state alone reproduces the same active chain.
    reopened = _node(tmp_path / "reorged")
    try:
        assert _persisted_active_state(reopened) == expected
        assert reopened.utxo_set.merkle_root() == expected_root
    finally:
        reopened.close()


def test_future_drift_limit_is_inclusive_and_too_new_blocks_are_accepted_later(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A block one millisecond past the drift limit is refused now, not forever."""

    clock = [1_000_000]
    monkeypatch.setattr(node_module, "_now_ms", lambda: clock[0])
    limit = clock[0] + node_module.MAX_FUTURE_DRIFT_MS
    genesis = _genesis_anchor()
    at_limit = _fruit(
        (_coinbase_tx(51).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        timestamp_ms=limit,
        nonce=51,
    )
    past_limit = _fruit(
        (_coinbase_tx(52).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        timestamp_ms=limit + 1,
        nonce=52,
    )
    too_new_anchor = _anchor(
        at_limit.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=limit + 1
    )
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(at_limit)

        assert node.process_fruit(past_limit).reason == "fruit_time_too_new"
        refused = node.process_anchor(too_new_anchor)
        assert not refused.accepted and not refused.pending
        assert refused.reason == "anchor_time_too_new"
        assert node.get_block(past_limit.block_hash()) is None
        assert node.get_block(too_new_anchor.block_hash()) is None
        assert _held(node) == []
        assert node._anchor_height() == 0

        clock[0] += 1
        assert node.process_anchor(too_new_anchor)
        assert node.process_fruit(past_limit)
        assert node._anchor_height() == 1
    finally:
        node.close()
