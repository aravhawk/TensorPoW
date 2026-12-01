"""Anchors that arrive before their covered fruits are held in a bounded buffer.

An anchor whose PoW and fruit-independent checks pass but which names covered fruits
not stored yet (directly or through a held parent anchor) is held and connected once
the fruits arrive. The buffer is capped by count and bytes; anything failing another
check is rejected outright, never held.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import tensorpow.node.node as node_module
from tensorpow.chain.blocks import Anchor
from tensorpow.crypto.hash import HASH_LEN_BYTES
from tensorpow.genesis import GENESIS_CHAIN_ID_TESTNET
from tensorpow.node import TensorPowConfig, TensorPowNode
from tensorpow.pow.challenge import GENESIS_PARENT_HASH, PowHeader
from tensorpow.pow.kernel import FRUIT_TARGET_LE, Backend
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


def _phantom_anchor(seed: int, *, parent_anchor: bytes, timestamp_ms: int) -> Anchor:
    return _anchor(_phantom(seed), parent_anchor=parent_anchor, timestamp_ms=timestamp_ms)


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
        high = [
            _phantom_anchor(0x50 + i, parent_anchor=a1.block_hash(), timestamp_ms=4 + i)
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


def test_held_anchor_failing_full_validation_is_dropped_with_descendants(
    tmp_path: Path,
) -> None:
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(93).to_bytes(),), latest_anchor=genesis.block_hash())
    bad_root = _anchor(
        fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        timestamp_ms=2,
        utxo_state_root=bytes([0x01]) * HASH_LEN_BYTES,
    )
    child = _phantom_anchor(0x27, parent_anchor=bad_root.block_hash(), timestamp_ms=3)
    node = _node(tmp_path / "node")
    try:
        assert node.process_anchor(genesis)
        assert node.process_anchor(bad_root).pending
        assert node.process_anchor(child).pending
        assert node.process_fruit(fruit)
        assert node.get_block(bad_root.block_hash()) is None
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
