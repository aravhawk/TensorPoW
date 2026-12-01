"""Honest nodes must converge whatever order they receive the same fruits and anchors in.

Regression for the PR #11 dual-review blockers: fruit admission used to read the
receiving node's *current* state (active UTXO set, "has any fruit been stored yet"), so
two honest nodes that saw identical blocks in different orders could disagree about a
fruit forever and then fork on every anchor that covers it. An anchor that arrived
before one of its covered fruits was also dropped for good, so a node that saw A3
before F2 stayed behind one that saw F2 first.

Every order below delivers each block exactly once; nothing is redelivered or retried
by the test. The orders range over every interleaving in which an anchor arrives after
its parent anchor and a fruit after the blocks its own header names (parents, latest
anchor and that anchor's covered fruits). Which covered fruits arrive before or after
the anchors covering them is left completely free.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import pytest

import tensorpow.consensus.rewards as rewards_module
from tensorpow.chain.blocks import Anchor, Fruit
from tensorpow.node import TensorPowNode
from tensorpow.node.node import ANCHOR_TIP_KEY, NodeResult
from tensorpow.pow.challenge import GENESIS_PARENT_HASH
from tensorpow.state.utxo import TEMPLATE_PKH
from tensorpow.storage import COLUMN_DAG
from tensorpow.tx.transaction import Output, Transaction
from tensorpow.wallet import Wallet
from tests.unit.test_node import (
    _canonical_anchor,
    _coinbase_tx,
    _fruit,
    _genesis_anchor,
    _node,
)

type Block = Fruit | Anchor


def _deliver(node: TensorPowNode, blocks: Sequence[Block]) -> list[NodeResult]:
    results: list[NodeResult] = []
    for block in blocks:
        if isinstance(block, Fruit):
            results.append(node.process_fruit(block))
        else:
            results.append(node.process_anchor(block))
    return results


def _deliver_once_and_check(node: TensorPowNode, name: str, blocks: Sequence[Block]) -> None:
    """Deliver each block exactly once; every block must end up stored, none pending."""

    assert len({block.block_hash() for block in blocks}) == len(blocks)
    results = _deliver(node, blocks)
    for block, result in zip(blocks, results, strict=True):
        # An anchor that is early for its covered fruits is held, never rejected.
        assert result.accepted or (
            isinstance(block, Anchor)
            and result.pending
            and result.reason == "missing_covered_fruit"
        ), (name, result)
    assert node._pending_anchors == {}, name
    for block in blocks:
        assert node.get_block(block.block_hash()) == block.serialize(), name


def _orders(
    blocks: Mapping[str, Block],
    after: Mapping[str, frozenset[str]],
) -> Iterator[tuple[str, list[Block]]]:
    """Yield every arrival order of ``blocks`` respecting ``after`` (a partial order)."""

    def extend(prefix: list[str]) -> Iterator[list[str]]:
        if len(prefix) == len(blocks):
            yield prefix
            return
        for name in blocks:
            if name not in prefix and after.get(name, frozenset()) <= set(prefix):
                yield from extend([*prefix, name])

    for names in extend([]):
        yield ",".join(names), [blocks[name] for name in names]


def _consensus_view(node: TensorPowNode) -> tuple[bytes, bytes, frozenset[bytes], frozenset[bytes]]:
    """Return (selected anchor tip, UTXO root, covered-fruit closure, claimed fruits)."""

    tip = node.store.get(COLUMN_DAG, ANCHOR_TIP_KEY)
    assert tip is not None
    state = node._rebuild_anchor_branch_state(tip)
    assert state is not None
    assert state.utxo_set.merkle_root() == node.utxo_set.merkle_root()
    return (
        tip,
        node.utxo_set.merkle_root(),
        frozenset(state.covered_closure),
        frozenset(state.claimed_fruits),
    )


def test_same_mempool_tx_in_concurrent_fruits_converges_in_any_arrival_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude's F1/F2/A2/A3 reproduction: F1 and F2 both carry mempool tx T.

    A2 covers F1 and A3 covers F2. Node A receives F2 before A2, node B after it. Before
    the fix node B rejected F2 (``missing_input`` against its post-A2 active state) and
    then A3 (``missing_covered_fruit``) forever, while node A accepted both. Codex's
    follow-up: a node receiving A3 before F2 also dropped A3 for good. A3 is now held
    and connected when F2 arrives, so all 32 delivery orders reach the same state.
    """

    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 1)
    payer = Wallet.recover("71" * 32)
    payee = Wallet.recover("72" * 32)
    genesis = _genesis_anchor()
    builder = _node(tmp_path / "builder")
    try:
        assert builder.process_anchor(genesis)
        funding = Transaction.coinbase((Output(10_000, TEMPLATE_PKH, payload=payer.pubkey_hash()),))
        f0 = _fruit((funding.to_bytes(),), latest_anchor=genesis.block_hash(), nonce=70)
        assert builder.process_fruit(f0)
        a1 = _canonical_anchor(
            builder, (f0.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=2
        )
        assert builder.process_anchor(a1)

        (coin,) = builder.utxo_set.by_owner(payer.pubkey_hash())
        tx = payer.create_signed_transaction(
            utxos=(coin,),
            recipient_address=payee.address,
            amount_matoms=9_000,
            fee_matoms=1_000,
            current_height=coin.lockheight,
        )
        f1 = _fruit(
            (_coinbase_tx(71).to_bytes(), tx.to_bytes()),
            latest_anchor=a1.block_hash(),
            parent_selected=f0.block_hash(),
            timestamp_ms=3,
            nonce=71,
        )
        f2 = _fruit(
            (_coinbase_tx(72).to_bytes(), tx.to_bytes()),
            latest_anchor=a1.block_hash(),
            parent_selected=f0.block_hash(),
            timestamp_ms=4,
            nonce=72,
        )
        assert builder.process_fruit(f1)
        assert builder.process_fruit(f2)
        a2 = _canonical_anchor(
            builder, (f1.block_hash(),), parent_anchor=a1.block_hash(), timestamp_ms=5
        )
        assert builder.process_anchor(a2)
        a3 = _canonical_anchor(
            builder, (f2.block_hash(),), parent_anchor=a2.block_hash(), timestamp_ms=6
        )
        assert builder.process_anchor(a3)
        expected = _consensus_view(builder)
    finally:
        builder.close()

    blocks: dict[str, Block] = {
        "G": genesis,
        "F0": f0,
        "A1": a1,
        "F1": f1,
        "F2": f2,
        "A2": a2,
        "A3": a3,
    }
    # Anchors after their parent anchor; fruits after the blocks their header names.
    # A1 covers F0, A2 covers F1 and A3 covers F2 with no ordering constraint at all.
    fruit_deps = frozenset({"F0", "A1"})
    after = {
        "F0": frozenset({"G"}),
        "A1": frozenset({"G"}),
        "F1": fruit_deps,
        "F2": fruit_deps,
        "A2": frozenset({"A1"}),
        "A3": frozenset({"A2"}),
    }
    orders = dict(_orders(blocks, after))
    # Includes the reported split: A2 and A3 both before F2 (and before F1).
    assert "G,F0,A1,F1,A2,A3,F2" in orders
    assert "G,A1,F0,A2,A3,F2,F1" in orders
    views = {}
    for index, (name, order) in enumerate(orders.items()):
        node = _node(tmp_path / f"order-{index}")
        try:
            _deliver_once_and_check(node, name, order)
            views[name] = _consensus_view(node)
            # T was applied exactly once: one payee output, F2's copy is inert.
            assert len(node.utxo_set.by_owner(payee.pubkey_hash())) == 1, name
        finally:
            node.close()

    assert len(views) == len(orders) > 10
    assert {name for name, view in views.items() if view != expected} == set()
    tip, _root, covered, claimed = expected
    assert tip == a3.block_hash()
    assert {f1.block_hash(), f2.block_hash()} <= covered
    assert f2.block_hash() in claimed


def test_competing_first_fruits_converge_in_any_arrival_order(tmp_path: Path) -> None:
    """Codex: a genesis-parent fruit used to be rejected once *any* fruit was stored.

    Two nodes receiving competing first fruits in opposite orders then disagreed
    permanently. The rule is now judged from committed data only: a root fruit is
    valid while its named anchor branch has covered no fruit.
    """

    genesis = _genesis_anchor()
    honest = _fruit(
        (_coinbase_tx(80).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=GENESIS_PARENT_HASH,
        timestamp_ms=1,
        nonce=80,
    )
    rival = _fruit(
        (_coinbase_tx(81).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=GENESIS_PARENT_HASH,
        timestamp_ms=2,
        nonce=81,
    )
    builder = _node(tmp_path / "builder")
    try:
        assert all(_deliver(builder, [genesis, honest, rival]))
        a1 = _canonical_anchor(
            builder, (honest.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=3
        )
        assert builder.process_anchor(a1)
        a2 = _canonical_anchor(
            builder, (rival.block_hash(),), parent_anchor=a1.block_hash(), timestamp_ms=4
        )
        assert builder.process_anchor(a2)
        expected = _consensus_view(builder)
    finally:
        builder.close()

    # A root fruit naming an anchor that already covers fruits is invalid everywhere.
    late_root = _fruit(
        (_coinbase_tx(82).to_bytes(),),
        latest_anchor=a1.block_hash(),
        parent_selected=GENESIS_PARENT_HASH,
        timestamp_ms=5,
        nonce=82,
    )
    blocks: dict[str, Block] = {
        "G": genesis,
        "HONEST": honest,
        "RIVAL": rival,
        "A1": a1,
        "A2": a2,
    }
    after = {
        "HONEST": frozenset({"G"}),
        "RIVAL": frozenset({"G"}),
        "A1": frozenset({"G"}),
        "A2": frozenset({"A1"}),
    }
    orders = dict(_orders(blocks, after))
    assert "G,A1,A2,RIVAL,HONEST" in orders
    views = {}
    for index, (name, order) in enumerate(orders.items()):
        node = _node(tmp_path / f"order-{index}")
        try:
            _deliver_once_and_check(node, name, order)
            assert node.process_fruit(late_root).reason == "genesis_fruit_parent_not_first"
            assert node.get_block(late_root.block_hash()) is None
            assert set(node._stored_fruit_hashes()) == {honest.block_hash(), rival.block_hash()}
            views[name] = _consensus_view(node)
        finally:
            node.close()

    assert len(views) == len(orders) == 12
    assert {name for name, view in views.items() if view != expected} == set()
    assert expected[0] == a2.block_hash()
    assert {honest.block_hash(), rival.block_hash()} <= expected[2]
