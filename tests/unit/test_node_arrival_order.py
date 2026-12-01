"""Honest nodes must converge whatever order they receive the same fruits and anchors in.

Regression for the PR #11 dual-review blockers: fruit admission used to read the
receiving node's *current* state (active UTXO set, "has any fruit been stored yet"), so
two honest nodes that saw identical blocks in different orders could disagree about a
fruit forever and then fork on every anchor that covers it.
"""

from __future__ import annotations

from collections.abc import Sequence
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
    then A3 (``missing_covered_fruit``) forever, while node A accepted both.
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

    prefix: list[Block] = [genesis, f0, a1, f1]
    orders: dict[str, list[Block]] = {
        "f2-before-a2": [*prefix, f2, a2, a3],
        "f2-after-a2": [*prefix, a2, f2, a3],
        "a3-before-f2": [*prefix, a2, a3, f2, a3],
    }
    views = {}
    for name, order in orders.items():
        node = _node(tmp_path / name)
        try:
            results = _deliver(node, order)
            if name == "a3-before-f2":
                # A covered fruit that has not arrived yet is a temporary dependency
                # miss; once it arrives the same anchor is accepted.
                assert results[5].reason == "missing_covered_fruit"
                del results[5]
            assert all(result.accepted for result in results), (name, results)
            views[name] = _consensus_view(node)
            # T was applied exactly once: one payee output, F2's copy is inert.
            assert len(node.utxo_set.by_owner(payee.pubkey_hash())) == 1
        finally:
            node.close()

    assert set(views.values()) == {expected}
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
    orders: dict[str, list[Block]] = {
        "honest-first": [genesis, honest, rival, a1, a2],
        "rival-first": [genesis, rival, honest, a1, a2],
        "rival-after-anchor": [genesis, honest, a1, rival, a2],
    }
    views = {}
    for name, order in orders.items():
        node = _node(tmp_path / name)
        try:
            results = _deliver(node, order)
            assert all(result.accepted for result in results), (name, results)
            assert node.process_fruit(late_root).reason == "genesis_fruit_parent_not_first"
            assert node.get_block(late_root.block_hash()) is None
            assert set(node._stored_fruit_hashes()) == {honest.block_hash(), rival.block_hash()}
            views[name] = _consensus_view(node)
        finally:
            node.close()

    assert set(views.values()) == {expected}
    assert expected[0] == a2.block_hash()
    assert {honest.block_hash(), rival.block_hash()} <= expected[2]
