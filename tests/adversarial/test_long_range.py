"""Adversarial regression for long-range alternate-history attacks."""

from __future__ import annotations

from pathlib import Path

from tensorpow.consensus.finality import (
    FINALITY_ECONOMIC_BLUE_DEPTH,
    FinalityTier,
    blue_depth,
    finality_tier,
)
from tensorpow.consensus.ghostdag import DYNAMIC_K_MIN, BlockDAG, red_set
from tensorpow.node import TensorPowConfig, TensorPowNode
from tensorpow.pow.challenge import GENESIS_PARENT_HASH
from tests.adversarial._helpers import (
    ADVERSARY_FRUIT_WORK,
    ADVERSARY_REORG_COMPUTE_PCT_LIMIT,
    HONEST_FRUIT_WORK,
    anchor,
    coinbase_tx,
    fruit,
    genesis_anchor,
    h,
    trusted_adversarial_pow_verifier,
)


def test_late_alternate_history_cannot_replace_economic_fruit() -> None:
    dag = BlockDAG()
    genesis = h(1)
    dag.add_fruit(genesis, timestamp_ms=1)

    honest_tip = genesis
    honest_hashes: list[bytes] = []
    for index in range(2, 2 + FINALITY_ECONOMIC_BLUE_DEPTH + 4):
        honest_hash = h(index)
        dag.add_fruit(honest_hash, (honest_tip,), timestamp_ms=index, work=HONEST_FRUIT_WORK)
        honest_hashes.append(honest_hash)
        honest_tip = honest_hash
    protected_fruit = honest_hashes[0]

    assert finality_tier(dag, protected_fruit, honest_tip, DYNAMIC_K_MIN) is FinalityTier.ECONOMIC

    alternate_tip = genesis
    alternate_hashes: set[bytes] = set()
    for index in range(500, 514):
        alternate_hash = h(index)
        dag.add_fruit(
            alternate_hash,
            (alternate_tip,),
            timestamp_ms=index,
            work=ADVERSARY_FRUIT_WORK,
        )
        alternate_hashes.add(alternate_hash)
        alternate_tip = alternate_hash

    merge_tip = h(2_000)
    dag.add_fruit(merge_tip, (honest_tip, alternate_tip), timestamp_ms=700)

    honest_work = len(honest_hashes) * HONEST_FRUIT_WORK
    alternate_work = len(alternate_hashes) * ADVERSARY_FRUIT_WORK
    total_post_genesis_work = honest_work + alternate_work
    assert alternate_work * 100 < ADVERSARY_REORG_COMPUTE_PCT_LIMIT * total_post_genesis_work
    assert dag.ghostdag_data(merge_tip, DYNAMIC_K_MIN).selected_parent == honest_tip
    assert blue_depth(dag, protected_fruit, alternate_tip, DYNAMIC_K_MIN) == 0
    assert alternate_hashes <= red_set(dag, merge_tip, DYNAMIC_K_MIN)
    assert finality_tier(dag, protected_fruit, merge_tip, DYNAMIC_K_MIN) is FinalityTier.ECONOMIC


def test_node_judges_genesis_parent_fruits_from_committed_data(tmp_path: Path) -> None:
    """A root (genesis-parent) fruit is valid only while its named anchor covers nothing.

    The rule used to be "no fruit stored locally yet", which made the verdict depend on
    receipt order (see tests/unit/test_node_arrival_order.py). A late alternate history
    that names the genesis anchor is now a competing root the anchor chain and GHOSTDAG
    order (and outweigh); one that names an anchor which already covers fruits is invalid
    on every node.
    """

    genesis = genesis_anchor()
    node = TensorPowNode(
        TensorPowConfig(
            data_dir=tmp_path / "long-range-node",
            expected_genesis_hash=genesis.block_hash(),
        ),
        pow_verifier=trusted_adversarial_pow_verifier,
    )
    try:
        honest = fruit(
            (coinbase_tx(41).to_bytes(),),
            nonce=41,
            timestamp_ms=2,
            parent_selected=GENESIS_PARENT_HASH,
            latest_anchor=genesis.block_hash(),
        )
        honest_anchor = anchor(
            covered_fruit_hashes=(honest.block_hash(),),
            parent_anchor=genesis.block_hash(),
            timestamp_ms=3,
            nonce=43,
        )
        late_alternate = fruit(
            (coinbase_tx(42).to_bytes(),),
            nonce=42,
            timestamp_ms=1_000,
            parent_selected=GENESIS_PARENT_HASH,
            latest_anchor=honest_anchor.block_hash(),
        )
        competing_root = fruit(
            (coinbase_tx(44).to_bytes(),),
            nonce=44,
            timestamp_ms=1_001,
            parent_selected=GENESIS_PARENT_HASH,
            latest_anchor=genesis.block_hash(),
        )

        assert node.process_anchor(genesis)
        assert node.process_fruit(honest)
        assert node.process_anchor(honest_anchor)
        assert node.process_fruit(late_alternate).reason == "genesis_fruit_parent_not_first"
        assert node.get_block(late_alternate.block_hash()) is None
        # Naming the genesis anchor keeps a root fruit valid regardless of local state;
        # it cannot displace the covered honest fruit from the anchor chain.
        assert node.process_fruit(competing_root).accepted
        state = node._rebuild_anchor_branch_state(honest_anchor.block_hash())
        assert state is not None
        assert state.covered_closure == {honest.block_hash()}
    finally:
        node.close()
