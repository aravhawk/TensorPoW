"""Graphene relay with unrelated transactions in the receiver's mempool."""

from tensorpow.net.graphene import announce_fruit, reconstruct_fruit
from tests.unit.test_graphene import _fruit, _mempool, _relay_tx


def test_reconstructs_fruit_despite_unrelated_bloom_hits() -> None:
    txs = tuple(_relay_tx(seed) for seed in range(32))
    fruit = _fruit(tuple(tx.to_bytes() for tx in txs[:8]))

    assert reconstruct_fruit(announce_fruit(fruit), _mempool(txs)) == fruit
