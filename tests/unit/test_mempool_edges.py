"""Edge cases for mempool corruption, duplicates, conflicts, and eviction."""

from __future__ import annotations

from tensorpow.mempool import ROOT_SHARD_ID, Mempool
from tensorpow.state.utxo import UTXOSet
from tests.unit.test_mempool import _signed_tx, _utxo


def test_corrupted_and_trailing_bytes_are_rejected_as_malformed() -> None:
    utxo = _utxo(101, amount=1_000)
    raw = _signed_tx(utxo, fee=100).to_bytes()
    mempool = Mempool(utxo_view=UTXOSet((utxo,)))

    assert mempool.add_tx(raw[:-1]).reason == "malformed"
    assert mempool.add_tx(raw + b"\x00").reason == "malformed"
    assert mempool.add_tx(b"").reason == "malformed"
    assert len(mempool) == 0
    assert mempool.add_tx(raw).accepted


def test_conflict_is_rejected_until_original_is_removed() -> None:
    utxo = _utxo(102, amount=1_000)
    first = _signed_tx(utxo, fee=100)
    second = _signed_tx(utxo, fee=200)
    mempool = Mempool(utxo_view=UTXOSet((utxo,)))

    assert mempool.add_tx(first).accepted
    assert mempool.add_tx(second).reason == "conflict"
    assert not mempool.contains(second.tx_id())

    assert mempool.remove(first.tx_id()) == first
    assert mempool.add_tx(second).accepted
    assert mempool.add_tx(first).reason == "conflict"


def test_eviction_frees_outpoints_for_higher_fee_replacement() -> None:
    utxo = _utxo(103, amount=10_000)
    low = _signed_tx(utxo, fee=10)
    high = _signed_tx(utxo, fee=5_000)
    mempool = Mempool(utxo_view=UTXOSet((utxo,)))

    low_result = mempool.add_tx(low)
    assert low_result.accepted
    assert low_result.fee_rate_matoms_per_kb is not None
    floor = low_result.fee_rate_matoms_per_kb + 1

    assert mempool.evict_below_floor(ROOT_SHARD_ID, floor) == (low.tx_id(),)
    assert mempool.add_tx(low).reason == "below_fee_floor"
    assert mempool.add_tx(high).accepted
    assert mempool.select_for_fruit(ROOT_SHARD_ID) == [high]


def test_rejected_admission_leaves_no_reserved_outpoints() -> None:
    utxo = _utxo(104, amount=1_000)
    bad = _signed_tx(utxo, fee=100, corrupt_witness=True)
    good = _signed_tx(utxo, fee=100)
    mempool = Mempool(utxo_view=UTXOSet((utxo,)))

    assert mempool.add_tx(bad).reason == "script_failed"
    assert len(mempool) == 0
    assert mempool.add_tx(good).accepted


def test_duplicate_does_not_double_count_or_survive_single_remove() -> None:
    utxo = _utxo(105, amount=1_000)
    tx = _signed_tx(utxo, fee=100)
    mempool = Mempool(utxo_view=UTXOSet((utxo,)))

    assert mempool.add_tx(tx).accepted
    assert mempool.add_tx(tx.to_bytes()).reason == "duplicate"
    assert len(mempool) == 1
    assert mempool.remove(tx.tx_id()) == tx
    assert len(mempool) == 0
    assert mempool.select_for_fruit(ROOT_SHARD_ID) == []
    assert mempool.add_tx(tx).accepted
