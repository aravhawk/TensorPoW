"""Storage corruption and restart edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from tensorpow.storage import COLUMN_DAG, COLUMN_FEE_FLOORS, COLUMN_MEMPOOL, RocksDBStore
from tensorpow.storage.rocksdb import STORAGE_META_KEY, StorageError
from tests.unit.test_storage_rocksdb import _tx


def test_unsupported_format_rejects_every_reopen_without_leaking_lock(tmp_path: Path) -> None:
    path = tmp_path / "db"
    store = RocksDBStore(path)
    store.put(COLUMN_DAG, STORAGE_META_KEY, b"TPSTOR\x99")
    store.close()

    for _ in range(2):
        with pytest.raises(StorageError, match="unsupported"):
            RocksDBStore(path)


def test_corrupt_mempool_row_raises_storage_error_on_restart(tmp_path: Path) -> None:
    path = tmp_path / "db"
    tx = _tx(11)
    store = RocksDBStore(path)
    store.put_mempool_tx(tx)
    store.put(COLUMN_MEMPOOL, b"\xff" * 32, tx.to_bytes()[:-1])
    store.close()

    reopened = RocksDBStore(path)
    try:
        with pytest.raises(StorageError, match="corrupt"):
            list(reopened.mempool_txs())
    finally:
        reopened.close()


def test_mempool_row_under_wrong_key_is_rejected(tmp_path: Path) -> None:
    store = RocksDBStore(tmp_path / "db")
    try:
        tx = _tx(12)
        store.put(COLUMN_MEMPOOL, b"\x00" * 32, tx.to_bytes())
        with pytest.raises(StorageError, match="key"):
            list(store.mempool_txs())
    finally:
        store.close()


def test_duplicate_mempool_put_survives_restart_once(tmp_path: Path) -> None:
    path = tmp_path / "db"
    tx = _tx(13)
    store = RocksDBStore(path)
    store.put_mempool_tx(tx)
    store.put_mempool_tx(tx)
    store.close()

    reopened = RocksDBStore(path)
    try:
        assert list(reopened.mempool_txs()) == [tx]
    finally:
        reopened.close()


def test_truncated_fee_floor_raises_storage_error(tmp_path: Path) -> None:
    store = RocksDBStore(tmp_path / "db")
    try:
        store.put(COLUMN_FEE_FLOORS, (0).to_bytes(4, "little"), b"\x01\x02")
        with pytest.raises(StorageError):
            store.fee_floor(0)
    finally:
        store.close()
