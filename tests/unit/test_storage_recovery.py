"""Recovery invariants for real RocksDB stores across failures and retries."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from random import Random

import pytest

import tensorpow.storage.rocksdb as storage
from tensorpow.node import TensorPowConfig, TensorPowNode
from tensorpow.storage import (
    COLUMN_DAG,
    COLUMN_MEMPOOL,
    STORAGE_META_KEY,
    RocksDBStore,
    StorageError,
)


def test_failed_open_releases_lock_while_traceback_is_retained(tmp_path: Path) -> None:
    path = tmp_path / "db"
    with closing(RocksDBStore(path)) as store:
        store.put(COLUMN_DAG, STORAGE_META_KEY, b"unknown")

    with pytest.raises(StorageError, match="unsupported") as first:
        RocksDBStore(path)
    with pytest.raises(StorageError, match="unsupported"):
        RocksDBStore(path)
    assert first.value.__traceback__ is not None


def test_failed_node_restart_allows_immediate_repair(tmp_path: Path) -> None:
    config = TensorPowConfig(data_dir=tmp_path)
    key = bytes(32)
    with closing(TensorPowNode(config)) as node:
        node.store.put(COLUMN_MEMPOOL, key, b"truncated")

    with pytest.raises(StorageError, match="corrupt") as failure:
        TensorPowNode(config)
    with closing(RocksDBStore(tmp_path / "rocksdb")) as store:
        assert store.get(COLUMN_MEMPOOL, key) == b"truncated"
        store.delete(COLUMN_MEMPOOL, key)
    with closing(TensorPowNode(config)) as node:
        assert node.mempool_transactions() == ()
    assert failure.value.__traceback__ is not None


def _fail_flush(self: RocksDBStore, *, sync: bool = True) -> None:
    raise OSError("flush failed")


@pytest.mark.parametrize("failure", ["flush", "create"])
def test_failed_replacement_preserves_last_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    class FailedCheckpoint:
        def __init__(self, db: object) -> None:
            pass

        def create_checkpoint(self, path: str) -> None:
            Path(path).mkdir()
            (Path(path) / "partial").touch()
            raise OSError("create failed")

    with closing(RocksDBStore(tmp_path / "live")) as store:
        store.put_fee_floor(1, 10)
        target = store.create_checkpoint(tmp_path / "snapshot")
        store.put_fee_floor(1, 20)
        with monkeypatch.context() as patch:
            if failure == "flush":
                patch.setattr(RocksDBStore, "flush", _fail_flush)
            else:
                patch.setattr(storage, "Checkpoint", FailedCheckpoint)
            with pytest.raises(OSError, match=f"{failure} failed"):
                store.create_checkpoint(target, replace=True)

        assert (target / "CURRENT").is_file()
        with closing(RocksDBStore(target)) as snapshot:
            assert snapshot.fee_floor(1) == 10
        assert store.create_checkpoint(target, replace=True) == target
        with closing(RocksDBStore(target)) as snapshot:
            assert snapshot.fee_floor(1) == 20
        assert set(tmp_path.iterdir()) == {store.path, target}


@pytest.mark.parametrize("fail_flush", [False, True])
def test_benchmark_preserves_dag_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_flush: bool
) -> None:
    rng = Random(712)
    path = tmp_path / "db"
    with closing(RocksDBStore(path)) as store:
        for index in rng.sample(range(64), 20):
            store.put(COLUMN_DAG, b"bench:" + index.to_bytes(4, "little"), rng.randbytes(16))
        before = dict(store.items(COLUMN_DAG))
        for count in (1, 17, 64):
            if fail_flush:
                with monkeypatch.context() as patch:
                    patch.setattr(RocksDBStore, "flush", _fail_flush)
                    with pytest.raises(OSError, match="flush failed"):
                        store.benchmark_writes(count)
            else:
                assert store.benchmark_writes(count).writes == count
            assert dict(store.items(COLUMN_DAG)) == before
    with closing(RocksDBStore(path)) as reopened:
        assert dict(reopened.items(COLUMN_DAG)) == before


def test_checkpoint_cannot_replace_live_metadata(tmp_path: Path) -> None:
    path = tmp_path / "db"
    with closing(RocksDBStore(path)) as store:
        store.put_fee_floor(1, 10)
        with pytest.raises(ValueError, match="live database"):
            store.create_checkpoint(path / "CURRENT", replace=True)
    with closing(RocksDBStore(path)) as reopened:
        assert reopened.fee_floor(1) == 10


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_checkpoint_publish_error_keeps_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rollback_fails: bool
) -> None:
    target = tmp_path / "snapshot"
    rename = Path.rename

    def fail_publish(self: Path, dest: Path) -> Path:
        if dest == target and (self.name == "new" or rollback_fails):
            raise OSError("rename failed")
        return rename(self, dest)

    with closing(RocksDBStore(tmp_path / "live")) as store:
        store.put_fee_floor(1, 10)
        store.create_checkpoint(target)
        store.put_fee_floor(1, 20)
        with monkeypatch.context() as patch:
            patch.setattr(Path, "rename", fail_publish)
            with pytest.raises(OSError, match="rename failed") as failure:
                store.create_checkpoint(target, replace=True)
        if rollback_fails:
            (previous,) = tmp_path.glob(".checkpoint-*/previous")
            assert str(previous) in failure.value.__notes__[0]
        else:
            assert set(tmp_path.iterdir()) == {store.path, target}
            previous = target
        with closing(RocksDBStore(previous)) as snapshot:
            assert snapshot.fee_floor(1) == 10
        assert store.fee_floor(1) == 20
