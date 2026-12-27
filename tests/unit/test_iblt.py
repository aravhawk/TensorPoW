"""Work bounds for the shared IBLT decoder."""

import pytest

from tensorpow.state import sync


def test_peeling_checks_each_cell_once_plus_changed_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = tuple(i.to_bytes(sync.UTXO_IBLT_KEY_BYTES, "big") for i in range(128))
    cells = sync._build_iblt(keys, cell_count=sync._canonical_iblt_cell_count(len(keys)))
    is_pure = sync._is_pure_iblt_cell
    checks = 0

    def count_checks(cell: sync._IBLTCell) -> bool:
        nonlocal checks
        checks += 1
        return is_pure(cell)

    monkeypatch.setattr(sync, "_is_pure_iblt_cell", count_checks)
    assert sync._peel_iblt(cells) == keys
    assert checks <= len(cells) + sync.UTXO_IBLT_HASH_COUNT * len(keys)
