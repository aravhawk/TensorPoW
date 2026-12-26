"""Shared bounded IBLT peeling helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from heapq import heappop, heappush
from operator import index
from typing import SupportsIndex, cast


class _PeelTable[CellT](list[CellT]):
    """Track writes to already scanned cells during in-place key removal."""

    def __init__(self, cells: tuple[CellT, ...]) -> None:
        super().__init__(cells)
        self.scanned = 0
        self.revisit: list[int] = []

    def __setitem__(self, at: SupportsIndex | slice, value: CellT | Iterable[CellT], /) -> None:
        if isinstance(at, slice):
            raise TypeError("IBLT updates must replace individual cells")
        position = index(at)
        super().__setitem__(position, cast(CellT, value))
        if position < 0:
            position += len(self)
        if position < self.scanned:
            heappush(self.revisit, position)


def peel_iblt_cells[CellT](
    cells: tuple[CellT, ...],
    *,
    is_pure: Callable[[CellT], bool],
    is_empty: Callable[[CellT], bool],
    cell_key: Callable[[CellT], bytes],
    peel_delta: Callable[[CellT], int],
    apply_key: Callable[[list[CellT], bytes, int], None],
) -> tuple[tuple[bytes, int], ...] | None:
    """Peel IBLT cells, returning ``None`` on malformed or non-progressing sketches."""

    working = _PeelTable(cells)
    peeled: list[tuple[bytes, int]] = []

    # Preserve lowest-index-first peeling. Only updated cells can become pure
    # behind the scan, and queued positions may have changed again since then.
    while working.revisit or working.scanned < len(working):
        if working.revisit:
            position = heappop(working.revisit)
        else:
            position = working.scanned
            working.scanned += 1
        cell = working[position]
        if not is_pure(cell):
            continue
        if len(peeled) >= len(cells):
            return None

        key = cell_key(cell)
        delta = peel_delta(cell)
        apply_key(working, key, delta)
        if working[position] == cell or not is_empty(working[position]):
            return None
        peeled.append((key, delta))

    if any(not is_empty(cell) for cell in working):
        return None
    return tuple(peeled)
