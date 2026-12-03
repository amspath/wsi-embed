"""Rebatch patches from many slides into fixed-size batches, and reassemble model outputs per slide."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

Slot = tuple[str, int] | None
"""`(wsi_id, row)` of the patch in a batch slot, or None for padding."""


@dataclass(frozen=True)
class Batch:
    images: Tensor
    slots: list[Slot]


@dataclass(frozen=True)
class SlideRows:
    """A slide ended: its level-0 coords, one row per patch the batcher took."""

    wsi_id: str
    coords: np.ndarray


@dataclass(frozen=True)
class SlideResult:
    wsi_id: str
    features: Tensor
    coords: np.ndarray


class Batcher:
    """Packs `(wsi_id, images, coords)` chunks from interleaved slides into batches of exactly `batch_size`."""

    def __init__(self, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self._images: deque[Tensor] = deque()
        self._slots: list[Slot] = []
        self._coords: defaultdict[str, list[np.ndarray]] = defaultdict(list)

    def add(self, wsi_id: str, images: Tensor, coords: np.ndarray) -> Iterator[Batch]:
        start = sum(map(len, self._coords[wsi_id]))
        self._coords[wsi_id].append(np.asarray(coords))
        if len(images):
            self._images.append(images)
            self._slots += [(wsi_id, start + i) for i in range(len(images))]
        while len(self._slots) >= self.batch_size:
            yield self._take(self.batch_size)

    def end(self, wsi_id: str) -> SlideRows:
        coords = self._coords.pop(wsi_id, [])
        return SlideRows(wsi_id, np.concatenate(coords) if coords else np.empty((0, 2), np.int64))

    def fail(self, wsi_id: str) -> None:
        self._coords.pop(wsi_id, None)

    def flush(self) -> Iterator[Batch]:
        """The last, padded batch, if any rows are pending."""
        if n := len(self._slots):
            pad = self._images[0].new_zeros((self.batch_size - n, *self._images[0].shape[1:]))
            self._images.append(pad)
            self._slots += [None] * len(pad)
            yield self._take(self.batch_size)

    def _take(self, n: int) -> Batch:
        parts = []
        while n:
            x = self._images.popleft()
            if len(x) > n:
                self._images.appendleft(x[n:])
            parts.append(x[:n])
            n -= len(parts[-1])
        slots, self._slots = self._slots[: self.batch_size], self._slots[self.batch_size :]
        return Batch(torch.cat(parts), slots)


class Reassembler:
    """Collects model output rows per slide. Emits a slide once it ended and all its rows are back."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._rows: defaultdict[str, list[Tensor]] = defaultdict(list)
        self._ended: dict[str, np.ndarray] = {}
        self._failed: set[str] = set()

    def put(self, out: Tensor, slots: list[Slot]) -> Iterator[SlideResult]:
        """`out[i]` is the output for `slots[i]`. Rows of a slide must arrive in row order."""
        pos: defaultdict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(slots):
            if s is not None and s[0] not in self._failed:
                pos[s[0]].append(i)
        for wsi_id, p in pos.items():
            self._rows[wsi_id].append(out[p])
            yield from self._emit(wsi_id)

    def end(self, rows: SlideRows) -> Iterator[SlideResult]:
        self._ended[rows.wsi_id] = rows.coords
        yield from self._emit(rows.wsi_id)

    def fail(self, wsi_id: str) -> None:
        self._failed.add(wsi_id)
        self._rows.pop(wsi_id, None)
        self._ended.pop(wsi_id, None)

    def _emit(self, wsi_id: str) -> Iterator[SlideResult]:
        coords, parts = self._ended.get(wsi_id), self._rows.get(wsi_id, [])
        if coords is None or sum(map(len, parts)) < len(coords):
            return
        del self._ended[wsi_id]
        self._rows.pop(wsi_id, None)
        yield SlideResult(wsi_id, torch.cat(parts) if parts else torch.empty(0, self.dim), coords)
