"""wsi-patching stream writer that yields raw patch batches and slide end and failure events."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from queue import Queue
from typing import Any

from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.core.types.util_types import SlideFailed
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase

__all__ = ["Sink", "SlideEnd", "SlideFailed"]


@dataclass(frozen=True)
class SlideEnd:
    """Every batch of slide `wsi_id` was yielded before this."""

    wsi_id: str


class _ReadyQueue(Queue):
    """Queue view that makes `stream` wait on each batch's ready event, so the base writer never blocks the host."""

    def __init__(self, queue: Queue, stream: Any) -> None:
        self.queue, self.stream = queue, stream

    def get(self, block: bool = True, timeout: float | None = None) -> Any:
        msg = self.queue.get(block, timeout)
        if isinstance(msg, CollatedPatchBatch):
            msg.wait_ready(self.stream)
            msg.ready_event = None
        return msg


class Sink(StreamWriterBase):
    """Yields `CollatedPatchBatch` as is (cupy on GPU), `SlideEnd` and `SlideFailed`.

    With a consumer `stream`, each batch is ordered before later work on that stream, and the host does not wait.
    """

    def __init__(self, stream: Any = None) -> None:
        super().__init__()
        self.consumer_stream = stream

    def start_writer(self, queue: Queue, *args: Any, **kwargs: Any) -> Iterable[Any]:
        if self.consumer_stream is not None:
            queue = _ReadyQueue(queue, self.consumer_stream)
        return super().start_writer(queue, *args, **kwargs)

    def stream(self, batch: CollatedPatchBatch) -> Iterator[CollatedPatchBatch]:
        yield batch

    def on_slide_end(self, wsi_id: str) -> Iterable[SlideEnd]:
        return (SlideEnd(wsi_id),)

    def on_slide_failed(self, wsi_id: str, error: str) -> Iterable[SlideFailed]:
        return (SlideFailed(wsi_id, error),)
