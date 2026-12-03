"""Background writer thread with a bounded queue, so slow disks block the producer instead of growing memory."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from wsi_embed.io._h5 import h5_path, write_h5
from wsi_embed.io.manifest import ManifestRow, append_row, manifest_path

if TYPE_CHECKING:
    from wsi_embed.engine.embedder import SlideEmbedding


def save_slide(
    encoder_dir: str | Path,
    shard: int,
    emb: SlideEmbedding,
    path: str,
    seconds: float,
    dtype: Literal["float16", "float32"] = "float16",
    compression: Literal["none", "lzf"] = "none",
) -> None:
    """Write the h5, then append its success row, so a row always has its file."""
    write_h5(h5_path(encoder_dir, emb.wsi_id), emb, dtype, compression)
    append_row(manifest_path(encoder_dir, shard), ManifestRow(emb.wsi_id, path, len(emb.coords), "success", seconds))


class WriterThread:
    """Runs jobs in order on one thread. `put` blocks while `maxsize` jobs wait.

    A failed job does not stop later ones. Its error is raised in the caller by the next `put` or by `close`.
    """

    def __init__(self, maxsize: int = 8):
        self.queue: queue.Queue[Callable[[], object] | None] = queue.Queue(maxsize)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="wsi-embed-writer", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while (job := self.queue.get()) is not None:
            try:
                job()
            except BaseException as e:
                self._error = self._error or e

    def _raise(self) -> None:
        if self._error is not None:
            e, self._error = self._error, None
            raise e

    def put(self, job: Callable[[], object]) -> None:
        self._raise()
        self.queue.put(job)

    def close(self) -> None:
        """Run every queued job, stop the thread, then raise the first unraised job error."""
        if self._thread.is_alive():
            self.queue.put(None)
            self._thread.join()
        self._raise()

    def __enter__(self) -> WriterThread:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
