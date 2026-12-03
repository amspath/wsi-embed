"""Writer thread: backpressure, error surfacing, draining, and the h5-then-manifest order."""

import threading
import time

import numpy as np
import pytest

from wsi_embed.io._h5 import h5_path, read_h5
from wsi_embed.io.manifest import manifest_path, read_manifest
from wsi_embed.io.writer import WriterThread, save_slide


def test_slow_writer_blocks_producer_and_bounds_queue():
    sizes, done = [], []
    w = WriterThread(maxsize=2)

    def job(i):
        sizes.append(w.queue.qsize())
        time.sleep(0.02)
        done.append(i)

    t = time.perf_counter()
    for i in range(10):
        w.put(lambda i=i: job(i))
        assert w.queue.qsize() <= 2
    assert time.perf_counter() - t >= 0.02 * 6
    w.close()
    assert done == list(range(10)) and max(sizes) <= 2


def test_error_is_raised_in_caller_and_later_jobs_still_run():
    done, started = [], threading.Event()
    w = WriterThread(maxsize=1)

    def boom():
        started.set()
        raise OSError("disk full")

    w.put(boom)
    started.wait()
    with pytest.raises(OSError, match="disk full"):
        for i in range(5):
            time.sleep(0.01)
            w.put(lambda i=i: done.append(i))
    w.put(lambda: done.append("last"))
    w.close()
    assert done[-1] == "last"


def test_error_in_last_job_is_raised_by_close():
    with pytest.raises(ValueError, match="late"):
        with WriterThread() as w:
            w.put(lambda: (_ for _ in ()).throw(ValueError("late")))


def test_close_drains_queue():
    done = []
    with WriterThread(maxsize=8) as w:
        for i in range(8):
            w.put(lambda i=i: (time.sleep(0.005), done.append(i)))
    assert done == list(range(8))
    w.close()


def test_save_slide_writes_h5_then_row(tmp_path, make_emb):
    e = make_emb("s1", n=4)
    with WriterThread() as w:
        w.put(lambda: save_slide(tmp_path, 3, e, "/data/s1.svs", 2.0, "float32"))
    np.testing.assert_array_equal(read_h5(h5_path(tmp_path, "s1")).features, e.features.numpy())
    row = read_manifest(tmp_path)["s1"]
    assert (row.n_patches, row.status, row.path) == (4, "success", "/data/s1.svs")
    assert manifest_path(tmp_path, 3).exists()


def test_failed_h5_write_appends_no_row(tmp_path, make_emb):
    e = make_emb("s1", columns={"bad": np.array([{}] * 5)})
    with pytest.raises(TypeError), WriterThread() as w:
        w.put(lambda: save_slide(tmp_path, 0, e, "/data/s1.svs", 1.0))
    assert read_manifest(tmp_path) == {} and not h5_path(tmp_path, "s1").exists()
