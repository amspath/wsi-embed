"""Writer thread: backpressure, error surfacing, and the h5-then-manifest order."""

import threading
import time

import numpy as np
import pytest

from wsi_embed.io._h5 import h5_path, read_h5
from wsi_embed.io.manifest import manifest_path, read_manifest
from wsi_embed.io.writer import WriterThread, save_slide


def test_slow_writer_blocks_producer_and_runs_jobs_in_order():
    done = []
    w = WriterThread(maxsize=2)
    t = time.perf_counter()
    for i in range(10):
        w.put(lambda i=i: (time.sleep(0.02), done.append(i)))
    assert time.perf_counter() - t >= 0.02 * 6
    w.close()
    assert done == list(range(10))


def test_error_is_raised_in_caller_and_later_jobs_still_run():
    done, gate, after = [], threading.Event(), threading.Event()

    def boom():
        raise OSError("disk full")

    w = WriterThread(maxsize=4)
    w.put(gate.wait)
    w.put(boom)
    w.put(after.set)
    gate.set()
    after.wait()
    with pytest.raises(OSError, match="disk full"):
        w.put(lambda: done.append("lost"))
    w.put(lambda: done.append("last"))
    w.close()
    assert done == ["last"]


def test_error_in_last_job_is_raised_by_close():
    def boom():
        raise ValueError("late")

    with pytest.raises(ValueError, match="late"):
        with WriterThread() as w:
            w.put(boom)


def test_save_slide_writes_h5_and_shard_row(tmp_path, make_emb):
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
