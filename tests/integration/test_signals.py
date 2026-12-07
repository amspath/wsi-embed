"""Graceful shutdown on SIGTERM, an instant exit on a second signal, and resume after SIGKILL."""

import signal

import h5py
import numpy as np
import pytest
from to_disk_driver import spawn, wait_for_row

from wsi_embed.engine.signals import EXIT_REQUEUE
from wsi_embed.io._h5 import h5_path
from wsi_embed.io.manifest import read_manifest

pytestmark = pytest.mark.slow
ENC = "vit-tiny-random"


def test_sigterm_writes_finished_slides_and_exits_requeue(cohort, tmp_path):
    p = spawn(tmp_path, cohort, delay=0.2)
    wait_for_row(tmp_path, p)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=60) == EXIT_REQUEUE, p.communicate()[1]
    rows = read_manifest(tmp_path / ENC)
    assert 0 < len(rows) < len(cohort)
    assert not list(tmp_path.rglob("*.tmp*"))
    assert all(h5_path(tmp_path / ENC, w).exists() for w in rows)
    assert {p.stem for p in (tmp_path / ENC / "h5").iterdir()} == set(rows)


def test_second_signal_exits_at_once(cohort, tmp_path):
    p = spawn(tmp_path, cohort, delay=2.0)
    wait_for_row(tmp_path, p, timeout=300)
    p.send_signal(signal.SIGTERM)
    assert p.stderr is not None
    while "got SIGTERM" not in p.stderr.readline():
        pass
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=1.5) == EXIT_REQUEUE


def test_rerun_after_sigkill_matches_uninterrupted_run(cohort, tmp_path):
    clean, killed = tmp_path / "clean", tmp_path / "killed"
    assert spawn(clean, cohort).wait() == 0
    p = spawn(killed, cohort, delay=0.2)
    wait_for_row(killed, p)
    p.kill()
    p.wait()
    assert len(read_manifest(killed / ENC)) < len(cohort)
    assert spawn(killed, cohort).wait() == 0
    assert not list(killed.rglob("*.tmp*"))
    assert set(read_manifest(killed / ENC)) == set(read_manifest(clean / ENC))
    for w in read_manifest(clean / ENC):
        with h5py.File(h5_path(clean / ENC, w)) as a, h5py.File(h5_path(killed / ENC, w)) as b:
            for k in ("features", "coords"):
                assert a[k].dtype == b[k].dtype and np.array_equal(a[k][:], b[k][:]), (w, k)
