"""`Embedder.to_disk()`: layout, equality with `embed_slide`, resume, the hash guard, empty and failed slides."""

import os
import signal
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from wsi_embed import Embedder
from wsi_embed.engine.embedder import Failure
from wsi_embed.engine.signals import EXIT_REQUEUE
from wsi_embed.io._h5 import h5_path, read_h5
from wsi_embed.io.manifest import manifest_path, read_manifest

ENC = "vit-tiny-random"


def embedder(**kw) -> tuple[Embedder, list[int]]:
    emb, calls = Embedder(ENC, device="cpu", batch_size=13, progress=False, **kw), []
    assert isinstance(emb.encoder, torch.nn.Module)
    emb.encoder.register_forward_hook(lambda m, i, o: calls.append(len(i[0])))
    return emb, calls


def mtimes(d: Path) -> dict[str, int]:
    return {str(p): p.stat().st_mtime_ns for p in sorted(d.rglob("*")) if p.is_file()}


def test_layout_and_equal_to_embed_slide(cohort, tmp_path):
    emb, _ = embedder()
    assert emb.to_disk(cohort[:3], tmp_path, num_workers=3) == tmp_path
    d = tmp_path / ENC
    assert yaml.safe_load((tmp_path / "run.yaml").read_text())["encoders"] == [ENC]
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert cfg["spec"]["license"] == "Apache-2.0" and len(cfg["config_hash"]) == 16
    rows = read_manifest(d)
    assert manifest_path(d, 0).exists() and set(rows) == {Path(s).stem for s in cohort[:3]}
    for s in cohort[:3]:
        se, h5 = emb.embed_slide(s), read_h5(h5_path(d, Path(s).stem))
        assert rows[se.wsi_id].n_patches == len(se.coords) and rows[se.wsi_id].path == s
        np.testing.assert_array_equal(h5.coords, se.coords)
        np.testing.assert_allclose(h5.features, se.features.numpy(), rtol=1e-3, atol=1e-3)
        assert h5.attrs["patch_size_level0"] == se.patch_size_level0


def test_resume_skips_done_and_recomputes_deleted(cohort, tmp_path):
    emb, calls = embedder()
    emb.to_disk(cohort[:3], tmp_path)
    before = mtimes(tmp_path)
    calls.clear()
    emb.to_disk(cohort[:3], tmp_path)
    assert calls == [] and mtimes(tmp_path) == before

    gone = h5_path(tmp_path / ENC, Path(cohort[1]).stem)
    gone.unlink()
    emb.to_disk(cohort[:3], tmp_path)
    after = mtimes(tmp_path)
    assert gone.exists() and calls
    changed = {p for p in after if after[p] != before.get(p)}
    assert changed == {str(gone), str(manifest_path(tmp_path / ENC, 0))}


def test_changed_config_raises(tissue_slide, tmp_path):
    embedder()[0].to_disk([tissue_slide], tmp_path)
    with pytest.raises(ValueError, match="config hash"):
        embedder()[0].to_disk([tissue_slide], tmp_path, dtype="float32")


def test_blank_slide_gives_empty_file(blank_slide, tmp_path):
    with pytest.warns(UserWarning, match="no patches"):
        d = embedder()[0].to_disk([blank_slide], tmp_path) / ENC
    assert read_h5(h5_path(d, "blank")).features.shape == (0, 192)
    r = read_manifest(d)["blank"]
    assert (r.status, r.n_patches) == ("success", 0)


def test_corrupt_slide_fails_and_retries(corrupt_slide, tissue_slide, tmp_path):
    emb, _ = embedder()
    d = emb.to_disk([corrupt_slide, tissue_slide], tmp_path, num_workers=2) / ENC
    r = read_manifest(d)["corrupt"]
    assert r.status == "failed" and r.error and not h5_path(d, "corrupt").exists()
    assert list(emb.failed) == ["corrupt"]
    n_lines = lambda: len(manifest_path(d, 0).read_text().splitlines())
    lines = n_lines()
    emb.to_disk([corrupt_slide, tissue_slide], tmp_path)
    assert n_lines() == lines and emb.failed == {}
    emb.to_disk([corrupt_slide, tissue_slide], tmp_path, retry_failed=True)
    assert n_lines() == lines + 1 and list(emb.failed) == ["corrupt"]


def test_failure_after_a_signal_is_not_recorded(corrupt_slide, monkeypatch, tmp_path):
    def run(self, g, jobs, num_workers, stop):
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop()
        yield Failure("corrupt", ENC, "interrupted read")

    emb, _ = embedder()
    monkeypatch.setattr(Embedder, "_run", run)
    with pytest.raises(SystemExit, match=str(EXIT_REQUEUE)):
        emb.to_disk([corrupt_slide], tmp_path)
    assert read_manifest(tmp_path / ENC) == {} and emb.failed == {}


def test_progress_line(cohort, corrupt_slide, tmp_path, capsys):
    Embedder(ENC, device="cpu", batch_size=13).to_disk([*cohort[:2], corrupt_slide], tmp_path, num_workers=2)
    line = capsys.readouterr().err.split("\r")[-1]
    assert "3/3" in line and "patches/s, 1 failed" in line and "<00:00" in line
