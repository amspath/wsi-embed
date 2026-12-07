"""Frozen format: the readers, `verify` and `FeatureDataset` read the golden dir, and a fresh run rebuilds it."""

import json
from pathlib import Path

import h5py
import numpy as np
import yaml
from make_golden import GOLDEN, make

from wsi_embed import FeatureDataset
from wsi_embed.cli import verify
from wsi_embed.io._h5 import h5_path, read_h5
from wsi_embed.io.manifest import read_manifest

ENC = "vit-tiny-random"
DONE = ("blank", "tissue")
FORMAT = (Path(__file__).parents[2] / "docs" / "format.md").read_text()


def test_golden_reads_and_every_key_is_documented(capsys):
    d = GOLDEN / ENC
    run = yaml.safe_load((GOLDEN / "run.yaml").read_text())
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    rows = read_manifest(d)
    assert run["encoders"] == [ENC] and cfg["encoder"] == ENC
    assert cfg["patching"][0]["resample_interpolation"] == "lanczos"
    assert {w: r.status for w, r in rows.items()} == {"blank": "success", "corrupt": "failed", "tissue": "success"}
    keys = {*run, *cfg, *cfg["spec"]}
    keys |= {k for line in (d / "manifest.0.jsonl").read_text().splitlines() for k in json.loads(line)}

    for w in DONE:
        with h5py.File(h5_path(d, w), "r") as f:
            keys |= {*f, *f.attrs}
        s = read_h5(h5_path(d, w))
        assert s.features.shape == (rows[w].n_patches, 192) and s.features.dtype == np.float16
        assert s.coords.shape == (rows[w].n_patches, 2) and s.coords.dtype == np.int32
        assert s.attrs["spec"] == cfg["spec"] and s.attrs["patching"] == cfg["patching"] and s.attrs["wsi_id"] == w
    assert rows["tissue"].n_patches > 0 and rows["blank"].n_patches == 0
    assert "tissue_fraction" in read_h5(h5_path(d, "tissue")).columns
    assert not (missing := sorted(k for k in keys if f"`{k}`" not in FORMAT)), f"not in docs/format.md: {missing}"

    verify(GOLDEN)
    assert capsys.readouterr().out.strip() == "ok"
    ds = FeatureDataset(d, labels={"blank": 0, "tissue": 1}, dim=192)
    assert [(x.shape, w, y) for x, _, w, y in ds] == [((0, 192), "blank", 0), ((83, 192), "tissue", 1)]


def test_fresh_run_reproduces_golden(tmp_path):
    make(tmp_path)
    old, new = GOLDEN / ENC, tmp_path / ENC
    cfg = lambda d: yaml.safe_load((d / "config.yaml").read_text())
    assert cfg(new) == cfg(old)
    assert set(read_manifest(new)) == set(read_manifest(old))
    for w in DONE:
        a, b = read_h5(h5_path(old, w)), read_h5(h5_path(new, w))
        np.testing.assert_array_equal(b.coords, a.coords)
        np.testing.assert_allclose(b.features.astype(np.float32), a.features, rtol=1e-3, atol=1e-3)
