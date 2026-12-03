"""FeatureDataset over an encoder dir."""

import h5py
import numpy as np
import pytest
import torch

from wsi_embed import FeatureDataset
from wsi_embed.io.manifest import ManifestRow, append_row, manifest_path
from wsi_embed.io.writer import save_slide


@pytest.fixture
def enc_dir(tmp_path, make_emb):
    for i, w in enumerate(["s2", "s1", "s3"]):
        save_slide(tmp_path, i % 2, make_emb(w, n=i + 2, seed=i), f"/data/{w}.svs", 1.0)
    append_row(manifest_path(tmp_path), ManifestRow("s4", "/data/s4.svs", 0, "failed", 0.1, "boom"))
    return tmp_path


def test_items_match_manifest(enc_dir, make_emb):
    ds = FeatureDataset(enc_dir)
    assert len(ds) == 3 and [ds[i][2] for i in range(3)] == ["s1", "s2", "s3"]
    feats, coords, wsi_id = ds[1]
    e = make_emb("s2", n=2, seed=0)
    assert feats.dtype == torch.float16 and feats.shape == (2, 192)
    torch.testing.assert_close(feats, e.features.half())
    np.testing.assert_array_equal(coords.numpy(), e.coords)


def test_labels_attach_by_id(enc_dir):
    ds = FeatureDataset(enc_dir, labels={"s1": 0, "s2": 1, "s3": 0, "other": 1})
    assert [(ds[i][2], ds[i][3]) for i in range(3)] == [("s1", 0), ("s2", 1), ("s3", 0)]
    with pytest.raises(KeyError, match="s3"):
        FeatureDataset(enc_dir, labels={"s1": 0, "s2": 1})


def test_dim_slices_on_read(enc_dir, make_emb, monkeypatch):
    for dim in (192, 96):
        assert FeatureDataset(enc_dir, dim=dim)[0][0].shape == (3, dim)
    keys, getitem = [], h5py.Dataset.__getitem__
    monkeypatch.setattr(h5py.Dataset, "__getitem__", lambda self, k: keys.append((self.name, k)) or getitem(self, k))
    feats = FeatureDataset(enc_dir, dim=48)[0][0]
    torch.testing.assert_close(feats, make_emb("s1", n=3, seed=1).features.half()[:, :48])
    assert ("/features", (slice(None), slice(None, 48))) in keys
    with pytest.raises(ValueError, match=r"dim 100 is not one of \[192, 96, 48\]"):
        FeatureDataset(enc_dir, dim=100)


def test_empty_dir(tmp_path):
    assert len(FeatureDataset(tmp_path)) == 0
