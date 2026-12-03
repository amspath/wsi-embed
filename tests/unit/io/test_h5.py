"""HDF5 round-trip, atomic writes and stale temp cleanup."""

import os

import numpy as np
import pytest

from wsi_embed.io._h5 import cleanup_stale_tmp, h5_attrs, read_h5, write_h5


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("compression", ["none", "lzf"])
@pytest.mark.parametrize("n", [0, 7])
def test_round_trip_is_exact(tmp_path, make_emb, dtype, compression, n):
    cols = {"tissue": np.linspace(0, 1, n), "label": np.array([f"p{i}" for i in range(n)])}
    e = make_emb(n=n, columns=cols)
    s = read_h5(write_h5(tmp_path / "a.h5", e, dtype, compression))
    want = e.features.numpy().astype(dtype)
    assert s.features.dtype == want.dtype and s.features.shape == (n, 192)
    np.testing.assert_array_equal(s.features, want)
    assert s.coords.dtype == np.int32
    np.testing.assert_array_equal(s.coords, e.coords)
    np.testing.assert_array_equal(s.columns["tissue"], cols["tissue"])
    np.testing.assert_array_equal(s.columns["label"], cols["label"])
    assert s.attrs == {
        "wsi_id": "a",
        "encoder": "vit-tiny-random",
        "patch_size_level0": 64,
        "mpp": 0.5,
        "spec": e.meta["spec"],
        "patching": e.meta["patching"],
        "versions": e.meta["versions"],
    }
    assert h5_attrs(tmp_path / "a.h5") == s.attrs
    assert os.listdir(tmp_path) == ["a.h5"]


def test_dim_slices_on_read(tmp_path, make_emb):
    e = make_emb()
    s = read_h5(write_h5(tmp_path / "a.h5", e, "float32"), dim=48)
    np.testing.assert_array_equal(s.features, e.features.numpy()[:, :48])
    assert read_h5(tmp_path / "a.h5").features.shape == (5, 192)


def test_failed_write_leaves_no_file(tmp_path, make_emb):
    with pytest.raises(TypeError):
        write_h5(tmp_path / "a.h5", make_emb(columns={"bad": np.array([{}, {}, {}, {}, {}])}))
    assert os.listdir(tmp_path) == []


def test_failed_write_keeps_old_file(tmp_path, make_emb):
    write_h5(tmp_path / "a.h5", make_emb())
    with pytest.raises(TypeError):
        write_h5(tmp_path / "a.h5", make_emb(seed=1, columns={"bad": np.array([{}] * 5)}))
    np.testing.assert_array_equal(read_h5(tmp_path / "a.h5").features, make_emb().features.half().numpy())


def test_cleanup_stale_tmp(tmp_path, make_emb):
    write_h5(tmp_path / "a.h5", make_emb())
    for name in ("a.h5.tmp-1", "b.h5.tmp-22", "c.h5.tmp-3"):
        (tmp_path / name).write_bytes(b"partial")
    assert {p.name for p in cleanup_stale_tmp(tmp_path, ["b", "x"])} == {"b.h5.tmp-22"}
    assert {p.name for p in cleanup_stale_tmp(tmp_path)} == {"a.h5.tmp-1", "c.h5.tmp-3"}
    assert os.listdir(tmp_path) == ["a.h5"]
    assert cleanup_stale_tmp(tmp_path / "missing") == []
