"""Multi-encoder runs: one read pass per patching group, and resume per (slide, encoder)."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from wsi_embed import Embedder, load_encoder, wrap
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM
from wsi_embed.encoders.spec import WrappedEncoder
from wsi_embed.engine.sink import Sink
from wsi_embed.io._h5 import h5_path, read_h5

BATCH = 13


def variant(name: str, **kw) -> WrappedEncoder:
    enc = load_encoder("vit-tiny-random")
    assert isinstance(enc, WrappedEncoder)
    return wrap(enc.module, replace(VIT_TINY_RANDOM, name=name, **kw))


@pytest.fixture
def reads(monkeypatch) -> Counter:
    """Slide end events seen by the sink, by slide id: one per read pass."""
    seen, end = Counter(), Sink.on_slide_end
    monkeypatch.setattr(Sink, "on_slide_end", lambda self, w: (seen.update([w]), end(self, w))[1])
    return seen


def embedder(*encs, **kw) -> Embedder:
    return Embedder(list(encs), device="cpu", batch_size={"a": BATCH, "b": 7}, progress=False, **kw)


def test_same_patching_shares_one_read(cohort, reads):
    emb, sizes = embedder(variant("a"), variant("b")), {"a": set(), "b": set()}
    assert emb.groups == [["a", "b"]]
    for name, enc in emb.encoders.items():
        assert isinstance(enc, torch.nn.Module)
        enc.register_forward_hook(lambda m, i, o, name=name: sizes[name].add(len(i[0])))
    out = list(emb.embed(cohort[:3], num_workers=3, ordered=True))
    assert sizes == {"a": {BATCH}, "b": {7}}
    assert [(se.wsi_id, se.encoder) for se in out] == [(Path(s).stem, e) for s in cohort[:3] for e in "ab"]
    assert reads == Counter(Path(s).stem for s in cohort[:3])
    for a, b in zip(out[::2], out[1::2]):
        np.testing.assert_array_equal(a.coords, b.coords)
        torch.testing.assert_close(a.features, b.features, rtol=1e-4, atol=1e-4)


def test_other_tile_size_makes_two_groups(tissue_slide, reads):
    emb = embedder(variant("a"), variant("b", tile_size=128, center_crop=True))
    assert emb.groups == [["a"], ["b"]]
    out = {se.encoder: se for se in emb.embed([tissue_slide])}
    assert reads == {"tissue": 2}
    assert out["a"].patch_size_level0 == 64 and out["b"].patch_size_level0 == 128


def test_partial_resume_runs_only_missing_encoder(cohort, tmp_path, reads):
    slides = cohort[:3]
    emb = embedder(variant("a"), variant("b"))
    emb.to_disk(slides, tmp_path, num_workers=3)
    run = yaml.safe_load((tmp_path / "run.yaml").read_text())
    assert run["encoders"] == ["a", "b"] and run["groups"] == [["a", "b"]]
    a = {p: p.stat().st_mtime_ns for p in (tmp_path / "a").rglob("*")}
    for p in (tmp_path / "b" / "h5").glob("*.h5"):
        p.unlink()

    reads.clear()
    calls = Counter()
    for name, enc in emb.encoders.items():
        assert isinstance(enc, torch.nn.Module)
        enc.register_forward_hook(lambda m, i, o, name=name: calls.update([name]))
    emb.to_disk(slides, tmp_path, num_workers=3)
    assert reads == Counter(Path(s).stem for s in slides)
    assert set(calls) == {"b"}
    assert {p: p.stat().st_mtime_ns for p in (tmp_path / "a").rglob("*")} == a
    for s in slides:
        assert h5_path(tmp_path / "b", Path(s).stem).exists()


def test_each_encoder_equals_a_single_encoder_run(cohort, tmp_path):
    embedder(variant("a"), variant("b")).to_disk(cohort[:3], tmp_path / "multi", num_workers=3)
    for name in "ab":
        embedder(variant(name)).to_disk(cohort[:3], tmp_path / "single", num_workers=3)
        for s in cohort[:3]:
            w = Path(s).stem
            m, o = read_h5(h5_path(tmp_path / "multi" / name, w)), read_h5(h5_path(tmp_path / "single" / name, w))
            np.testing.assert_array_equal(m.coords, o.coords)
            np.testing.assert_array_equal(m.features, o.features)


def test_duplicate_encoder_names_raise():
    with pytest.raises(ValueError, match="unique"):
        embedder(variant("a"), variant("a"))


def test_encoder_attribute_needs_one_encoder():
    emb = embedder(variant("a"), variant("b"))
    with pytest.raises(ValueError, match="2 encoders"):
        emb.encoder
