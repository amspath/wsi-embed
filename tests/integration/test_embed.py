"""`Embedder.embed()` and `embed_slide()` match the CPU oracle, map coords to the right pixels and keep batches full."""

from functools import cache
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
import torch.nn.functional as F
from oracle import OracleResult, oracle
from wsi_patching import PatchExtractor, WSIGrid
from wsi_patching.core.pipeline import Pipeline

from wsi_embed import Embedder, load_encoder

BATCH = 13


@cache
def ref(slide: str) -> OracleResult:
    return oracle(slide, load_encoder("vit-tiny-random"))


def embedder(device="cpu", **kw) -> Embedder:
    return Embedder("vit-tiny-random", device=device, batch_size=BATCH, progress=False, **kw)


def assert_matches_oracle(se, slide) -> None:
    r = ref(slide)
    assert se.wsi_id == Path(slide).stem and se.encoder == "vit-tiny-random"
    np.testing.assert_array_equal(se.coords, r.coords)
    assert se.patch_size_level0 == r.patch_size_level0
    assert se.features.dtype == torch.float32 and (se.features - r.features).abs().max() < 1e-5


def test_embed_slide_matches_oracle(tissue_slide):
    se = embedder(keep_meta=True).embed_slide(tissue_slide)
    assert_matches_oracle(se, tissue_slide)
    assert se.meta["spec"]["name"] == "vit-tiny-random" and "wsi-patching" in se.meta["versions"]
    assert se.meta["columns"] and all(len(v) == len(se.coords) for v in se.meta["columns"].values())


@pytest.mark.parametrize("ordered", [False, True])
def test_embed_cohort_matches_oracle(cohort, ordered):
    out = list(embedder().embed(cohort, num_workers=3, ordered=ordered))
    by_id = {se.wsi_id: se for se in out}
    assert len(out) == len(by_id) == len(cohort)
    if ordered:
        assert [se.wsi_id for se in out] == [Path(s).stem for s in cohort]
    for s in cohort:
        assert_matches_oracle(by_id[Path(s).stem], s)
        assert "columns" not in by_id[Path(s).stem].meta


def test_corrupt_slide_fails(tissue_slide, corrupt_slide):
    emb = embedder()
    assert [se.wsi_id for se in emb.embed([corrupt_slide, tissue_slide], num_workers=2)] == ["tissue"]
    assert list(emb.failed) == ["corrupt"] and emb.failed["corrupt"]
    with pytest.raises(RuntimeError, match="'corrupt' failed"):
        emb.embed_slide(corrupt_slide)


def test_blank_slide_is_empty_and_warns(blank_slide):
    with pytest.warns(UserWarning, match="'blank' has no patches"):
        se = embedder().embed_slide(blank_slide)
    assert se.features.shape == (0, 192) and se.coords.shape == (0, 2)


def test_duplicate_ids_raise(tissue_slide, tmp_path):
    with pytest.raises(ValueError, match="'tissue'"):
        list(embedder().embed([tissue_slide, tmp_path / "tissue.tif"]))


def test_coords_map_to_slide_pixels(quadrant_slide, mean_rgb):
    plain = lambda slides: WSIGrid(slides, resolution=0.5, unit="mpp", use_gpu=False).then(
        PatchExtractor(tile_size=64, stride=64)
    )
    se = Embedder(mean_rgb, device="cpu", batch_size=BATCH, patching=plain, progress=False).embed_slide(quadrant_slide)
    img = tifffile.imread(quadrant_slide, level=0)
    want = np.stack([img[y : y + 64, x : x + 64].reshape(-1, 3).mean(0) for x, y in se.coords])
    assert len(se.coords) == (1024 // 64) ** 2 and se.patch_size_level0 == 64
    np.testing.assert_allclose(se.features.numpy(), want, atol=1e-3)


def test_model_sees_only_full_batches(cohort):
    emb, sizes = embedder(), []
    assert isinstance(emb.encoder, torch.nn.Module)
    emb.encoder.register_forward_hook(lambda m, i, o: sizes.append(len(i[0])))
    out = list(emb.embed(cohort[:3], num_workers=3))
    assert sum(len(se.coords) for se in out) % BATCH and set(sizes) == {BATCH}


@pytest.mark.gpu
def test_gpu_matches_oracle(cohort):
    for se in embedder("cuda").embed(cohort, num_workers=3):
        r = ref(next(s for s in cohort if Path(s).stem == se.wsi_id))
        np.testing.assert_array_equal(se.coords, r.coords)
        assert F.cosine_similarity(se.features, r.features).min() >= 0.9999


def test_verbosity_level_reaches_wsi_patching(tissue_slide, monkeypatch):
    seen, stream = [], Pipeline.stream
    monkeypatch.setattr(
        Pipeline, "stream", lambda self, **kw: (seen.append(kw["verbosity_level"]), stream(self, **kw))[1]
    )
    embedder(verbosity_level="INFO").embed_slide(tissue_slide)
    assert seen == ["INFO"]


def test_warmup_oom_fails_before_any_read(tissue_slide, monkeypatch):
    def oom(x):
        raise torch.OutOfMemoryError("CUDA out of memory")

    emb = embedder()
    monkeypatch.setattr(emb.encoder, "forward", oom)
    monkeypatch.setattr(Pipeline, "stream", lambda self, **kw: pytest.fail("read a slide before warmup"))
    with pytest.raises(RuntimeError, match="batch_size=13"):
        emb.embed_slide(tissue_slide)
