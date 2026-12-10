"""The CPU oracle agrees with the patching dry run."""

import numpy as np
from conftest import SIZE, tissue_image, write_slide
from oracle import oracle
from wsi_patching import NumpyStreamWriter, OtsuFilter, PatchExtractor, WSIGrid
from wsi_patching.core.chunking_and_batching import ReadWindowChunker

from wsi_embed import load_encoder
from wsi_embed.engine.embedder import default_pipeline


def dry_run_count(pipe) -> int:
    audit = pipe.dry_run(num_workers=1).get_audit()
    return sum(len(s["kept"]) for s in audit["by_slide"].values())


def test_tissue_slide_matches_dry_run(tissue_slide):
    enc = load_encoder("vit-tiny-random")
    feats, coords, size = oracle(tissue_slide, enc)
    n = dry_run_count(default_pipeline([tissue_slide], enc.spec, use_gpu=False))
    assert n > 0
    assert feats.shape == (n, 192) and coords.shape == (n, 2)
    assert size == 64 and not feats.isnan().any()
    assert len({tuple(c) for c in coords}) == n and (coords % 64 == 0).all()


def test_blank_slide_is_empty(blank_slide):
    feats, coords, _ = oracle(blank_slide, load_encoder("vit-tiny-random"))
    assert feats.shape == (0, 192) and coords.shape == (0, 2) and coords.dtype == np.int64


def test_default_drops_noisy_glass_that_otsu_keeps(tmp_path):
    glass = np.random.default_rng(0).normal(240, 4, (SIZE, SIZE, 3)).clip(0, 255).astype(np.uint8)
    slide = write_slide(tmp_path / "glass.tif", glass)
    otsu = (
        WSIGrid([slide], resolution=0.5, unit="mpp", use_gpu=False)
        .then(PatchExtractor(tile_size=64, stride=64))
        .then(OtsuFilter())
    )
    assert dry_run_count(otsu) > 0
    assert dry_run_count(default_pipeline([slide], load_encoder("vit-tiny-random").spec, use_gpu=False)) == 0


def test_window_size_changes_resampled_patches(tmp_path):
    slide = write_slide(tmp_path / "s.tif", tissue_image(0), mpp=0.499)

    def patches(mws):
        pipe = default_pipeline([slide], load_encoder("vit-tiny-random").spec, use_gpu=False)
        pipe.stages[3] = ReadWindowChunker(max_window_size=mws)
        stream = pipe.to(NumpyStreamWriter(layout="NHWC")).stream()
        return {tuple(c): im for _, ims, cs, _ in stream for im, c in zip(ims, np.asarray(cs))}

    a, b = patches(4992), patches(128)
    assert a.keys() == b.keys()
    assert any(not np.array_equal(a[k], b[k]) for k in a)
