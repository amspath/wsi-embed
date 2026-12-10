"""wsi-patching's `PlanTissueFilter`, as the default pipeline sets it up: same tiles as the segmenter after the read,
and a fallback when the segmenter misses tissue."""

import numpy as np
import pytest
import torch
from conftest import SIZE, tissue_image, write_slide
from wsi_patching import NumpyStreamWriter, PatchExtractor, PlanTissueFilter, WSIGrid
from wsi_patching.core.chunking_and_batching import ReadWindowChunker, RegionReadAndBatch, TilePlanner
from wsi_patching.filtering import TissueSegmentationFilter, tissue_segmentation_filter


def grid(slide):
    return WSIGrid([slide], resolution=0.5, unit="mpp", use_gpu=False)


def plan(slide, stage):
    return (
        grid(slide)
        .then(TilePlanner(tile_size=64, stride=64))
        .then(stage)
        .then(ReadWindowChunker())
        .then(RegionReadAndBatch())
    )


def blind_segmenter(monkeypatch):
    cfg = {"input_size": 256, "normalize_mean": 0.0, "normalize_std": 1.0}
    model = lambda x: torch.full((1, 1, 256, 256), -1.0)
    monkeypatch.setattr(tissue_segmentation_filter, "load_model", lambda path, device: (model, cfg))


def tiles(pipe) -> dict[tuple[int, int], np.ndarray]:
    out = {}
    for _, ims, coords, _ in pipe.to(NumpyStreamWriter(dtype=np.uint8)).stream(num_workers=1):
        out |= {tuple(c): im for c, im in zip(np.asarray(coords).tolist(), ims)}
    return out


def test_same_tiles_and_pixels_as_filtering_after_the_read(tissue_slide):
    after = tiles(grid(tissue_slide).then(PatchExtractor(tile_size=64, stride=64)).then(TissueSegmentationFilter()))
    before = tiles(plan(tissue_slide, PlanTissueFilter(fallback=True)))
    assert after and after.keys() == before.keys()
    assert all(np.array_equal(after[k], before[k]) for k in after)


def test_falls_back_to_stained_area_when_the_segmenter_misses(tmp_path, monkeypatch):
    img = tissue_image(0)
    slide = write_slide(tmp_path / "tissue.tif", img)
    blind_segmenter(monkeypatch)
    with pytest.warns(UserWarning, match="adding stained and dark areas"):
        kept = tiles(plan(slide, PlanTissueFilter(fallback=True)))
    stained = img.max(-1) - img.min(-1) > 0.05 * img.max(-1)
    truth = {
        (x, y) for x in range(0, SIZE, 64) for y in range(0, SIZE, 64) if stained[y : y + 64, x : x + 64].mean() > 0.6
    }
    assert truth and truth <= kept.keys()


def test_fallback_keeps_pale_grey_tissue(tmp_path, monkeypatch):
    img = np.full((SIZE, SIZE, 3), 218, np.uint8)
    img[256:768, 256:768] = 210
    img[:, :64] = (40, 160, 80)
    slide = write_slide(tmp_path / "pale.tif", img)
    blind_segmenter(monkeypatch)
    with pytest.warns(UserWarning):
        kept = tiles(plan(slide, PlanTissueFilter(fallback=True)))
    pale = {(x, y) for x in range(256, 768, 64) for y in range(256, 768, 64)}
    ink = {(0, y) for y in range(0, SIZE, 64)}
    assert kept.keys() == pale | ink
