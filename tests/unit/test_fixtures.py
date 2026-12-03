"""The synthetic slide fixtures behave as the tests expect."""

import numpy as np
import pytest
from fastslide import FastSlide
from wsi_patching import (
    LowContrastBackgroundFilter,
    NumpyStreamWriter,
    OtsuFilter,
    PatchExtractor,
    PenArtifactFilter,
    WSIGrid,
)


def default_pipeline(slide: str, filters: bool = True):
    p = WSIGrid([slide], resolution=0.5, unit="mpp", use_gpu=False).then(PatchExtractor(tile_size=256, stride=256))
    if filters:
        p = p.then(LowContrastBackgroundFilter()).then(OtsuFilter()).then(PenArtifactFilter())
    return p.to(NumpyStreamWriter(layout="NHWC"))


def count_patches(slide: str, filters: bool = True) -> int:
    return sum(len(imgs) for _, imgs, _, _ in default_pipeline(slide, filters).stream())


def test_tissue_slide_reads_mpp(tissue_slide):
    assert FastSlide.from_file_path(tissue_slide).mpp == pytest.approx((0.5, 0.5))


def test_tissue_slide_yields_patches(tissue_slide):
    assert count_patches(tissue_slide) > 0


def test_blank_slide_yields_none(blank_slide):
    assert count_patches(blank_slide) == 0


def test_corrupt_slide_raises(corrupt_slide):
    with pytest.raises(Exception):
        count_patches(corrupt_slide)


def test_quadrant_slide_colors(quadrant_slide):
    seen = {
        tuple(c): img[0, 0].tolist()
        for _, imgs, coords, _ in default_pipeline(quadrant_slide, False).stream()
        for img, c in zip(imgs, np.asarray(coords))
    }
    assert len(seen) == 16
    assert seen[(0, 0)] == [200, 50, 50] and seen[(768, 768)] == [200, 200, 50]


def test_cohort_is_distinct(cohort):
    first = [np.asarray(FastSlide.from_file_path(s).read_region((0, 0), 0, (1024, 1024))) for s in cohort]
    assert len(cohort) == 5
    assert all(not np.array_equal(first[0], f) for f in first[1:])


def test_real_slide_yields_patches(real_slide):
    assert count_patches(real_slide) > 0
