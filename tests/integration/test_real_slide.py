"""Smoke test on a real Aperio slide on the GPU."""

import pytest
import tifffile

from wsi_embed import Embedder


@pytest.mark.gpu
@pytest.mark.slow
def test_real_slide_on_gpu(real_slide):
    emb = Embedder("vit-tiny-random", device="cuda", progress=False)
    se = emb.embed_slide(real_slide)
    audit = emb.pipeline([real_slide]).dry_run(num_workers=1).get_audit()
    n = sum(len(s["kept"]) for s in audit["by_slide"].values())
    h, w = tifffile.TiffFile(real_slide).pages[0].shape[:2]
    assert n > 0 and se.features.shape == (n, 192) and not se.features.isnan().any()
    assert (se.coords >= 0).all() and (se.coords < [w, h]).all()
