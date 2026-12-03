"""The CPU oracle agrees with the patching dry run."""

import numpy as np
from oracle import oracle

from wsi_embed import load_encoder
from wsi_embed.engine.embedder import default_pipeline


def dry_run_count(slide, spec) -> int:
    audit = default_pipeline([slide], spec, use_gpu=False).dry_run(num_workers=1).get_audit()
    return sum(len(s["kept"]) for s in audit["by_slide"].values())


def test_tissue_slide_matches_dry_run(tissue_slide):
    enc = load_encoder("vit-tiny-random")
    feats, coords, size = oracle(tissue_slide, enc)
    n = dry_run_count(tissue_slide, enc.spec)
    assert n > 0
    assert feats.shape == (n, 192) and coords.shape == (n, 2)
    assert size == 64 and not feats.isnan().any()
    assert len({tuple(c) for c in coords}) == n and (coords % 64 == 0).all()


def test_blank_slide_is_empty(blank_slide):
    feats, coords, _ = oracle(blank_slide, load_encoder("vit-tiny-random"))
    assert feats.shape == (0, 192) and coords.shape == (0, 2) and coords.dtype == np.int64
