"""Parity harness: a preset's GPU pipeline against its reference transform and forward, on real tiles."""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from oracle import RawWriter
from PIL import Image
from torch import Tensor, nn
from wsi_patching import LowContrastBackgroundFilter, OtsuFilter, PatchExtractor, PenArtifactFilter, WSIGrid

from wsi_embed import EncoderSpec, load_encoder
from wsi_embed.encoders.preprocess import as_nchw
from wsi_embed.engine.runtime import forward, precision_plan, prepare

N_TILES = 64
MIN_COSINE = 0.999
Reference = Callable[[list[Image.Image]], Tensor]
"""PIL tiles -> (N, D) features, with the model's own transform and forward on the GPU."""


def real_tiles(slide: str, spec: EncoderSpec, n: int = N_TILES) -> np.ndarray:
    """`n` uint8 (H, W, 3) tissue tiles spread over `slide`, read on the CPU at the spec mpp and tile size.

    The grid overlaps by three quarters of a tile, since the small real slide has fewer than `n` disjoint tiles.
    """
    pipe = (
        WSIGrid([slide], resolution=spec.mpp, unit="mpp", fallback_mode="resample", use_gpu=False)
        .then(PatchExtractor(tile_size=spec.tile_size, stride=spec.tile_size // 4))
        .then(LowContrastBackgroundFilter())
        .then(OtsuFilter())
        .then(PenArtifactFilter())
    )
    tiles = np.concatenate([imgs for imgs, _, _ in pipe.to(RawWriter()).stream(num_workers=1)])
    assert len(tiles) >= n, f"{slide} has {len(tiles)} tiles, need {n}"
    return tiles[np.linspace(0, len(tiles) - 1, n).astype(int)]


@torch.no_grad()
def check_parity(name: str, reference: Reference, slide: str) -> Tensor:
    """Per-tile cosine of our GPU path vs `reference`. Prints min and mean, and asserts min >= MIN_COSINE."""
    enc, dev = load_encoder(name), torch.device("cuda")
    plan = precision_plan(enc.spec)
    tiles = real_tiles(slide, enc.spec)
    ours = forward(prepare(enc, dev, plan), as_nchw(tiles).to(dev), plan).float()
    cos = F.cosine_similarity(ours, reference([Image.fromarray(t) for t in tiles]).float().to(dev))
    print(f"{name}: cosine min {cos.min():.6f}, mean {cos.mean():.6f} over {len(cos)} tiles")
    assert cos.min() >= MIN_COSINE, f"{name}: min cosine {cos.min():.6f} < {MIN_COSINE}"
    return cos


def card_reference(model: nn.Module, transform: Callable, dtype: torch.dtype | None = None, head=None) -> Reference:
    """The card's transform per PIL tile, then the card's forward on the GPU, under autocast to `dtype` if set."""
    model = model.cuda().eval()

    def reference(imgs: list[Image.Image]) -> Tensor:
        x = torch.stack([transform(i) for i in imgs]).cuda()
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            out = model(x)
        return out if head is None else head(out)

    return reference


def hub(spec: EncoderSpec) -> str:
    return f"hf-hub:{spec.hub_repo}@{spec.hub_revision}"
