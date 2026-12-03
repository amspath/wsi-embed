"""`Embedder` and the default patching pipeline built from an encoder spec."""

from __future__ import annotations

from collections.abc import Sequence

from wsi_patching import LowContrastBackgroundFilter, OtsuFilter, PatchExtractor, PenArtifactFilter, WSIGrid
from wsi_patching.core.pipeline import Pipeline

from wsi_embed.encoders.spec import EncoderSpec


def default_pipeline(slides: Sequence[str], spec: EncoderSpec, use_gpu: bool = True) -> Pipeline:
    """Unsealed default patching for `spec`: read at spec mpp, grid of spec tiles, drop glass, background and pen."""
    return (
        WSIGrid(list(slides), resolution=spec.mpp, unit="mpp", fallback_mode="resample", use_gpu=use_gpu)
        .then(PatchExtractor(tile_size=spec.tile_size, stride=spec.tile_size))
        .then(LowContrastBackgroundFilter())
        .then(OtsuFilter())
        .then(PenArtifactFilter())
    )
