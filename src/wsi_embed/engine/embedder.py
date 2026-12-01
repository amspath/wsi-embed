"""`Embedder` and the default patching pipeline built from an encoder spec."""

from __future__ import annotations

from collections.abc import Sequence

from wsi_patching import OtsuFilter, PatchExtractor, PenArtifactFilter, WSIGrid
from wsi_patching.core.pipeline import Pipeline

from wsi_embed.encoders.spec import EncoderSpec

MIN_TISSUE_FRACTION = 0.05


def default_pipeline(slides: Sequence[str], spec: EncoderSpec, use_gpu: bool = True) -> Pipeline:
    """Unsealed default patching for `spec`: read at spec mpp, grid of spec tiles, Otsu then pen filter."""
    return (
        WSIGrid(list(slides), resolution=spec.mpp, unit="mpp", fallback_mode="resample", use_gpu=use_gpu)
        .then(PatchExtractor(tile_size=spec.tile_size, stride=spec.tile_size))
        .then(OtsuFilter(min_tissue_fraction=MIN_TISSUE_FRACTION))
        .then(PenArtifactFilter())
    )
