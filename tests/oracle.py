"""Slow, single-thread CPU reference path. The engine is tested against it."""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from wsi_patching.backends.cupy_numpy import ensure_numpy
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.writers.stream_writers.stream_writer_base import StreamWriterBase

from wsi_embed import Encoder
from wsi_embed.engine.embedder import default_pipeline


class OracleResult(NamedTuple):
    features: Tensor
    coords: np.ndarray
    patch_size_level0: int


class RawWriter(StreamWriterBase):
    def stream(self, batch: CollatedPatchBatch) -> Iterator[tuple[np.ndarray, np.ndarray, float]]:
        yield ensure_numpy(batch.patches), np.asarray(batch.coords), batch.level0_scale


@torch.no_grad()
def oracle(slide: str, enc: Encoder) -> OracleResult:
    """Features, level-0 top-left coords and level-0 patch size for every patch of the default pipeline."""
    spec = enc.spec
    feats, coords, scale = [torch.empty(0, spec.embed_dim)], [np.empty((0, 2))], 1.0
    for imgs, c, scale in default_pipeline([slide], spec, use_gpu=False).to(RawWriter()).stream(num_workers=1):
        feats.append(enc.forward(enc.preprocess(torch.from_numpy(imgs).permute(0, 3, 1, 2))))
        coords.append(c * scale)
    return OracleResult(
        torch.cat(feats), np.rint(np.concatenate(coords)).astype(np.int64), round(spec.tile_size * scale)
    )
