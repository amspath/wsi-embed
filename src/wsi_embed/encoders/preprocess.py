"""Turn uint8 tiles into model input: resize, center crop and normalize, as the encoder spec says."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from wsi_embed.encoders.spec import EncoderSpec


def preprocess(x: Tensor, spec: EncoderSpec) -> Tensor:
    """uint8 (B, 3, H, W) -> float (B, 3, input_size, input_size): resize, center crop, normalize."""
    x = x.float() / 255
    s = spec.input_size
    if spec.interpolation != "none" and x.shape[-2:] != (s, s):
        x = F.interpolate(x, size=(s, s), mode=spec.interpolation, antialias=spec.interpolation != "nearest")
    if spec.center_crop:
        top, left = (x.shape[-2] - s) // 2, (x.shape[-1] - s) // 2
        x = x[..., top : top + s, left : left + s]
    mean, std = (torch.tensor(v, dtype=x.dtype, device=x.device).view(1, 3, 1, 1) for v in (spec.mean, spec.std))
    return (x - mean) / std
