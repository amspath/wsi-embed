"""Turn uint8 tiles into model input: resize, center crop and normalize, as the encoder spec says."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from wsi_embed.encoders.spec import Encoder, EncoderSpec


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


def as_nchw(patches: Any) -> Tensor:
    """uint8 (B, H, W, 3) numpy or cupy -> uint8 (B, 3, H, W) torch view on the same memory, no copy."""
    return torch.from_dlpack(patches).permute(0, 3, 1, 2)


def model_input(enc: Encoder, x: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """`enc.preprocess(x)` as contiguous `channels_last` in `dtype`, on the device of `x`."""
    return enc.preprocess(x).to(dtype=dtype, memory_format=torch.channels_last)
