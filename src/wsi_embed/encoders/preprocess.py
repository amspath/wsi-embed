"""Turn uint8 tiles into model input: resize, center crop and normalize, as the encoder spec says."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from wsi_embed.encoders.spec import Encoder, EncoderSpec


def preprocess(x: Tensor, spec: EncoderSpec) -> Tensor:
    """uint8 (B, 3, H, W) -> float (B, 3, input_size, input_size): resize, center crop, normalize.

    Bilinear and bicubic resizes give the same uint8 values as PIL's `Image.resize`.
    """
    s = spec.input_size
    if spec.interpolation in PIL_FILTERS:
        x = pil_resize(x, s, spec.interpolation)
    elif spec.interpolation == "nearest" and x.shape[-2:] != (s, s):
        x = F.interpolate(x, size=(s, s), mode="nearest")
    x = x.float() / 255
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


PIL_BITS = 22
PIL_FILTERS = {
    "bilinear": (1.0, lambda x: np.where(x < 1, 1 - x, 0.0)),
    "bicubic": (
        2.0,
        lambda x: np.where(
            x < 1, (1.5 * x - 2.5) * x * x + 1, np.where(x < 2, (((x - 5) * x + 8) * x - 4) * -0.5, 0.0)
        ),
    ),
}


@lru_cache
def pil_coeffs(n_in: int, n_out: int, mode: str) -> tuple[Tensor, Tensor]:
    """Tap indices (n_out, K) and fixed-point weights (n_out, K), computed as Pillow's `precompute_coeffs` does."""
    support, kernel = PIL_FILTERS[mode]
    scale = n_in / n_out
    fscale = max(scale, 1.0)
    support *= fscale
    center = (np.arange(n_out) + 0.5) * scale
    lo = np.maximum(np.trunc(center - support + 0.5), 0).astype(np.int64)
    count = np.minimum(np.trunc(center + support + 0.5), n_in).astype(np.int64) - lo
    taps = np.arange(int(np.ceil(support)) * 2 + 1)
    w = np.where(taps < count[:, None], kernel(np.abs((taps + lo[:, None] - center[:, None] + 0.5) * (1 / fscale))), 0)
    total = np.zeros(n_out)
    for k in taps:
        total += w[:, k]
    w = w / np.where(total == 0, 1, total)[:, None] * (1 << PIL_BITS)
    w = np.trunc(np.where(w < 0, w - 0.5, w + 0.5))
    idx = np.minimum(lo[:, None] + taps, n_in - 1)
    return torch.from_numpy(idx), torch.from_numpy(w.astype(np.int32))


def _resample_last(x: Tensor, n_out: int, mode: str) -> Tensor:
    idx, w = (t.to(x.device) for t in pil_coeffs(x.shape[-1], n_out, mode))
    acc = torch.full((*x.shape[:-1], n_out), 1 << (PIL_BITS - 1), dtype=torch.int32, device=x.device)
    for k in range(idx.shape[1]):
        acc += x[..., idx[:, k]] * w[:, k]
    return (acc >> PIL_BITS).clamp_(0, 255)


def pil_resize(x: Tensor, size: int, mode: str) -> Tensor:
    """uint8 (..., H, W) -> int32 (..., size, size) with PIL's uint8 fixed-point resample: width first, then height."""
    x = x.int()
    if x.shape[-1] != size:
        x = _resample_last(x, size, mode)
    if x.shape[-2] != size:
        x = _resample_last(x.transpose(-1, -2), size, mode).transpose(-1, -2)
    return x
