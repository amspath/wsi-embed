"""Device, precision, warmup, compile and async device-to-host copies for the model loop."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import NamedTuple, cast

import torch
from torch import Tensor, nn

from wsi_embed.config import Precision
from wsi_embed.encoders.preprocess import model_input
from wsi_embed.encoders.spec import Encoder, EncoderSpec


class Plan(NamedTuple):
    """Weights and model input in `weights`. The forward pass runs under autocast to `autocast`, if set."""

    weights: torch.dtype
    autocast: torch.dtype | None


_GLOBAL = {
    "fp32": Plan(torch.float32, None),
    "fp16": Plan(torch.float32, torch.float16),
    "bf16": Plan(torch.float32, torch.bfloat16),
    "bf16-weights": Plan(torch.bfloat16, None),
}


def pick_device(device: str | torch.device | None = None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def precision_plan(spec: EncoderSpec, precision: Precision = "auto") -> Plan:
    if precision == "auto":
        return Plan(torch.float32, spec.autocast_dtype)
    if precision not in _GLOBAL:
        raise ValueError(f"precision must be 'auto' or one of {list(_GLOBAL)}, got {precision!r}")
    return _GLOBAL[precision]


def prepare(enc: Encoder, device: torch.device, plan: Plan) -> Encoder:
    """Move an `nn.Module` encoder to `device` and `plan.weights`, in eval mode and `channels_last`."""
    if isinstance(enc, nn.Module):
        enc.to(device=device, dtype=plan.weights).to(memory_format=torch.channels_last).eval()
    return enc


def autocast(device: torch.device, plan: Plan) -> AbstractContextManager:
    return torch.autocast(device.type, dtype=plan.autocast, enabled=plan.autocast is not None)


@torch.inference_mode()
def forward(enc: Encoder, x: Tensor, plan: Plan) -> Tensor:
    """uint8 (B, 3, H, W) tiles -> (B, D) features, preprocessed and run under the precision plan."""
    with autocast(x.device, plan):
        return enc(model_input(enc, x, plan.weights))


def warmup(enc: Encoder, batch_size: int, device: torch.device, plan: Plan) -> None:
    """One forward pass at full batch size, so running out of memory fails before any slide is read."""
    t = enc.spec.tile_size
    x = torch.randint(0, 256, (batch_size, 3, t, t), dtype=torch.uint8, device=device)
    try:
        forward(enc, x, plan)
    except torch.OutOfMemoryError as e:
        raise RuntimeError(
            f"encoder {enc.spec.name!r} ran out of GPU memory at batch_size={batch_size}. "
            "Use a smaller batch_size, or embed with fewer encoders per run."
        ) from e
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()


class AsyncD2H:
    """Copies device tensors to pinned host buffers on a side stream, so the model stream never waits on the host.

    `copy(x)` returns a getter. It blocks until the copy is done and returns a host tensor that stays valid until
    `depth` more copies were started. On CPU the getter returns `x`.
    """

    def __init__(self, device: torch.device, depth: int = 2) -> None:
        self.cuda, self.depth, self._i = device.type == "cuda", depth, 0
        self._slots: list[tuple[Tensor, torch.cuda.Event] | None] = [None] * depth
        self.stream = torch.cuda.Stream(device) if self.cuda else None

    def copy(self, x: Tensor) -> Callable[[], Tensor]:
        if not self.cuda:
            return lambda: x
        i, self._i = self._i, (self._i + 1) % self.depth
        slot = self._slots[i]
        if slot is None or slot[0].shape != x.shape or slot[0].dtype != x.dtype:
            slot = self._slots[i] = torch.empty(x.shape, dtype=x.dtype, pin_memory=True), torch.cuda.Event()
        buf, done = slot
        done.synchronize()
        stream = cast(torch.cuda.Stream, self.stream)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        x.record_stream(stream)
        with torch.cuda.stream(stream):
            buf.copy_(x, non_blocking=True)
            done.record(stream)
        return lambda: (done.synchronize(), buf)[1]
