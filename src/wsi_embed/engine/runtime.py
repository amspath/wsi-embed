"""Device, precision, warmup, compile, timings and async device-to-host copies for the model loop."""

from __future__ import annotations

import threading
import time
import warnings
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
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
    "fp16-weights": Plan(torch.float16, None),
    "bf16-weights": Plan(torch.bfloat16, None),
}
LOSSY = {"bf16", "bf16-weights"}


def pick_device(device: str | torch.device | None = None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def precision_plan(spec: EncoderSpec, precision: Precision = "auto") -> Plan:
    if precision == "auto":
        return Plan(torch.float32, spec.autocast_dtype)
    if precision not in _GLOBAL:
        raise ValueError(f"precision must be 'auto' or one of {list(_GLOBAL)}, got {precision!r}")
    if precision in LOSSY:
        warnings.warn(
            f"precision={precision!r} drifts more from fp32 than fp16 (min cosine down to 0.74 on the presets) and is "
            "not faster on GPUs with fp16 tensor cores. Use 'fp16' or 'fp16-weights' unless the model needs bf16.",
            stacklevel=2,
        )
    return _GLOBAL[precision]


def prepare(enc: Encoder, device: torch.device, plan: Plan) -> Encoder:
    """Move an `nn.Module` encoder to `device` and `plan.weights`, in eval mode and `channels_last`."""
    if isinstance(enc, nn.Module):
        enc.to(device=device, dtype=plan.weights).to(memory_format=torch.channels_last).eval()
    return enc


def autocast(device: torch.device, plan: Plan) -> AbstractContextManager:
    return torch.autocast(device.type, dtype=plan.autocast, enabled=plan.autocast is not None)


class Timings:
    """Seconds and calls per row. GPU work is timed with CUDA events, which are read once they fired."""

    def __init__(self, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self._rows: defaultdict[str, list[float]] = defaultdict(lambda: [0.0, 0])
        self._events: deque[tuple[str, torch.cuda.Event, torch.cuda.Event]] = deque()
        self._lock = threading.Lock()

    def add(self, row: str, seconds: float, calls: int = 1) -> None:
        with self._lock:
            r = self._rows[row]
            r[0] += seconds
            r[1] += calls

    @contextmanager
    def gpu(self, row: str) -> Generator[None]:
        """Time the device work queued on the current stream inside the block."""
        if not self.cuda:
            with self.host(row):
                yield
            return
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self._events.append((row, start, end))
        self._fold(wait=False)

    def run(self, row: str, fn: Callable[[], object]) -> None:
        with self.host(row):
            fn()

    @contextmanager
    def host(self, row: str) -> Generator[None]:
        t = time.perf_counter()
        yield
        self.add(row, time.perf_counter() - t)

    def rows(self) -> dict[str, tuple[float, int]]:
        """`row -> (seconds, calls)`. Waits for pending CUDA events."""
        self._fold(wait=True)
        with self._lock:
            return {k: (s, int(n)) for k, (s, n) in self._rows.items()}

    def _fold(self, wait: bool) -> None:
        while self._events and (wait or self._events[0][2].query()):
            row, start, end = self._events.popleft()
            end.synchronize()
            self.add(row, start.elapsed_time(end) / 1000)


def table(rows: Mapping[str, tuple[float, int]]) -> str:
    """Rows sorted by seconds: name, calls, seconds and ms per call."""
    lines = [f"{'row':32} {'calls':>8} {'seconds':>10} {'ms/call':>10}"]
    for k, (s, n) in sorted(rows.items(), key=lambda kv: -kv[1][0]):
        lines.append(f"{k:32} {n:8d} {s:10.3f} {s / max(n, 1) * 1000:10.3f}")
    return "\n".join(lines)


Model = Callable[[Tensor], Tensor]


def compiled(enc: Encoder, cuda_graphs: bool = False) -> Model:
    """`enc` under `torch.compile` for one fixed input shape.

    With `cuda_graphs`, each call replays a CUDA graph and returns a copy of its output, since the next replay
    overwrites it.
    """
    fn = torch.compile(enc, dynamic=False, mode="reduce-overhead" if cuda_graphs else None)
    if not cuda_graphs:
        return fn

    def replay(x: Tensor) -> Tensor:
        torch.compiler.cudagraph_mark_step_begin()
        return fn(x).clone()

    return replay


@torch.inference_mode()
def forward(enc: Encoder, x: Tensor, plan: Plan, timings: Timings | None = None, model: Model | None = None) -> Tensor:
    """uint8 (B, 3, H, W) tiles -> (B, D) features, preprocessed and run under the precision plan.

    `model` runs in place of `enc`, for a compiled `enc`. With `timings`, adds to the rows `preprocess` and
    `model:<encoder>`.
    """
    timed = timings.gpu if timings else lambda row: nullcontext()
    with autocast(x.device, plan):
        with timed("preprocess"):
            x = model_input(enc, x, plan.weights)
        with timed(f"model:{enc.spec.name}"):
            return (enc if model is None else model)(x)


def warmup(
    enc: Encoder, batch_size: int, device: torch.device, plan: Plan, model: Model | None = None, calls: int = 1
) -> None:
    """`calls` forward passes at full batch size, so running out of memory fails before any slide is read.

    A compiled `model` compiles here, and records its CUDA graph from the third call on.
    """
    t = enc.spec.tile_size
    x = torch.randint(0, 256, (batch_size, 3, t, t), dtype=torch.uint8, device=device)
    try:
        for _ in range(calls):
            forward(enc, x, plan, model=model)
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
