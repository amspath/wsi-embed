"""`EncoderSpec` says how an encoder reads and preprocesses tiles. `Encoder` and `wrap()` define the model."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from wsi_embed.encoders.preprocess import preprocess

INTERPOLATIONS = ("bilinear", "bicubic", "nearest", "none")
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SOURCES = frozenset({"card", "official-code", "trident", "wsi-embed"})
_SHA = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    embed_dim: int
    mpp: float
    tile_size: int
    input_size: int
    interpolation: str
    center_crop: bool
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    autocast_dtype: torch.dtype | None
    nested_dims: tuple[int, ...] = ()
    hub_repo: str | None = None
    hub_revision: str | None = None
    preset_version: int = 1
    license: str = "unknown"
    gated: bool = False
    sources: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for ok, problem in self._rules():
            if not ok:
                raise ValueError(f"EncoderSpec {self.name!r}: {problem}")

    def _rules(self) -> Iterator[tuple[bool, str]]:
        for f in ("embed_dim", "tile_size", "input_size", "mpp"):
            yield getattr(self, f) > 0, f"{f} must be > 0, got {getattr(self, f)}"
        yield self.interpolation in INTERPOLATIONS, f"interpolation must be one of {INTERPOLATIONS}"
        yield (
            self.interpolation != "none"
            or self.tile_size == self.input_size
            or (self.center_crop and self.tile_size > self.input_size),
            f"interpolation 'none' needs tile_size == input_size or a center crop, "
            f"got {self.tile_size} -> {self.input_size}",
        )
        yield len(self.mean) == 3 and len(self.std) == 3, "mean and std need 3 values each"
        yield all(s > 0 for s in self.std), f"std must be > 0, got {self.std}"
        dims = (self.embed_dim, *self.nested_dims)
        yield (
            all(a > b > 0 for a, b in zip(dims, dims[1:])),
            f"nested_dims must be strictly descending and < embed_dim, got {self.nested_dims}",
        )
        yield self.autocast_dtype is None or isinstance(self.autocast_dtype, torch.dtype), "autocast_dtype not a dtype"
        yield set(self.sources) <= set(self.__dataclass_fields__), f"unknown sources keys {set(self.sources)}"
        yield set(self.sources.values()) <= SOURCES, f"sources values must be in {sorted(SOURCES)}"
        yield (
            self.hub_revision is None or bool(_SHA.fullmatch(self.hub_revision)),
            f"hub_revision must be a 40 char hex sha, got {self.hub_revision!r}",
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain, YAML and JSON safe dict. `from_dict(to_dict())` gives an equal spec."""
        dtype = self.autocast_dtype
        return asdict(self) | {
            "mean": list(self.mean),
            "std": list(self.std),
            "nested_dims": list(self.nested_dims),
            "autocast_dtype": None if dtype is None else str(dtype).removeprefix("torch."),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EncoderSpec:
        d = dict(d) | {k: tuple(d[k]) for k in ("mean", "std", "nested_dims") if k in d}
        if isinstance(dtype := d.get("autocast_dtype"), str):
            d["autocast_dtype"] = getattr(torch, dtype)
        return cls(**d)


@runtime_checkable
class Encoder(Protocol):
    spec: EncoderSpec

    def __call__(self, x: Tensor) -> Tensor:
        """Runs `forward` with module hooks. Callers use this, not `forward`."""
        ...

    def forward(self, x: Tensor) -> Tensor:
        """(B, 3, S, S) preprocessed float -> (B, embed_dim)."""
        ...

    def preprocess(self, x: Tensor) -> Tensor:
        """(B, 3, H, W) uint8 -> (B, 3, S, S) model input."""
        ...


class WrappedEncoder(nn.Module):
    def __init__(self, module: nn.Module, spec: EncoderSpec) -> None:
        super().__init__()
        self.module = module
        self.spec = spec

    def forward(self, x: Tensor) -> Tensor:
        return self.module(x)

    def preprocess(self, x: Tensor) -> Tensor:
        return preprocess(x, self.spec)


def wrap(module: nn.Module, spec: EncoderSpec) -> WrappedEncoder:
    return WrappedEncoder(module, spec).eval()


@torch.no_grad()
def check_encoder(enc: Encoder, device: str | torch.device = "cpu", batch: int = 2) -> None:
    """Run one dummy batch. Raises ValueError unless the output is (batch, embed_dim)."""
    s = enc.spec
    x = torch.randint(0, 256, (batch, 3, s.tile_size, s.tile_size), dtype=torch.uint8, device=device)
    shape, want = tuple(enc(enc.preprocess(x)).shape), (batch, s.embed_dim)
    if shape != want:
        raise ValueError(f"encoder {s.name!r}: expected output shape {want}, got {shape}")
