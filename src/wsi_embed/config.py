"""Run config with YAML round-trip, and the per-encoder hash of everything that changes the features on disk."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import yaml

from wsi_embed.encoders.spec import EncoderSpec

Precision = Literal["auto", "fp32", "fp16", "bf16", "fp16-weights", "bf16-weights"]
SPEC_IGNORED = ("license", "gated", "sources")
STAGE_IGNORED = frozenset({"slides", "use_gpu", "batch_size"})
PASSIVE_STAGES = frozenset({"SlidePreview"})


@dataclass
class EmbedConfig:
    slides: list[str] = field(default_factory=list)
    """Slide paths, globs, or one CSV with `slide_id,path`."""
    encoders: list[str] = field(default_factory=list)
    out: str = "features"
    batch_size: int = 256
    batch_sizes: dict[str, int] = field(default_factory=dict)
    """Per-encoder batch size, overrides `batch_size`."""
    precision: Precision = "auto"
    compile: bool = False
    cuda_graphs: bool = False
    """Replay each forward pass as a CUDA graph. Implies `compile`."""
    dtype: Literal["float16", "float32"] = "float16"
    compression: Literal["none", "lzf"] = "none"
    keep_meta: bool = False
    preview: bool = False
    """Write a PNG per slide and patching group of what was patched to `<out>/previews/<group>/`."""
    shard: str | None = None
    """`i/n`, or None to read it from the environment: RANK and WORLD_SIZE, or the SLURM task."""
    retry_failed: bool = False
    num_workers: int = 4
    progress: bool = True
    profile: bool = False
    verbosity_level: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"] = "WARNING"
    """wsi-patching log level."""

    def to_yaml(self) -> str:
        return yaml.safe_dump(asdict(self), sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> EmbedConfig:
        return cls(**(yaml.safe_load(text) or {}))


def env_shard() -> tuple[int, int]:
    """`(i, n)` from RANK and WORLD_SIZE, else from the SLURM array task and `srun` task. Without any, `(0, 1)`.

    Under SLURM, array task `a` of `na`, each with `srun` task `t` of `nt`, is shard `a * nt + t` of `na * nt`.
    The array must be 0-based and contiguous.
    """
    e = os.environ
    if "RANK" in e or "WORLD_SIZE" in e:
        return int(e.get("RANK", 0)), int(e.get("WORLD_SIZE", 1))
    i, n = int(e.get("SLURM_PROCID", 0)), int(e.get("SLURM_NTASKS", 1))
    if "SLURM_ARRAY_TASK_ID" in e:
        count = e.get("SLURM_ARRAY_TASK_COUNT") or int(e["SLURM_ARRAY_TASK_MAX"]) + 1
        i, n = int(e["SLURM_ARRAY_TASK_ID"]) * n + i, int(count) * n
    return i, n


def parse_shard(shard: str | tuple[int, int] | None = None) -> tuple[int, int]:
    """`(i, n)` from `"i/n"`, a tuple, or `env_shard()` when None."""
    shard = env_shard() if shard is None else shard
    try:
        i, n = map(int, shard.split("/")) if isinstance(shard, str) else shard
    except ValueError:
        raise ValueError(f"shard must look like i/n, got {shard!r}") from None
    if not 0 <= i < n:
        raise ValueError(f"shard must be i/n with 0 <= i < n, got {i}/{n}")
    return i, n


def describe_pipeline(pipeline: Any) -> list[dict[str, Any]]:
    """Stages of a wsi-patching pipeline and the params that change pixels. Paths, speed knobs and stages that only
    observe, such as `SlidePreview`, are left out."""

    def keep(v: Any) -> bool:
        return isinstance(v, (int, float, str, bool, type(None), type)) or (
            isinstance(v, (list, tuple)) and all(map(keep, v))
        )

    def value(v: Any) -> Any:
        return v.__name__ if isinstance(v, type) else v

    return [
        {"stage": type(s).__name__}
        | {
            k: value(v)
            for k, v in sorted(getattr(s, "params", vars(s)).items())
            if not k.startswith("_") and k not in STAGE_IGNORED and keep(v)
        }
        for s in pipeline.stages
        if type(s).__name__ not in PASSIVE_STAGES
    ]


def config_hash(spec: EncoderSpec, patching: list[dict[str, Any]], precision: str, dtype: str) -> str:
    """Hash of everything that changes the numbers on disk for one encoder. Stable across processes."""
    spec_d = {k: v for k, v in spec.to_dict().items() if k not in SPEC_IGNORED}
    blob = json.dumps(
        {"spec": spec_d, "patching": patching, "precision": precision, "dtype": dtype},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
