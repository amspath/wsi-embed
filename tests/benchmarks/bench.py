"""Benchmark helpers: large cached slides, NVML GPU busy sampling, timed runs and one JSON of results per run."""

from __future__ import annotations

import json
import os
import platform
import threading
import time
import urllib.request
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import timm
import torch

from wsi_embed import Embedder, wrap
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM
from wsi_embed.encoders.registry import missing_weights
from wsi_embed.engine.embedder import versions

CACHE = Path(__file__).parents[1] / ".cache"
RESULTS = Path(__file__).parents[2] / "benchmarks" / "results"
OPENSLIDE = "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/"
BIG_SLIDES = ("CMU-1.svs", "CMU-2.svs", "CMU-3.svs")
VIT_L = replace(
    VIT_TINY_RANDOM, name="vit-l-random", embed_dim=1024, tile_size=224, input_size=224, autocast_dtype=torch.float16
)


def vit_l():
    """A ViT-L/16 at 224 with seeded random weights: real ViT-L compute without a weight download."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return wrap(timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0), VIT_L)


def cached_slides(names: tuple[str, ...] = BIG_SLIDES) -> list[str]:
    """OpenSlide test slides on local disk, downloaded once into `tests/.cache`. Skips the test when offline."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in names:
        if not (path := CACHE / name).exists():
            try:
                urllib.request.urlretrieve(OPENSLIDE + name, path.with_suffix(".part"))
            except OSError as e:
                pytest.skip(f"{name} unavailable offline: {e}")
            path.with_suffix(".part").rename(path)
    return [str(CACHE / n) for n in names]


def need(*names: str) -> None:
    if missing := missing_weights(list(names)):
        pytest.skip(f"weights not cached: {missing}")


class GpuBusy:
    """NVML GPU utilization of the current CUDA device, sampled at `hz` inside the `with` block."""

    def __init__(self, hz: float = 10) -> None:
        import pynvml

        pynvml.nvmlInit()
        uuid = f"GPU-{torch.cuda.get_device_properties(torch.cuda.current_device()).uuid}"
        self._read = lambda h=pynvml.nvmlDeviceGetHandleByUUID(uuid): pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        self._read()
        self.period, self.samples, self._stop = 1 / hz, list[int](), threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> GpuBusy:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        while not self._stop.wait(self.period):
            self.samples.append(self._read())

    @property
    def mean(self) -> float:
        return sum(self.samples) / max(len(self.samples), 1)


def timed(emb: Embedder, slides: list[str], warm: str, num_workers: int = 8) -> dict[str, Any]:
    """Embed `warm` to warm up, then time `slides`. `patches_per_s` counts each patch once, for all encoders."""
    for _ in emb.embed([warm], num_workers=num_workers):
        pass
    with GpuBusy() as busy:
        t = time.perf_counter()
        n = sum(len(x.coords) for x in emb.embed(slides, num_workers=num_workers))
        secs = time.perf_counter() - t
    patches = n // len(emb.encoders)
    return {
        "patches": patches,
        "seconds": round(secs, 3),
        "patches_per_s": round(patches / secs, 1),
        "gpu_busy_pct": round(busy.mean, 1),
        "gpu_busy_samples": len(busy.samples),
        "timings": {k: [round(s, 3), n] for k, (s, n) in emb.timings.items()},
    }


def host() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "")
    return {
        "node": platform.node(),
        "cpu": cpu or platform.processor(),
        "cpus": os.cpu_count(),
        "gpu": props.name,
        "gpu_memory_gb": round(props.total_memory / 2**30, 1),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }


def save(name: str, results: dict[str, Any]) -> Path:
    """Write `benchmarks/results/<name>-<date>.json` with host, GPU, versions and `results`."""
    now = datetime.now()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}-{now:%Y%m%d-%H%M%S}.json"
    doc = {"name": name, "date": now.isoformat(timespec="seconds"), "host": host(), "versions": versions()}
    path.write_text(json.dumps(doc | {"results": results}, indent=2) + "\n")
    return path
