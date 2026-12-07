"""Throughput per preset and batch size, a multi-encoder group vs separate runs, and the ViT-L GPU busy target."""

import pytest
import torch
from bench import cached_slides, need, save, timed, vit_l

from wsi_embed import Embedder

pytestmark = [pytest.mark.benchmark, pytest.mark.gpu]

PRESETS = [
    *((p, "auto") for p in ["resnet50-tv", "uni2-h", "virchow2", "h-optimus-1", "conch-v1.5", "pathryoshka-b"]),
    ("uni2-h", "fp16"),
]
TARGET_BUSY_PCT = 90


@pytest.fixture(scope="module")
def slides():
    return cached_slides()


@pytest.fixture(autouse=True)
def free_gpu():
    yield
    torch.cuda.empty_cache()


@pytest.mark.parametrize("preset,precision", PRESETS)
def test_preset_throughput(preset, precision, slides, real_slide):
    need(preset)
    rows = {
        bs: timed(Embedder(preset, batch_size=bs, precision=precision, progress=False), slides[:1], real_slide)
        for bs in (64, 256)
    }
    name = f"preset-{preset}" + ("" if precision == "auto" else f"-{precision}")
    save(name, {"slides": slides[:1], "precision": precision, "batch_sizes": rows})


def test_group_vs_separate(slides, real_slide):
    names = ["virchow2", "virchow2-cls"]
    need(*names)
    group = timed(Embedder(names, progress=False), slides[:1], real_slide)
    separate = {n: timed(Embedder(n, progress=False), slides[:1], real_slide) for n in names}
    secs = sum(r["seconds"] for r in separate.values())
    save(
        "group-vs-separate",
        {"encoders": names, "group": group, "separate": separate, "speedup": round(secs / group["seconds"], 2)},
    )


@pytest.mark.parametrize("kw", [{}, {"cuda_graphs": True}], ids=["eager", "cuda-graphs"])
def test_vit_l_gpu_busy(slides, real_slide, kw):
    r = timed(Embedder(vit_l(), batch_size=512, progress=False, **kw), slides, real_slide)
    mode = next(iter(kw), "eager")
    save(
        f"vit-l-target-{mode}",
        {"slides": slides, "batch_size": 512, "mode": mode, "target_busy_pct": TARGET_BUSY_PCT} | r,
    )
