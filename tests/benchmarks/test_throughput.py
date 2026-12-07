"""Throughput per preset and batch size, a multi-encoder group vs separate runs, and the ViT-L GPU busy target."""

from dataclasses import replace

import pytest
import timm
import torch
from bench import cached_slides, need, save, timed

from wsi_embed import Embedder, wrap
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM

pytestmark = [pytest.mark.benchmark, pytest.mark.gpu]

PRESETS = [
    *((p, "auto") for p in ["resnet50-tv", "uni2-h", "virchow2", "h-optimus-1", "conch-v1.5", "pathryoshka-b"]),
    ("uni2-h", "fp16"),
]
VIT_L = replace(
    VIT_TINY_RANDOM, name="vit-l-random", embed_dim=1024, tile_size=224, input_size=224, autocast_dtype=torch.float16
)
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
    with torch.random.fork_rng():
        torch.manual_seed(0)
        enc = wrap(timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0), VIT_L)
    r = timed(Embedder(enc, batch_size=512, progress=False, **kw), slides, real_slide)
    mode = next(iter(kw), "eager")
    save(
        f"vit-l-target-{mode}",
        {"slides": slides, "batch_size": 512, "mode": mode, "target_busy_pct": TARGET_BUSY_PCT} | r,
    )
