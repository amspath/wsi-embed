"""Device pick, precision plans, warmup out-of-memory errors and async device-to-host copies."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from wsi_embed import wrap
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM as BASE
from wsi_embed.engine.runtime import AsyncD2H, Plan, forward, pick_device, precision_plan, prepare, warmup

SPEC = replace(BASE, name="tiny", embed_dim=8, tile_size=16, input_size=16)
F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16


def tiny() -> nn.Module:
    return nn.Sequential(nn.Conv2d(3, 8, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())


@pytest.mark.parametrize(
    "spec_dtype,precision,plan",
    [
        (None, "auto", Plan(F32, None)),
        (F16, "auto", Plan(F32, F16)),
        (BF16, "auto", Plan(F32, BF16)),
        (BF16, "fp32", Plan(F32, None)),
        (None, "fp16", Plan(F32, F16)),
        (F16, "bf16", Plan(F32, BF16)),
        (None, "fp16-weights", Plan(F16, None)),
        (F16, "bf16-weights", Plan(BF16, None)),
    ],
)
@pytest.mark.filterwarnings("ignore:precision=")
def test_precision_table(spec_dtype, precision, plan):
    assert precision_plan(replace(SPEC, autocast_dtype=spec_dtype), precision) == plan


@pytest.mark.parametrize("precision", ["bf16", "bf16-weights"])
def test_bf16_warns(precision):
    with pytest.warns(UserWarning, match="fp16"):
        precision_plan(SPEC, precision)


def test_unknown_precision():
    with pytest.raises(ValueError, match="precision"):
        precision_plan(SPEC, "int8")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "plan,out", [(Plan(F32, None), F32), (Plan(F32, BF16), BF16), (Plan(F16, None), F16), (Plan(BF16, None), BF16)]
)
def test_forward_runs_the_plan(plan, out):
    device = torch.device("cpu")
    enc = prepare(wrap(tiny(), SPEC), device, plan)
    x = torch.randint(0, 256, (4, 3, 16, 16), dtype=torch.uint8)
    assert forward(enc, x, plan).dtype == out


def test_pick_device():
    assert pick_device("cpu") == torch.device("cpu")
    assert pick_device().type == ("cuda" if torch.cuda.is_available() else "cpu")


def test_warmup_runs_full_batch():
    enc, seen = wrap(tiny(), SPEC), []
    enc.register_forward_hook(lambda m, i, o: seen.append(tuple(o.shape)))
    warmup(enc, 32, torch.device("cpu"), Plan(F32, None))
    assert seen == [(32, 8)]


def test_warmup_oom_names_encoder_and_batch_size(monkeypatch):
    enc = wrap(tiny(), SPEC)

    def oom(x):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(enc, "forward", oom)
    with pytest.raises(
        RuntimeError, match=r"'tiny' .* batch_size=512\. Use a smaller batch_size, or .* fewer encoders"
    ):
        warmup(enc, 512, torch.device("cpu"), Plan(F32, None))


def test_cpu_d2h_is_identity():
    x = torch.ones(3)
    assert AsyncD2H(torch.device("cpu")).copy(x)() is x


@pytest.mark.gpu
def test_gpu_d2h_matches_cpu_with_buffer_reuse():
    d2h, pending, bufs = AsyncD2H(torch.device("cuda"), depth=2), [], set()
    a = torch.randn(1024, 1024, device="cuda")
    for i in range(101):
        if i < 100:
            x = (a @ a)[:64] * i
            pending.append((d2h.copy(x), x))
        if len(pending) == 2 or i == 100:
            get, x = pending.pop(0)
            out = get()
            assert out.is_pinned() and not out.is_cuda
            bufs.add(out.data_ptr())
            torch.testing.assert_close(out, x.cpu(), rtol=0, atol=0)
    assert len(bufs) == 2
