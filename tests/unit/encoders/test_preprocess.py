"""DLPack handoff and model input on CPU and GPU, against torchvision on CPU."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import v2

from wsi_embed import wrap
from wsi_embed.encoders.preprocess import as_nchw, model_input, pil_resize
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM as BASE

SPEC = replace(BASE, name="tiny", embed_dim=8, tile_size=48, input_size=32, interpolation="bilinear")
CASES = [("bilinear", False, 48), ("bicubic", False, 20), ("nearest", False, 48), ("bilinear", True, 48)]
CASES += [("none", False, 32), ("none", True, 40)]


def reference(x: torch.Tensor, spec) -> torch.Tensor:
    steps: list = []
    if spec.interpolation != "none":
        steps.append(
            v2.Resize(spec.input_size, interpolation=getattr(v2.InterpolationMode, spec.interpolation.upper()))
        )
    if spec.center_crop:
        steps.append(v2.CenterCrop(spec.input_size))
    return v2.Compose([*steps, v2.ToDtype(torch.float32, scale=True), v2.Normalize(list(spec.mean), list(spec.std))])(x)


def assert_matches(out: torch.Tensor, a: np.ndarray, spec, atol: float) -> None:
    """Within `atol`, except one uint8 level on under 1% of values: torchvision rounds with fixed-point weights."""
    diff = (out.float().cpu() - reference(torch.from_numpy(a).permute(0, 3, 1, 2), spec)).abs()
    assert diff.max() <= max(atol, 1.001 / 255 / min(spec.std))
    assert (diff > atol).float().mean() < 0.01


def tiles(tile: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (4, tile, tile, 3), dtype=np.uint8)


def test_numpy_view_shares_memory():
    a = tiles(8)
    x = as_nchw(a)
    assert x.shape == (4, 3, 8, 8) and x.data_ptr() == a.ctypes.data
    assert torch.equal(x, torch.from_numpy(a).permute(0, 3, 1, 2))


@pytest.mark.parametrize("interpolation,center_crop,tile", CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_matches_torchvision(interpolation, center_crop, tile, dtype):
    spec = replace(SPEC, interpolation=interpolation, center_crop=center_crop, tile_size=tile)
    a = tiles(tile)
    out = model_input(wrap(nn.Identity(), spec), as_nchw(a), dtype)
    assert out.dtype == dtype and out.shape == (4, 3, 32, 32)
    assert out.is_contiguous(memory_format=torch.channels_last)
    assert_matches(out, a, spec, atol=1e-5 if dtype == torch.float32 else 3e-2)


def test_preprocess_override_is_honored():
    enc = wrap(nn.Identity(), SPEC)
    enc.preprocess = lambda x: torch.zeros(len(x), 3, 5, 5)
    assert model_input(enc, as_nchw(tiles(48))).shape == (4, 3, 5, 5)


@pytest.mark.gpu
def test_cupy_view_shares_memory():
    cp = pytest.importorskip("cupy")

    a = cp.asarray(tiles(8))
    x = as_nchw(a)
    assert x.is_cuda and x.data_ptr() == a.data.ptr
    assert torch.equal(x.cpu(), torch.from_numpy(cp.asnumpy(a)).permute(0, 3, 1, 2))


@pytest.mark.gpu
@pytest.mark.parametrize("interpolation,center_crop,tile", CASES)
def test_gpu_matches_torchvision_cpu(interpolation, center_crop, tile):
    cp = pytest.importorskip("cupy")

    spec = replace(SPEC, interpolation=interpolation, center_crop=center_crop, tile_size=tile)
    a = tiles(tile)
    out = model_input(wrap(nn.Identity(), spec), as_nchw(cp.asarray(a)))
    assert out.is_cuda and out.is_contiguous(memory_format=torch.channels_last)
    assert_matches(out, a, spec, atol=1e-3)


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("size,out", [(256, 224), (512, 448), (20, 32), (300, 224)])
def test_resize_equals_pil(mode, size, out):
    a = np.random.default_rng(size).integers(0, 256, (2, size, size, 3), dtype=np.uint8)
    ref = np.stack([np.asarray(Image.fromarray(t).resize((out, out), getattr(Image, mode.upper()))) for t in a])
    np.testing.assert_array_equal(pil_resize(as_nchw(a), out, mode).permute(0, 2, 3, 1).numpy(), ref)
