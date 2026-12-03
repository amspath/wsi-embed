"""`wrap()`, `check_encoder()` and preprocessing against torchvision."""

from dataclasses import replace

import pytest
import torch
from torch import nn
from torchvision.transforms import v2

from wsi_embed import Encoder, check_encoder, wrap
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM as BASE

SPEC = replace(BASE, name="tiny", embed_dim=8, tile_size=48, input_size=32, interpolation="bilinear")


def tiny(dim: int) -> nn.Module:
    return nn.Sequential(nn.Conv2d(3, dim, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())


def test_wrap_gives_b_d():
    enc = wrap(tiny(8), SPEC)
    assert isinstance(enc, Encoder)
    x = torch.randint(0, 256, (5, 3, 48, 48), dtype=torch.uint8)
    assert enc(enc.preprocess(x)).shape == (5, 8)
    check_encoder(enc)


def test_wrap_sets_eval_mode():
    assert not wrap(nn.Dropout(), SPEC).module.training


def test_check_encoder_fires_forward_hooks():
    enc, seen = wrap(tiny(8), SPEC), []
    enc.register_forward_hook(lambda m, i, o: seen.append(o.shape))
    check_encoder(enc)
    assert seen == [(2, 8)]


def test_check_encoder_wrong_dim():
    with pytest.raises(ValueError, match=r"expected output shape \(2, 8\), got \(2, 7\)"):
        check_encoder(wrap(tiny(7), SPEC))


@pytest.mark.parametrize(
    "interpolation,center_crop,tile",
    [
        ("bilinear", False, 48),
        ("bicubic", False, 48),
        ("nearest", False, 48),
        ("bilinear", True, 48),
        ("bicubic", False, 20),
        ("none", False, 32),
        ("none", True, 40),
    ],
)
def test_preprocess_matches_torchvision(interpolation, center_crop, tile):
    spec = replace(SPEC, interpolation=interpolation, center_crop=center_crop, tile_size=tile)
    x = torch.randint(0, 256, (4, 3, tile, tile), dtype=torch.uint8)
    steps: list = []
    if interpolation != "none":
        steps.append(v2.Resize(spec.input_size, interpolation=getattr(v2.InterpolationMode, interpolation.upper())))
    if center_crop:
        steps.append(v2.CenterCrop(spec.input_size))
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(list(spec.mean), list(spec.std))]
    ref = v2.Compose(steps)(x)
    out = wrap(tiny(8), spec).preprocess(x)
    assert out.shape == (4, 3, 32, 32)
    diff = (out - ref).abs()
    assert diff.max() <= 1.001 / 255 / min(spec.std) and (diff > 1e-5).float().mean() < 0.01
