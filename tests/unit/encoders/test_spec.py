from dataclasses import replace

import pytest
import torch
import yaml

from wsi_embed import EncoderSpec
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM as BASE

FULL = replace(
    BASE,
    name="full",
    tile_size=256,
    input_size=224,
    interpolation="bicubic",
    center_crop=True,
    autocast_dtype=torch.bfloat16,
    nested_dims=(96, 48),
    hub_repo="org/model",
    hub_revision="0123456789abcdef0123456789abcdef01234567",
    preset_version=3,
    license="CC-BY-NC-ND-4.0",
    gated=True,
    sources={"mpp": "wsi-embed", "mean": "card", "interpolation": "official-code", "std": "trident"},
)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"embed_dim": 0}, "embed_dim"),
        ({"tile_size": -1}, "tile_size"),
        ({"input_size": 0}, "input_size"),
        ({"mpp": 0.0}, "mpp"),
        ({"interpolation": "lanczos"}, "interpolation must be one of"),
        ({"interpolation": "none", "input_size": 32}, "interpolation 'none'"),
        ({"interpolation": "none", "input_size": 128, "center_crop": True}, "interpolation 'none'"),
        ({"mean": (0.5, 0.5)}, "3 values"),
        ({"std": (0.2, 0.2, 0.2, 0.2)}, "3 values"),
        ({"std": (0.2, 0.0, 0.2)}, "std must be > 0"),
        ({"nested_dims": (48, 96)}, "nested_dims"),
        ({"nested_dims": (96, 96)}, "nested_dims"),
        ({"nested_dims": (192,)}, "nested_dims"),
        ({"nested_dims": (96, 0)}, "nested_dims"),
        ({"autocast_dtype": "float16"}, "autocast_dtype"),
        ({"sources": {"colour": "card"}}, "unknown sources keys"),
        ({"sources": {"mpp": "blog"}}, "sources values"),
        ({"hub_revision": "main"}, "hub_revision"),
        ({"hub_revision": "0123456789ABCDEF0123456789ABCDEF01234567"}, "hub_revision"),
    ],
)
def test_rule(change, match):
    with pytest.raises(ValueError, match=match):
        replace(BASE, **change)


def test_valid_edge_cases():
    replace(BASE, interpolation="none", tile_size=72, input_size=64, center_crop=True)
    replace(BASE, nested_dims=(191, 1))


def test_round_trip_full():
    d = FULL.to_dict()
    assert d["autocast_dtype"] == "bfloat16"
    assert yaml.safe_load(yaml.safe_dump(d)) == d
    assert EncoderSpec.from_dict(d) == FULL
    assert EncoderSpec.from_dict(BASE.to_dict()) == BASE


def test_frozen():
    with pytest.raises(AttributeError):
        BASE.embed_dim = 1  # ty: ignore[invalid-assignment]
