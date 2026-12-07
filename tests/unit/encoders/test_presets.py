"""Every built-in preset is pinned to a hub commit and names a source for each feature-affecting field."""

import pytest
import torch

from wsi_embed import list_encoders
from wsi_embed.encoders.registry import encoder_spec

FEATURE_FIELDS = {
    "embed_dim",
    "mpp",
    "tile_size",
    "input_size",
    "interpolation",
    "center_crop",
    "mean",
    "std",
    "autocast_dtype",
}
PRESETS = [name for name, test_only in list_encoders() if not test_only]


def test_plan_presets_are_registered():
    plan = {"uni2-h", "virchow2", "virchow2-cls", "h-optimus-1", "conch-v1.5", "pathryoshka-b", "resnet50-tv"}
    assert plan <= set(PRESETS)


@pytest.mark.parametrize("name", PRESETS)
def test_preset_is_pinned_with_full_sources(name):
    spec = encoder_spec(name)
    assert spec is not None and spec.name == name
    assert spec.hub_repo and spec.hub_revision
    assert FEATURE_FIELDS <= set(spec.sources), f"no source for {sorted(FEATURE_FIELDS - set(spec.sources))}"


IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HOPTIMUS = ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))
F16 = torch.float16
PLAN_TABLE = {
    "uni2-h": (256, 224, "bilinear", IMAGENET, 1536, None, ()),
    "virchow2": (224, 224, "bicubic", IMAGENET, 2560, F16, ()),
    "virchow2-cls": (224, 224, "bicubic", IMAGENET, 1280, F16, ()),
    "h-optimus-1": (224, 224, "none", HOPTIMUS, 1536, F16, ()),
    "conch-v1.5": (512, 448, "bilinear", IMAGENET, 768, F16, ()),
    "pathryoshka-b": (224, 224, "bicubic", IMAGENET, 768, F16, (384, 192, 96, 48)),
    "resnet50-tv": (256, 224, "bilinear", IMAGENET, 1024, None, ()),
}


@pytest.mark.parametrize("name", PLAN_TABLE)
def test_preset_matches_plan_table(name):
    spec = encoder_spec(name)
    assert spec is not None
    got = (spec.tile_size, spec.input_size, spec.interpolation, (spec.mean, spec.std), spec.embed_dim)
    assert got + (spec.autocast_dtype, spec.nested_dims) == PLAN_TABLE[name]
    assert spec.mpp == 0.5 and not spec.center_crop
    assert (spec.license, spec.gated) == (
        ("BSD-3-Clause", False) if name == "resnet50-tv" else ("CC-BY-NC-ND-4.0", True)
    )
