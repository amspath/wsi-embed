"""Every built-in preset is pinned to a hub commit and names a source for each feature-affecting field."""

import pytest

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


def test_resnet50_tv_is_a_preset():
    assert "resnet50-tv" in PRESETS


@pytest.mark.parametrize("name", PRESETS)
def test_preset_is_pinned_with_full_sources(name):
    spec = encoder_spec(name)
    assert spec is not None and spec.name == name
    assert spec.hub_repo and spec.hub_revision
    assert FEATURE_FIELDS <= set(spec.sources), f"no source for {sorted(FEATURE_FIELDS - set(spec.sources))}"
