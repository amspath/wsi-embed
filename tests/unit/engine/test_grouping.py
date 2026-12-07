"""Encoders group by default patching: mpp, tile size and pipeline."""

from dataclasses import replace

from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM
from wsi_embed.encoders.registry import encoder_spec
from wsi_embed.engine.embedder import group_by_patching


def test_presets_group_as_the_plan_says():
    names = ["uni2-h", "virchow2", "conch-v1.5", "resnet50-tv", "h-optimus-1", "pathryoshka-b"]
    specs = [s for n in names if (s := encoder_spec(n))]
    assert len(specs) == len(names)
    assert group_by_patching(specs) == [
        ["uni2-h", "resnet50-tv"],
        ["virchow2", "h-optimus-1", "pathryoshka-b"],
        ["conch-v1.5"],
    ]


def test_mpp_and_tile_size_split_groups():
    a, b = VIT_TINY_RANDOM, replace(VIT_TINY_RANDOM, name="b", embed_dim=8, input_size=32, interpolation="bilinear")
    c, d = replace(a, name="c", tile_size=128, center_crop=True), replace(a, name="d", mpp=1.0)
    assert group_by_patching([a, b, c, d]) == [[a.name, "b"], ["c"], ["d"]]
