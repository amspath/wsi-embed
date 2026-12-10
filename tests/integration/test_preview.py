"""`preview` writes a PNG per slide and group, leaves features and the config hash alone, and needs `{group}`."""

from dataclasses import replace

import pytest
import torch
import yaml
from PIL import Image

from wsi_embed import Embedder, load_encoder, wrap
from wsi_embed.cli import main
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM


def embedder(**kw) -> Embedder:
    return Embedder("vit-tiny-random", device="cpu", batch_size=13, progress=False, **kw)


def test_preview_writes_png_and_keeps_features(tissue_slide, tmp_path):
    se = embedder(preview=str(tmp_path / "{group}" / "{slide_id}.png")).embed_slide(tissue_slide)
    assert Image.open(tmp_path / "vit-tiny-random" / "tissue.png").size[0] > 0
    assert torch.equal(se.features, embedder().embed_slide(tissue_slide).features)


def test_preview_keeps_config_hash(tissue_slide, tmp_path):
    plain, shown = tmp_path / "plain", tmp_path / "shown"
    embedder().to_disk([tissue_slide], plain)
    embedder(preview=str(shown / "{slide_id}.png")).to_disk([tissue_slide], shown)
    read = lambda d: yaml.safe_load((d / "vit-tiny-random" / "config.yaml").read_text())["config_hash"]
    assert read(plain) == read(shown) and (shown / "tissue.png").exists()


def test_preview_needs_group_with_several_groups():
    enc = load_encoder("vit-tiny-random")
    other = wrap(getattr(enc, "module"), replace(VIT_TINY_RANDOM, name="b", mpp=1.0))
    with pytest.raises(ValueError, match=r"\{group\}"):
        Embedder([enc, other], device="cpu", preview="p/{slide_id}.png")


def test_cli_preview_flag(tissue_slide, tmp_path):
    main(["run", "--slides", tissue_slide, "--encoders", "vit-tiny-random", "--out", str(tmp_path), "--preview"])
    assert (tmp_path / "previews" / "vit-tiny-random" / "tissue.png").exists()
