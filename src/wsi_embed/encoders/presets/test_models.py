"""Tiny random-weight encoders for tests. They need no download."""

import timm
import torch

from wsi_embed.encoders.registry import register_encoder
from wsi_embed.encoders.spec import EncoderSpec, WrappedEncoder, wrap

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
VIT_TINY_RANDOM = EncoderSpec(
    name="vit-tiny-random",
    embed_dim=192,
    mpp=0.5,
    tile_size=64,
    input_size=64,
    interpolation="none",
    center_crop=False,
    mean=IMAGENET[0],
    std=IMAGENET[1],
    autocast_dtype=None,
    license="Apache-2.0",
    sources={f: "wsi-embed" for f in ("mpp", "tile_size", "input_size", "interpolation", "mean", "std")},
)


@register_encoder("vit-tiny-random", test_only=True, spec=VIT_TINY_RANDOM)
def vit_tiny_random() -> WrappedEncoder:
    """Random-init timm ViT-tiny, seed 0, no download. For tests only."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = timm.create_model("vit_tiny_patch16_224", pretrained=False, img_size=64, num_classes=0)
    return wrap(model, VIT_TINY_RANDOM)
