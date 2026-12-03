"""`pathryoshka-b`: TUM's Pathryoshka-B ViT-B/14, CLS token with nested 384/192/96/48 prefixes."""

import torch

from wsi_embed.encoders.registry import register_encoder, timm_hub
from wsi_embed.encoders.spec import IMAGENET, EncoderSpec, WrappedEncoder, wrap

PATHRYOSHKA_B = EncoderSpec(
    name="pathryoshka-b",
    embed_dim=768,
    mpp=0.5,
    tile_size=224,
    input_size=224,
    interpolation="bicubic",
    center_crop=False,
    mean=IMAGENET[0],
    std=IMAGENET[1],
    autocast_dtype=torch.float16,
    nested_dims=(384, 192, 96, 48),
    hub_repo="SchuefflerLab/Pathryoshka-B",
    hub_revision="418ea620879f7fddca7875fc38a196405d8ea5b4",
    license="CC-BY-NC-ND-4.0",
    gated=True,
    sources={
        "embed_dim": "card",
        "mpp": "wsi-embed",
        "tile_size": "card",
        "input_size": "card",
        "interpolation": "card",
        "center_crop": "card",
        "mean": "card",
        "std": "card",
        "autocast_dtype": "card",
        "nested_dims": "card",
    },
)


@register_encoder("pathryoshka-b", spec=PATHRYOSHKA_B, hub_files=["config.json", "model.safetensors"])
def pathryoshka_b() -> WrappedEncoder:
    return wrap(timm_hub(PATHRYOSHKA_B), PATHRYOSHKA_B)
