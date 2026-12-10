"""`uni2-h`: MahmoodLab's UNI2-h ViT-H/14, CLS token, loaded with the model card's timm kwargs."""

from typing import Any

import timm
import torch

from wsi_embed.encoders.registry import register_encoder, timm_hub
from wsi_embed.encoders.spec import IMAGENET, EncoderSpec, WrappedEncoder, wrap

UNI2_H = EncoderSpec(
    name="uni2-h",
    embed_dim=1536,
    mpp=0.5,
    tile_size=256,
    input_size=224,
    interpolation="bilinear",
    center_crop=False,
    mean=IMAGENET[0],
    std=IMAGENET[1],
    autocast_dtype=torch.float16,
    hub_repo="MahmoodLab/UNI2-h",
    hub_revision="d517a8dd47902dd7c308b3c36f63bce47e7b9a43",
    preset_version=2,
    license="CC-BY-NC-ND-4.0",
    gated=True,
    sources={
        "embed_dim": "card",
        "mpp": "wsi-embed",
        "tile_size": "wsi-embed",
        "input_size": "card",
        "interpolation": "card",
        "center_crop": "card",
        "mean": "card",
        "std": "card",
        "autocast_dtype": "wsi-embed",
    },
)
CARD_KWARGS: dict[str, Any] = dict(
    img_size=224,
    patch_size=14,
    depth=24,
    num_heads=24,
    init_values=1e-5,
    embed_dim=1536,
    mlp_ratio=2.66667 * 2,
    num_classes=0,
    no_embed_class=True,
    mlp_layer=timm.layers.SwiGLUPacked,
    act_layer=torch.nn.SiLU,
    reg_tokens=8,
    dynamic_img_size=True,
)


@register_encoder("uni2-h", spec=UNI2_H, hub_files=["config.json", "pytorch_model.bin"])
def uni2_h() -> WrappedEncoder:
    return wrap(timm_hub(UNI2_H, **CARD_KWARGS), UNI2_H)
