"""`resnet50-tv`: torchvision's ImageNet ResNet50, cut after layer3 and average pooled, as in TRIDENT."""

import torch
from torch import nn

from wsi_embed.encoders.registry import register_encoder, timm_hub
from wsi_embed.encoders.spec import IMAGENET, EncoderSpec, WrappedEncoder, wrap

RESNET50_TV = EncoderSpec(
    name="resnet50-tv",
    embed_dim=1024,
    mpp=0.5,
    tile_size=256,
    input_size=224,
    interpolation="bilinear",
    center_crop=False,
    mean=IMAGENET[0],
    std=IMAGENET[1],
    autocast_dtype=torch.float16,
    hub_repo="timm/resnet50.tv_in1k",
    hub_revision="78f3ecfdb38e06d9b8397f662e7ab8fee96026fa",
    preset_version=2,
    license="BSD-3-Clause",
    sources={
        "embed_dim": "trident",
        "mpp": "wsi-embed",
        "tile_size": "wsi-embed",
        "input_size": "card",
        "interpolation": "card",
        "center_crop": "wsi-embed",
        "mean": "card",
        "std": "card",
        "autocast_dtype": "wsi-embed",
    },
)


@register_encoder("resnet50-tv", spec=RESNET50_TV)
def resnet50_tv() -> WrappedEncoder:
    model = timm_hub(RESNET50_TV, num_classes=0)
    model.layer4 = nn.Identity()
    return wrap(model, RESNET50_TV)
