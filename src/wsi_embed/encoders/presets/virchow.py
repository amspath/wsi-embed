"""`virchow2` and `virchow2-cls`: Paige's Virchow2 ViT-H/14. CLS plus mean of patch tokens, or CLS alone."""

from dataclasses import replace

import torch
from timm.layers import SwiGLUPacked
from torch import Tensor, nn

from wsi_embed.encoders.registry import register_encoder, timm_hub
from wsi_embed.encoders.spec import IMAGENET, EncoderSpec, WrappedEncoder, wrap

VIRCHOW2 = EncoderSpec(
    name="virchow2",
    embed_dim=2560,
    mpp=0.5,
    tile_size=224,
    input_size=224,
    interpolation="bicubic",
    center_crop=False,
    mean=IMAGENET[0],
    std=IMAGENET[1],
    autocast_dtype=torch.float16,
    hub_repo="paige-ai/Virchow2",
    hub_revision="3158645804b69e3f3bc4439d4116edddf0840a72",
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
    },
)
VIRCHOW2_CLS = replace(VIRCHOW2, name="virchow2-cls", embed_dim=1280)
HUB_FILES = ["config.json", "model.safetensors"]


class ClsMean(nn.Module):
    """Token output -> CLS concat the mean of patch tokens, registers excluded. Or CLS alone."""

    def __init__(self, model: nn.Module, cls_only: bool) -> None:
        super().__init__()
        self.model, self.cls_only = model, cls_only

    def forward(self, x: Tensor) -> Tensor:
        t = self.model(x)
        if self.cls_only:
            return t[:, 0]
        return torch.cat([t[:, 0], t[:, self.model.num_prefix_tokens :].mean(1)], dim=-1)


def virchow2_model(spec: EncoderSpec, cls_only: bool) -> WrappedEncoder:
    return wrap(ClsMean(timm_hub(spec, mlp_layer=SwiGLUPacked, act_layer=nn.SiLU), cls_only), spec)


@register_encoder("virchow2", spec=VIRCHOW2, hub_files=HUB_FILES)
def virchow2() -> WrappedEncoder:
    return virchow2_model(VIRCHOW2, cls_only=False)


@register_encoder("virchow2-cls", spec=VIRCHOW2_CLS, hub_files=HUB_FILES)
def virchow2_cls() -> WrappedEncoder:
    return virchow2_model(VIRCHOW2_CLS, cls_only=True)
