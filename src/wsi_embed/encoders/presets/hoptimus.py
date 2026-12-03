"""`h-optimus-1`: Bioptimus' H-optimus-1 ViT-g/14, CLS token, through timm without the Bioptimus SDK."""

import torch

from wsi_embed.encoders.registry import register_encoder, timm_hub
from wsi_embed.encoders.spec import EncoderSpec, WrappedEncoder, wrap

H_OPTIMUS_1 = EncoderSpec(
    name="h-optimus-1",
    embed_dim=1536,
    mpp=0.5,
    tile_size=224,
    input_size=224,
    interpolation="none",
    center_crop=False,
    mean=(0.707223, 0.578729, 0.703617),
    std=(0.211883, 0.230117, 0.177517),
    autocast_dtype=torch.float16,
    hub_repo="bioptimus/H-optimus-1",
    hub_revision="73eae5560d9850d978f7289a1585a91a90dd7cf1",
    license="CC-BY-NC-ND-4.0",
    gated=True,
    sources={
        "embed_dim": "card",
        "mpp": "card",
        "tile_size": "card",
        "input_size": "card",
        "interpolation": "card",
        "center_crop": "card",
        "mean": "card",
        "std": "card",
        "autocast_dtype": "card",
    },
)


@register_encoder("h-optimus-1", spec=H_OPTIMUS_1, hub_files=["config.json", "model.safetensors"])
def h_optimus_1() -> WrappedEncoder:
    return wrap(timm_hub(H_OPTIMUS_1, init_values=1e-5, dynamic_img_size=False), H_OPTIMUS_1)
