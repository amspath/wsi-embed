"""`conch-v1.5`: CONCH v1.5 ViT-L/16 from the TITAN repo, with its attentional pooler and LayerNorm.

The checkpoint's positional embedding is a 14x14 grid. TITAN's `return_conch()` resamples it to 28x28 on every
forward. This loader does the same resample once at load time, with the same bicubic call, so the weights match.
"""

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from timm.models.vision_transformer import VisionTransformer
from torch import Tensor, nn

from wsi_embed.encoders.registry import register_encoder
from wsi_embed.encoders.spec import IMAGENET, EncoderSpec, WrappedEncoder, wrap

REPO, WEIGHTS = "MahmoodLab/TITAN", "conch_v1_5_pytorch_model.bin"
CONCH_V15 = EncoderSpec(
    name="conch-v1.5",
    embed_dim=768,
    mpp=0.5,
    tile_size=512,
    input_size=448,
    interpolation="bilinear",
    center_crop=False,
    mean=IMAGENET[0],
    std=IMAGENET[1],
    autocast_dtype=torch.float16,
    hub_repo=REPO,
    hub_revision="dac6773d9961cfc75503440676ff157a2c6e8d2e",
    license="CC-BY-NC-ND-4.0",
    gated=True,
    sources={
        "embed_dim": "official-code",
        "mpp": "card",
        "tile_size": "card",
        "input_size": "official-code",
        "interpolation": "official-code",
        "center_crop": "official-code",
        "mean": "official-code",
        "std": "official-code",
        "autocast_dtype": "trident",
    },
)
PATCH, WIDTH, DIM, HEADS = 16, 1024, 768, 8


class AttentionalPooler(nn.Module):
    """One learned query attends over all trunk tokens. Parameter names match the checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, DIM))
        self.ln_k, self.ln_q = nn.LayerNorm(WIDTH), nn.LayerNorm(DIM)
        self.to_q = nn.Linear(DIM, DIM, bias=False)
        self.to_kv = nn.Linear(WIDTH, 2 * DIM, bias=False)
        self.to_out = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        heads = lambda t: t.unflatten(-1, (HEADS, -1)).transpose(1, 2)
        q = self.to_q(self.ln_q(self.query)).expand(len(x), -1, -1)
        k, v = self.to_kv(self.ln_k(x)).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
        return self.to_out(out.transpose(1, 2).flatten(2))[:, 0]


class Conch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = VisionTransformer(
            img_size=CONCH_V15.input_size,
            patch_size=PATCH,
            embed_dim=WIDTH,
            depth=24,
            num_heads=16,
            init_values=1e-6,
            num_classes=0,
            global_pool="",
        )
        self.attn_pool_contrast = AttentionalPooler()
        self.ln_contrast = nn.LayerNorm(DIM)

    def forward(self, x: Tensor) -> Tensor:
        return self.ln_contrast(self.attn_pool_contrast(self.trunk(x)))


def resample_pos_embed(pos: Tensor, size: int) -> Tensor:
    """(1, 1 + n*n, C) -> (1, 1 + size*size, C), as TITAN's `interpolate_pos_encoding` does it."""
    n, c = int((pos.shape[1] - 1) ** 0.5), pos.shape[-1]
    grid = pos[:, 1:].reshape(1, n, n, c).permute(0, 3, 1, 2)
    scale = (size + 0.1) / n
    grid = F.interpolate(grid, scale_factor=(scale, scale), mode="bicubic")
    return torch.cat([pos[:, :1], grid.permute(0, 2, 3, 1).reshape(1, -1, c)], dim=1)


@register_encoder("conch-v1.5", spec=CONCH_V15, hub_files=[WEIGHTS])
def conch_v15() -> WrappedEncoder:
    path = hf_hub_download(REPO, WEIGHTS, revision=CONCH_V15.hub_revision)
    sd = torch.load(path, map_location="cpu")
    sd["trunk.pos_embed"] = resample_pos_embed(sd["trunk.pos_embed"], CONCH_V15.input_size // PATCH)
    model = Conch()
    model.load_state_dict(sd)
    return wrap(model, CONCH_V15)
