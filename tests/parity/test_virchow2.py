"""`virchow2` and `virchow2-cls` parity with the model card, and the CLS half of `virchow2` equals `virchow2-cls`."""

import pytest
import timm
import torch
from harness import card_reference, check_parity, hub, real_tiles
from timm.data import create_transform, resolve_data_config
from timm.layers import SwiGLUPacked

from wsi_embed import load_encoder
from wsi_embed.encoders.preprocess import as_nchw
from wsi_embed.encoders.presets.virchow import VIRCHOW2, VIRCHOW2_CLS
from wsi_embed.engine.runtime import forward, precision_plan, prepare

HEADS = {"virchow2": lambda t: torch.cat([t[:, 0], t[:, 5:].mean(1)], dim=-1), "virchow2-cls": lambda t: t[:, 0]}


@pytest.mark.gated
@pytest.mark.gpu
@pytest.mark.parametrize("spec", [VIRCHOW2, VIRCHOW2_CLS], ids=lambda s: s.name)
def test_virchow2_parity(spec, real_slide):
    model = timm.create_model(hub(spec), pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    tf = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    check_parity(spec.name, card_reference(model, tf, torch.float16, HEADS[spec.name]), real_slide)


@pytest.mark.gated
@pytest.mark.gpu
def test_cls_variant_is_first_half(real_slide):
    dev, plan = torch.device("cuda"), precision_plan(VIRCHOW2)
    x = as_nchw(real_tiles(real_slide, VIRCHOW2, 16)).to(dev)
    full, cls = (forward(prepare(load_encoder(s.name), dev, plan), x, plan) for s in (VIRCHOW2, VIRCHOW2_CLS))
    assert torch.equal(full[:, :1280], cls)
