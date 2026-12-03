"""`uni2-h` parity with the model card: timm with the card kwargs, `create_transform` from its pretrained config."""

import pytest
import timm
from harness import card_reference, check_parity, hub
from timm.data import create_transform, resolve_data_config

from wsi_embed.encoders.presets.uni import CARD_KWARGS
from wsi_embed.encoders.presets.uni import UNI2_H as SPEC


@pytest.mark.gated
@pytest.mark.gpu
def test_uni2_h_parity(real_slide):
    model = timm.create_model(hub(SPEC), pretrained=True, **CARD_KWARGS)
    tf = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    check_parity(SPEC.name, card_reference(model, tf), real_slide)
