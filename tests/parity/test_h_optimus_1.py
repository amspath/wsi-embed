"""`h-optimus-1` parity with the model card's timm path: `ToTensor`, `Normalize`, fp16 autocast."""

import pytest
import timm
import torch
from harness import card_reference, check_parity, hub
from torchvision import transforms

from wsi_embed.encoders.presets.hoptimus import H_OPTIMUS_1 as SPEC


@pytest.mark.gated
@pytest.mark.gpu
def test_h_optimus_1_parity(real_slide):
    model = timm.create_model(hub(SPEC), pretrained=True, init_values=1e-5, dynamic_img_size=False)
    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.707223, 0.578729, 0.703617), std=(0.211883, 0.230117, 0.177517)),
        ]
    )
    check_parity(SPEC.name, card_reference(model, tf, torch.float16), real_slide)
