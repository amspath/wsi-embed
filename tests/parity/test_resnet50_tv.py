"""`resnet50-tv` parity with TRIDENT's setup: timm `features_only` layer3, average pool, torchvision transform."""

import pytest
import timm
import torch
from harness import check_parity
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision import transforms

from wsi_embed.encoders.presets.resnet import RESNET50_TV as SPEC


@pytest.mark.gpu
def test_resnet50_tv_parity(real_slide):
    hub = f"hf-hub:{SPEC.hub_repo}@{SPEC.hub_revision}"
    model = timm.create_model(hub, pretrained=True, features_only=True, out_indices=[3]).cuda().eval()
    tf = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ]
    )

    def reference(imgs):
        return model(torch.stack([tf(i) for i in imgs]).cuda())[0].mean((2, 3))

    check_parity(SPEC.name, reference, real_slide)
