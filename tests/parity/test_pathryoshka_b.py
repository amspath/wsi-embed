"""`pathryoshka-b` parity with the model card, and `FeatureDataset(dim=48)` reads the first 48 stored columns."""

import pytest
import timm
import torch
from harness import card_reference, check_parity, hub
from timm.data import create_transform, resolve_data_config

from wsi_embed import Embedder, FeatureDataset
from wsi_embed.encoders.presets.pathryoshka import PATHRYOSHKA_B as SPEC


@pytest.mark.gated
@pytest.mark.gpu
def test_pathryoshka_b_parity(real_slide):
    model = timm.create_model(hub(SPEC), pretrained=True)
    tf = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    check_parity(SPEC.name, card_reference(model, tf), real_slide)


@pytest.mark.gated
@pytest.mark.gpu
def test_nested_dim_is_feature_prefix(real_slide, tmp_path):
    Embedder(SPEC.name, batch_size=64, progress=False).to_disk([real_slide], tmp_path, num_workers=1)
    full, nested = (FeatureDataset(tmp_path / SPEC.name, dim=d)[0][0] for d in (None, 48))
    assert nested.shape == (len(full), 48) and len(full) > 1
    assert torch.equal(nested, full[:, :48])
