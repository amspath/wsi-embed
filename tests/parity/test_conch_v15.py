"""`conch-v1.5` parity with TITAN's `return_conch()`: TITAN's own model code, weights and eval transform."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness import card_reference, check_parity
from huggingface_hub import snapshot_download

from wsi_embed.encoders.presets.conch import CONCH_V15 as SPEC
from wsi_embed.encoders.presets.conch import REPO

CONCH_CONFIG = SimpleNamespace(
    patch_size=16,
    context_dim=1024,
    embed_dim=768,
    depth=24,
    num_heads=16,
    mlp_ratio=4.0,
    qkv_bias=True,
    init_values=1e-6,
    pooler_n_queries_contrast=1,
)


def titan_module(name: str):
    path = Path(snapshot_download(REPO, revision=SPEC.hub_revision, allow_patterns=["*.py"])) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"titan_{name}", path)
    assert spec and spec.loader
    sys.modules[spec.name] = mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.gated
@pytest.mark.gpu
def test_conch_v15_parity(real_slide):
    model, tf = titan_module("conch_v1_5").build_conch(CONCH_CONFIG)
    check_parity(SPEC.name, card_reference(model, tf), real_slide)
