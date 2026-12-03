"""Fake slide embeddings for io tests."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from wsi_embed import SlideEmbedding
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM

SPEC = replace(VIT_TINY_RANDOM, nested_dims=(96, 48))


def emb(wsi_id: str = "a", n: int = 5, seed: int = 0, columns: dict | None = None) -> SlideEmbedding:
    g = torch.Generator().manual_seed(seed)
    meta = {"spec": SPEC.to_dict(), "patching": [{"stage": "WSIGrid"}], "versions": {"torch": torch.__version__}}
    return SlideEmbedding(
        wsi_id,
        SPEC.name,
        torch.randn(n, SPEC.embed_dim, generator=g),
        np.arange(2 * n, dtype=np.int64).reshape(n, 2) * 64,
        64,
        meta | ({"columns": columns} if columns else {}),
    )


@pytest.fixture
def make_emb():
    return emb
