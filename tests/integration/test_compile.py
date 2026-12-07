"""`compile` and `cuda_graphs` match eager features, and nothing recompiles after warmup."""

import pytest
import torch
from torch._dynamo.utils import counters

from wsi_embed import Embedder

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


def features(cohort, **kw):
    emb = Embedder("vit-tiny-random", device="cuda", batch_size=32, progress=False, **kw)
    return emb, {(x.wsi_id, x.encoder): x.features for x in emb.embed(cohort)}


@pytest.mark.parametrize("kw", [{"compile": True}, {"cuda_graphs": True}], ids=["compile", "cuda-graphs"])
def test_compiled_matches_eager_without_recompiles(cohort, kw):
    torch._dynamo.reset()
    counters.clear()
    _, eager = features(cohort)
    emb, _ = features(cohort[:1], **kw)
    assert counters["stats"]["unique_graphs"] == 1 and not counters["graph_break"]
    got = {(x.wsi_id, x.encoder): x.features for x in emb.embed(cohort)}
    assert counters["stats"]["unique_graphs"] == 1
    assert got.keys() == eager.keys() and len(got) == 5
    for k, f in got.items():
        assert len(f) and torch.nn.functional.cosine_similarity(f, eager[k]).min() >= 0.999, k
