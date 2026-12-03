"""The sink yields raw batches, then one end or failure event per slide."""

from collections import Counter
from pathlib import Path

import pytest
import torch
from oracle import oracle
from wsi_patching.core.types.types import CollatedPatchBatch

from wsi_embed import load_encoder
from wsi_embed.engine.embedder import default_pipeline
from wsi_embed.engine.sink import Sink, SlideEnd, SlideFailed


def run(slides, use_gpu, stream=None) -> list:
    spec = load_encoder("vit-tiny-random").spec
    pipe = default_pipeline(slides, spec, use_gpu=use_gpu).to(Sink(stream))
    return list(pipe.stream(num_workers=3, gracefully_handle_producer_errors=True))


def check_events(items, cohort, corrupt_slide) -> None:
    counts, ended = Counter(), set()
    for it in items:
        if isinstance(it, CollatedPatchBatch):
            assert it.wsi_id not in ended
            counts[it.wsi_id] += len(it)
        else:
            assert it.wsi_id not in ended
            ended.add(it.wsi_id)
    ids = {Path(s).stem for s in cohort}
    bad = Path(corrupt_slide).stem
    assert {i.wsi_id for i in items if isinstance(i, SlideEnd)} == ids
    assert [i.wsi_id for i in items if isinstance(i, SlideFailed)] == [bad]
    assert counts[bad] == 0
    enc = load_encoder("vit-tiny-random")
    assert counts == Counter({Path(s).stem: len(oracle(s, enc).coords) for s in cohort})


def test_cpu_events_and_totals(cohort, corrupt_slide):
    items = run([*cohort, corrupt_slide], use_gpu=False)
    check_events(items, cohort, corrupt_slide)
    assert all(type(b.patches).__module__ == "numpy" for b in items if isinstance(b, CollatedPatchBatch))


@pytest.mark.gpu
def test_gpu_waits_on_consumer_stream(cohort, corrupt_slide, monkeypatch):
    import cupy as cp

    seen, wait = [], CollatedPatchBatch.wait_ready
    monkeypatch.setattr(CollatedPatchBatch, "wait_ready", lambda b, s=None: (seen.append((b, s)), wait(b, s))[1])
    stream = torch.cuda.Stream()
    items = run([*cohort, corrupt_slide], use_gpu=True, stream=stream)
    batches = [b for b in items if isinstance(b, CollatedPatchBatch)]
    check_events(items, cohort, corrupt_slide)
    assert batches and all(isinstance(b.patches, cp.ndarray) for b in batches)
    waited = [b for b, s in seen if s is stream]
    assert len(waited) == len(batches) and all(any(b is w for w in waited) for b in batches)
