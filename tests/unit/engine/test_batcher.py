"""Cross-slide batching and reassembly over random chunking, interleaving and failures."""

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from wsi_embed.engine.batcher import Batcher, Reassembler

slide_st = st.tuples(st.lists(st.integers(0, 40), max_size=6), st.none() | st.integers(0, 6))


def chunk(slide: int, start: int, n: int) -> tuple[torch.Tensor, np.ndarray]:
    rows = torch.arange(start, start + n)
    return torch.stack([torch.full((n,), slide), rows], 1), np.stack([rows.numpy(), rows.numpy() * 2], 1)


@settings(max_examples=300, deadline=None)
@given(slides=st.lists(slide_st, min_size=1, max_size=6), batch_size=st.integers(1, 64), data=st.data())
def test_every_row_comes_back_once_in_order(slides, batch_size, data):
    events = {}
    for s, (sizes, fail_at) in enumerate(slides):
        sizes = sizes[:fail_at] if fail_at is not None else sizes
        events[s] = [("chunk", n) for n in sizes] + [("fail" if fail_at is not None else "end", 0)]
    order = data.draw(st.permutations([s for s, ev in events.items() for _ in ev]))

    batcher, reasm, ended, results, starts = Batcher(batch_size), Reassembler(2), set(), {}, dict.fromkeys(events, 0)

    def consume(batches):
        for b in batches:
            assert len(b.images) == len(b.slots) == batch_size
            for r in reasm.put(b.images.float(), b.slots):
                assert r.wsi_id in ended and r.wsi_id not in results
                results[r.wsi_id] = r

    for s in order:
        kind, n = events[s].pop(0)
        wid = f"s{s}"
        if kind == "chunk":
            consume(batcher.add(wid, *chunk(s, starts[s], n)))
            starts[s] += n
        elif kind == "end":
            ended.add(wid)
            for r in reasm.end(batcher.end(wid)):
                assert wid not in results
                results[wid] = r
        else:
            batcher.fail(wid)
            reasm.fail(wid)
    consume(batcher.flush())

    ok = {f"s{s}": starts[s] for s, (_, fail_at) in enumerate(slides) if fail_at is None}
    assert results.keys() == ok.keys()
    for wid, n in ok.items():
        r, s = results[wid], int(wid[1:])
        want, coords = chunk(s, 0, n)
        assert r.features.shape == (n, 2)
        torch.testing.assert_close(r.features, want.float())
        np.testing.assert_array_equal(r.coords.reshape(-1, 2), coords)


def test_padding_is_marked():
    b = Batcher(4)
    assert list(b.add("a", torch.ones(3, 2), np.zeros((3, 2)))) == []
    (last,) = b.flush()
    assert last.slots == [("a", 0), ("a", 1), ("a", 2), None]
    assert last.images[3].eq(0).all() and list(b.flush()) == []


def test_zero_patch_slide_gives_empty_result():
    (r,) = Reassembler(7).end(Batcher(4).end("empty"))
    assert r.features.shape == (0, 7) and r.coords.shape == (0, 2)


def test_batch_size_must_be_positive():
    with pytest.raises(ValueError, match="batch_size"):
        Batcher(0)
