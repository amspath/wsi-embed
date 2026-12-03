"""Runs `to_disk` with `vit-tiny-random` on CPU in a subprocess, for signal and sharding tests."""

import os
import subprocess
import sys
import time
from pathlib import Path

BATCH = 13


def spawn(out: Path, slides: list[str], shard: str = "", delay: float = 0.0, **env: str) -> subprocess.Popen:
    """Start a `to_disk` run. `delay` sleeps before each forward pass. `env` adds environment variables."""
    args = [sys.executable, __file__, str(out), shard, str(delay), *slides]
    return subprocess.Popen(args, env=os.environ | env, stderr=subprocess.PIPE, text=True)


def wait_for_row(out: Path, proc: subprocess.Popen, timeout: float = 120) -> None:
    """Block until a manifest row exists under `out`. Fails if the run ends first or `timeout` passes."""
    end = time.monotonic() + timeout
    while not any(p.stat().st_size for p in out.glob("*/manifest.*.jsonl")):
        assert proc.poll() is None, proc.communicate()[1]
        assert time.monotonic() < end, "no manifest row in time"
        time.sleep(0.05)


if __name__ == "__main__":
    import torch

    from wsi_embed import Embedder

    out, shard, delay, *slides = sys.argv[1:]
    emb = Embedder("vit-tiny-random", device="cpu", batch_size=BATCH, progress=False)
    assert isinstance(emb.encoder, torch.nn.Module)
    if float(delay):
        emb.encoder.register_forward_pre_hook(lambda m, i: time.sleep(float(delay)))
    emb.to_disk(slides, out, num_workers=2, shard=shard or None)
