"""One rank of the scaling benchmark: warm up, wait for every rank, then time `to_disk` on its shard."""

import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import pynvml
from bench import GpuBusy, vit_l

from wsi_embed import Embedder


def barrier(ready: Path, rank: int, world: int, timeout: float = 1800) -> None:
    (ready / str(rank)).touch()
    end = time.monotonic() + timeout
    while len(list(ready.iterdir())) < world:
        if time.monotonic() > end:
            raise TimeoutError(f"rank {rank}: only {len(list(ready.iterdir()))} of {world} ranks ready")
        time.sleep(0.05)


if __name__ == "__main__":
    a = json.loads(sys.argv[1])
    emb = Embedder(vit_l() if a["encoder"] == "vit-l-random" else a["encoder"], batch_size=a["batch"], progress=False)
    for _ in emb.embed([a["warm"]], num_workers=a["workers"]):
        pass
    barrier(Path(a["ready"]), a["rank"], a["world"])
    try:
        busy = GpuBusy()
    except pynvml.NVMLError:
        busy = None
    with busy or nullcontext():
        t0 = time.time()
        emb.to_disk(a["slides"], a["out"], a["workers"], shard=(a["rank"], a["world"]))
        t1 = time.time()
    result = {
        "t0": t0,
        "t1": t1,
        "gpu_busy_pct": busy and round(busy.mean, 1),
        "failed": emb.failed,
        "timings": {k: [round(s, 3), n] for k, (s, n) in emb.timings.items()},
    }
    Path(a["result"]).write_text(json.dumps(result))
