"""Multi-GPU weak scaling: one `to_disk` process per GPU, each on its shard, from each storage.

Every GPU gets `SETS` copies of the big slides, so a perfect run keeps the same seconds at any GPU count. Efficiency
at n GPUs is patches/s over n times the 1-GPU patches/s. Page cache for the slides is dropped before each run.
Every copy of a slide must give the same coords and features (cosine >= 0.999) as the 1-GPU run.

Knobs, all optional environment variables:

- `WSI_EMBED_BENCH_STORAGE`: `label=dir,...`, like `local=/scratch/x,network=/home/x`. Default `tests/.cache/scaling`.
- `WSI_EMBED_BENCH_GPUS`: one device per rank. Default `CUDA_VISIBLE_DEVICES`, else every GPU. `0,0`: 2 ranks on GPU 0.
- `WSI_EMBED_BENCH_ENCODER` (`vit-l-random`), `WSI_EMBED_BENCH_BATCH` (512), `WSI_EMBED_BENCH_WORKERS` (8),
  `WSI_EMBED_BENCH_SETS` (2), `WSI_EMBED_BENCH_SLIDES` (the three CMU slides).
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from bench import BIG_SLIDES, CACHE, cached_slides, need, save

from wsi_embed.io._h5 import h5_path, read_h5
from wsi_embed.io.manifest import manifest_path

pytestmark = [pytest.mark.benchmark, pytest.mark.gpu, pytest.mark.multigpu]

ENV = os.environ.get
STORAGE = dict(s.split("=", 1) for s in ENV("WSI_EMBED_BENCH_STORAGE", f"local={CACHE / 'scaling'}").split(","))
ENCODER = ENV("WSI_EMBED_BENCH_ENCODER", "vit-l-random")
BATCH, WORKERS, SETS = (int(ENV(f"WSI_EMBED_BENCH_{k}", d)) for k, d in [("BATCH", 512), ("WORKERS", 8), ("SETS", 2)])
SLIDES = tuple(ENV("WSI_EMBED_BENCH_SLIDES", ",".join(BIG_SLIDES)).split(","))
WORKER = Path(__file__).with_name("scaling_worker.py")
MIN_COSINE = 0.999


def gpus() -> list[str]:
    if ids := ENV("WSI_EMBED_BENCH_GPUS") or ENV("CUDA_VISIBLE_DEVICES"):
        return ids.split(",")
    return [str(i) for i in range(torch.cuda.device_count())]


def copies(root: Path, sources: list[str], sets: int) -> dict[Path, str]:
    """`sets` copies of `sources` in `root` as `<set>-<name>`, made once. Maps each copy to its source name."""
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in range(sets):
        for src in map(Path, sources):
            if not (dst := root / f"{k:03d}-{src.name}").exists():
                shutil.copyfile(src, part := dst.with_name(dst.name + ".part"))
                part.rename(dst)
            out[dst] = src.stem
    return out


def evict(paths) -> None:
    """Drop the page cache of `paths`, so the run reads from the storage and not from RAM."""
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def run(devices: list[str], slides: list[Path], out: Path, warm: str) -> dict:
    """One worker per device on the same slides, each on its shard. Returns the merged timings and per-rank rows."""
    shutil.rmtree(out, ignore_errors=True)
    (ready := out / "ready").mkdir(parents=True)
    evict(slides)
    n, procs = len(devices), []
    for i, dev in enumerate(devices):
        args: dict[str, object] = dict(
            encoder=ENCODER, batch=BATCH, workers=WORKERS, warm=warm, ready=str(ready), rank=i, world=n
        )
        args |= dict(slides=list(map(str, slides)), out=str(out), result=str(out / f"rank.{i}.json"))
        env = os.environ | {"CUDA_VISIBLE_DEVICES": dev}
        procs.append(subprocess.Popen([sys.executable, str(WORKER), json.dumps(args)], env=env))
    assert [p.wait() for p in procs] == [0] * n
    ranks = [json.loads((out / f"rank.{i}.json").read_text()) for i in range(n)]
    for i, (r, dev) in enumerate(zip(ranks, devices)):
        rows = [json.loads(ln) for ln in manifest_path(out / ENCODER, i).read_text().splitlines()]
        assert not r["failed"] and {x["status"] for x in rows} == {"success"}, r["failed"]
        r |= {"device": dev, "slides": len(rows), "patches": sum(x["n_patches"] for x in rows)}
        r |= {"seconds": round(r["t1"] - r["t0"], 3), "start_skew_s": round(r["t0"] - min(x["t0"] for x in ranks), 3)}
    secs, patches = max(r["t1"] for r in ranks) - min(r["t0"] for r in ranks), sum(r["patches"] for r in ranks)
    assert sum(r["slides"] for r in ranks) == len(slides)
    for r in ranks:
        del r["t0"], r["t1"]
    return {"gpus": n, "patches": patches, "seconds": round(secs, 3), "patches_per_s": round(patches / secs, 1)} | {
        "ranks": ranks
    }


def mismatches(out: Path, cohort: dict[Path, str], ref: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[str]:
    """Copies whose coords or features differ from their source's in the first run, which `ref` holds after it."""
    bad = []
    for path, src in cohort.items():
        x = read_h5(h5_path(out / ENCODER, path.stem))
        coords, feats = ref.setdefault(src, (x.coords, x.features.astype(np.float32)))
        if not np.array_equal(x.coords, coords):
            bad.append(f"{out.name}/{path.stem}: coords differ")
            continue
        f = x.features.astype(np.float32)
        cos = (f * feats).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(feats, axis=1) + 1e-12)
        if cos.min() < MIN_COSINE:
            bad.append(f"{out.name}/{path.stem}: min cosine {cos.min():.5f}")
    return bad


@pytest.mark.parametrize("label", list(STORAGE))
def test_scaling(label, real_slide):
    devices = gpus()
    if len(devices) < 2:
        pytest.skip(f"needs 2 or more GPUs, got {devices}")
    if ENCODER != "vit-l-random":
        need(ENCODER)
    root = Path(STORAGE[label])
    counts = sorted({c for c in (1, 2, 4, 8) if c < len(devices)} | {len(devices)})
    t = time.perf_counter()
    cohort = copies(root / "slides", cached_slides(SLIDES), SETS * counts[-1])
    print(f"\n{label}: {len(cohort)} slides in {root / 'slides'} ready in {time.perf_counter() - t:.0f} s")
    rows, ref, bad = [], {}, []
    for n in counts:
        mine = dict(list(cohort.items())[: len(SLIDES) * SETS * n])
        row = run(devices[:n], list(mine), out := root / f"out-{n}gpu", real_slide)
        bad += mismatches(out, mine, ref)
        shutil.rmtree(out)
        base = (rows or [row])[0]["patches_per_s"]
        row["efficiency"] = round(row["patches_per_s"] / (n * base), 3)
        rows.append(row)
        busy = [r["gpu_busy_pct"] for r in row["ranks"]]
        print(f"{label} {n} GPU: {row['patches_per_s']} patches/s, {row['seconds']} s, eff {row['efficiency']} {busy=}")
    info = {"storage": label, "dir": str(root), "encoder": ENCODER, "batch_size": BATCH, "num_workers": WORKERS}
    info |= {"cpus_allowed": len(os.sched_getaffinity(0))}
    info |= {"slides_per_gpu": len(SLIDES) * SETS, "sources": list(SLIDES), "devices": devices}
    print(save(f"scaling-{label}", info | {"runs": rows, "mismatches": bad}))
    assert not bad, bad
