"""wsi-embed timings per slide, plus the coords it kept, written for bench_trident.py to reuse."""

import json
import os
import sys
import time

import h5py
import numpy as np
import torch

from wsi_embed import Embedder

preset, precision, workers, coords_out, slides = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:]
emb = Embedder(preset, batch_size=int(os.environ.get("BS", 256)), precision=precision, progress=False)
for _ in emb.embed(slides[:1], num_workers=workers):
    pass
res = {}
for p in slides:
    name = os.path.basename(p).rsplit(".", 1)[0]
    t = time.perf_counter()
    se = emb.embed_slide(p) if workers == 0 else next(iter(emb.embed([p], num_workers=workers)))
    torch.cuda.synchronize()
    res[name] = {"patches": len(se.coords), "seconds": round(time.perf_counter() - t, 2)}
    os.makedirs(coords_out, exist_ok=True)
    with h5py.File(f"{coords_out}/{name}.h5", "w") as f:
        d = f.create_dataset("coords", data=np.asarray(se.coords, dtype=np.int64))
        d.attrs.update(patch_size=256, level0_magnification=20, target_magnification=20)
t = time.perf_counter()
n = sum(len(se.coords) for se in emb.embed(slides, num_workers=workers))
torch.cuda.synchronize()
res["all_slides_one_call"] = {"patches": n, "seconds": round(time.perf_counter() - t, 2)}
print(json.dumps(res))
