"""TRIDENT timings per slide: its own segmentation and features, and features on wsi-embed's coords."""

import json
import os
import sys
import time

import h5py
import torch
from trident import load_wsi
from trident.patch_encoder_models import encoder_factory
from trident.segmentation_models import segmentation_model_factory

enc_name, out, coords_dir, slides = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
bs, dev = int(os.environ.get("BS", 256)), "cuda:0"
seg = segmentation_model_factory("hest", confidence_thresh=0.5)
enc = encoder_factory(enc_name).eval().to(dev)
with torch.inference_mode(), torch.autocast("cuda", dtype=enc.precision, enabled=enc.precision != torch.float32):
    enc(torch.zeros(bs, 3, 224, 224, device=dev))
    torch.cuda.synchronize()


def run(path, job, given=None):
    t = {}
    with load_wsi(slide_path=path, lazy_init=False) as s:
        s.max_workers = None
        t0 = time.perf_counter()
        if given is None:
            s.segment_tissue(
                segmentation_model=seg, target_mag=seg.target_mag, job_dir=job, device=dev, holes_are_tissue=True
            )
            t1 = time.perf_counter()
            t["segment"] = t1 - t0
            cp = s.extract_tissue_coords(target_mag=20, patch_size=256, save_coords=f"{job}/coords")
            t2 = time.perf_counter()
            t["coords"] = t2 - t1
        else:
            cp, t2 = given, t0
        fp = s.extract_patch_features(
            patch_encoder=enc, coords_path=cp, save_features=f"{job}/feat", device=dev, batch_limit=bs
        )
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        t["features"] = t3 - t2
        n = h5py.File(fp)["features"].shape[0]
    return {"patches": n, "seconds": round(t3 - t0, 2), "stages": {k: round(v, 2) for k, v in t.items()}}


res = {"own_tissue": {}, "same_coords": {}}
for p in slides:
    name = os.path.basename(p).rsplit(".", 1)[0]
    res["own_tissue"][name] = run(p, f"{out}/{enc_name}/own")
    if coords_dir != "-":
        res["same_coords"][name] = run(p, f"{out}/{enc_name}/same", f"{coords_dir}/{name}.h5")
print(json.dumps(res))
