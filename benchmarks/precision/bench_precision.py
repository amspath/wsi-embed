"""Speed, drift and downstream quality of each precision, per preset.

Throughput is the forward pass with preprocessing on random tiles. Drift is the cosine to fp32 features on PanNuke
tiles. Quality is a linear probe on the 19 PanNuke tissue types: fold 1 trains, fold 2 tests.

    uv run --with scikit-learn --with pyarrow python benchmarks/precision/bench_precision.py uni2-h virchow2
"""

import io
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[2] / "tests" / "benchmarks"))
from bench import save  # noqa: E402

from wsi_embed import load_encoder  # noqa: E402
from wsi_embed.encoders.preprocess import as_nchw  # noqa: E402
from wsi_embed.engine.runtime import Plan, forward, prepare  # noqa: E402

F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16
PLANS = {
    "fp32": (Plan(F32, None), False),
    "tf32": (Plan(F32, None), True),
    "fp16": (Plan(F32, F16), False),
    "bf16": (Plan(F32, BF16), False),
    "fp16-weights": (Plan(F16, None), False),
    "bf16-weights": (Plan(BF16, None), False),
}
N_PER_FOLD, BATCH, ITERS = 1500, 64, 20


def pannuke(fold: int, size: int, n: int = N_PER_FOLD) -> tuple[np.ndarray, np.ndarray]:
    root = Path(snapshot_download("RationAI/PanNuke", repo_type="dataset", local_files_only=True))
    t = pq.read_table(next(root.glob(f"data/fold{fold}-*.parquet")), columns=["image", "tissue"])
    idx = np.random.default_rng(fold).permutation(t.num_rows)[:n]
    imgs, tissue = t.column("image").to_pylist(), t.column("tissue").to_pylist()
    load = lambda i: np.asarray(Image.open(io.BytesIO(imgs[i]["bytes"])).convert("RGB").resize((size, size)))
    return np.stack([load(i) for i in idx]), np.array([tissue[i] for i in idx])


def set_tf32(on: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = on


def features(enc, tiles: np.ndarray, plan: Plan) -> torch.Tensor:
    x = as_nchw(tiles)
    return torch.cat([forward(enc, x[i : i + BATCH].cuda(), plan).float().cpu() for i in range(0, len(x), BATCH)])


def throughput(enc, plan: Plan) -> float:
    t = enc.spec.tile_size
    x = torch.randint(0, 256, (BATCH, 3, t, t), dtype=torch.uint8, device="cuda")
    for _ in range(3):
        forward(enc, x, plan)
    torch.cuda.synchronize()
    s = time.perf_counter()
    for _ in range(ITERS):
        forward(enc, x, plan)
    torch.cuda.synchronize()
    return BATCH * ITERS / (time.perf_counter() - s)


@torch.inference_mode()
def max_activation(enc, tiles: np.ndarray) -> float:
    """Largest |output| of any module in an fp32 forward. Above 65504 overflows fp16."""
    peak = [0.0]

    def hook(m, i, o):
        if isinstance(o, torch.Tensor) and o.is_floating_point():
            peak[0] = max(peak[0], o.abs().max().item())

    hs = [m.register_forward_hook(hook) for m in enc.modules()]
    features(enc, tiles[:BATCH], PLANS["fp32"][0])
    for h in hs:
        h.remove()
    return peak[0]


def probe(train: torch.Tensor, y_train: np.ndarray):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(train.numpy(), y_train)


def run(name: str) -> dict:
    size = load_encoder(name).spec.tile_size
    (xa, ya), (xb, yb) = (pannuke(f, size) for f in (1, 2))
    out = {"preset": name, "batch_size": BATCH, "tiles_per_fold": N_PER_FOLD, "precisions": {}}
    ref = None
    for p, (plan, tf32) in PLANS.items():
        set_tf32(tf32)
        enc = prepare(load_encoder(name), torch.device("cuda"), plan)
        if p == "fp32":
            out["fp32_max_activation"] = round(max_activation(enc, xa), 1)
        fa, fb = features(enc, xa, plan), features(enc, xb, plan)
        r = {"patches_per_s": round(throughput(enc, plan), 1), "nonfinite": int((~fa.isfinite()).sum())}
        if ref is None:
            ref = fa, fb, probe(fa, ya)
        cos = F.cosine_similarity(torch.cat([fa, fb]), torch.cat(ref[:2]))
        clf = probe(fa, ya)
        r |= {
            "cos_min": round(cos.min().item(), 6),
            "cos_p01": round(cos.quantile(0.01).item(), 6),
            "cos_mean": round(cos.mean().item(), 6),
            "probe_bacc": round(balanced_accuracy_score(yb, clf.predict(fb.numpy())), 4),
            "fp32_probe_bacc": round(balanced_accuracy_score(yb, ref[2].predict(fb.numpy())), 4),
            "fp32_probe_agreement": round(
                float((ref[2].predict(fb.numpy()) == ref[2].predict(ref[1].numpy())).mean()), 4
            ),
        }
        print(name, p, r, flush=True)
        del enc
        torch.cuda.empty_cache()
        out["precisions"][p] = r
    set_tf32(False)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(save(f"precision-{name}", run(name)))
        torch.cuda.empty_cache()
