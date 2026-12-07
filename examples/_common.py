"""Shared bits of the examples: arguments, synthetic slides and a toy attention-MIL head."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

SIZE, MPP = 1024, 0.5


def parser(doc: str | None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--encoder", default="vit-tiny-random", help="encoder name, see `wsi-embed list-encoders`")
    p.add_argument("--slides", nargs="+", help="slide paths. Default: synthetic slides in --workdir")
    p.add_argument("--device", help="cpu or cuda. Default: cuda if available")
    p.add_argument("--workdir", type=Path, help="where to write outputs. Default: a new temp dir")
    return p


def setup(args: argparse.Namespace, n: int = 4) -> tuple[list[str], Path]:
    """The slides to embed and the work dir. Writes `n` synthetic slides when no `--slides` are given."""
    work = args.workdir or Path(tempfile.mkdtemp(prefix="wsi-embed-example-"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"work dir: {work}")
    return args.slides or [synthetic_slide(work / f"slide_{i}.tif", seed=i) for i in range(n)], work


def synthetic_slide(path: Path, seed: int) -> str:
    """A two-level pyramidal TIFF at 0.5 mpp: white glass with a few textured pink blobs. Needs `tifffile`."""
    import tifffile

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    mask = np.zeros((SIZE, SIZE), bool)
    for cy, cx, ry, rx in rng.uniform([200, 200, 100, 100], [SIZE - 200, SIZE - 200, 200, 200], (4, 4)):
        mask |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
    nuclei = rng.random((SIZE, SIZE, 1)) < 0.25
    tissue = np.where(nuclei, [120, 70, 150], [225, 150, 190]) + rng.normal(0, 12, (SIZE, SIZE, 3))
    img = np.clip(np.where(mask[..., None], tissue, 245), 0, 255).astype(np.uint8)
    res = 1e4 / MPP
    with tifffile.TiffWriter(path) as tif:
        for level in (0, 1):
            sub, r = img[:: 2**level, :: 2**level], res / 2**level
            kw = dict(photometric="rgb", compression="deflate", resolution=(r, r), resolutionunit="CENTIMETER")
            tif.write(sub, tile=(256, 256), subfiletype=level, **kw)
    return str(path)


def check_failed(failed: dict[str, str]) -> None:
    """Exit with the errors if any slide failed."""
    if failed:
        sys.exit("failed slides:\n" + "\n".join(f"  {w}: {e.splitlines()[0]}" for w, e in failed.items()))


class AttentionMIL(nn.Module):
    """Attention pooling over the patches of one slide, then a linear classifier. `(N, D) -> (classes,)`."""

    def __init__(self, dim: int, classes: int = 2, hidden: int = 64) -> None:
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.classifier = nn.Linear(dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier((torch.softmax(self.attention(x), 0) * x).sum(0))
