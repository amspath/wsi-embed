"""Shared fixtures: synthetic slides, a real test slide, and GPU test skipping."""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import tifffile

SIZE = 1024
MPP = 0.5
CACHE = Path(__file__).parent / ".cache"
REAL_SLIDE_URL = "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs"


def has_gpu() -> bool:
    probe = "import cupy, torch; assert torch.cuda.is_available() and cupy.cuda.runtime.getDeviceCount()"
    return subprocess.run([sys.executable, "-c", probe], capture_output=True).returncode == 0


def pytest_collection_modifyitems(config, items):
    gpu_items = [i for i in items if "gpu" in i.keywords]
    if gpu_items and not has_gpu():
        for item in gpu_items:
            item.add_marker(pytest.mark.skip(reason="needs CUDA and cupy"))


def write_slide(path: Path, img: np.ndarray, mpp: float = MPP) -> str:
    """Write `img` as a two-level pyramidal TIFF with `mpp` in the resolution tags. Returns the path."""
    res = (1e4 / mpp, 1e4 / mpp)
    with tifffile.TiffWriter(path) as tif:
        for level, sub in enumerate([img, img[::2, ::2]]):
            tif.write(
                sub,
                tile=(256, 256),
                photometric="rgb",
                compression="deflate",
                subfiletype=level,
                resolution=(res[0] / 2**level, res[1] / 2**level),
                resolutionunit="CENTIMETER",
            )
    return str(path)


def tissue_image(seed: int) -> np.ndarray:
    """White background with textured H&E-like blobs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    mask = np.zeros((SIZE, SIZE), bool)
    for _ in range(4):
        cy, cx = rng.uniform(200, SIZE - 200, 2)
        ry, rx = rng.uniform(100, 200, 2)
        mask |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
    stroma = np.array([225, 150, 190])
    nuclei = np.array([120, 70, 150])
    t = rng.random((SIZE, SIZE, 1)) < 0.25
    tissue = np.where(t, nuclei, stroma) + rng.normal(0, 12, (SIZE, SIZE, 3))
    img = np.full((SIZE, SIZE, 3), 245.0)
    img[mask] = tissue[mask]
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def slides_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("slides")


@pytest.fixture(scope="session")
def tissue_slide(slides_dir) -> str:
    return write_slide(slides_dir / "tissue.tif", tissue_image(0))


@pytest.fixture(scope="session")
def quadrant_slide(slides_dir) -> str:
    img = np.empty((SIZE, SIZE, 3), np.uint8)
    h = SIZE // 2
    img[:h, :h], img[:h, h:], img[h:, :h], img[h:, h:] = [200, 50, 50], [50, 200, 50], [50, 50, 200], [200, 200, 50]
    return write_slide(slides_dir / "quadrant.tif", img)


@pytest.fixture(scope="session")
def blank_slide(slides_dir) -> str:
    return write_slide(slides_dir / "blank.tif", np.full((SIZE, SIZE, 3), 255, np.uint8))


@pytest.fixture(scope="session")
def corrupt_slide(slides_dir) -> str:
    path = slides_dir / "corrupt.tif"
    path.write_bytes(np.random.default_rng(0).bytes(4096))
    return str(path)


@pytest.fixture(scope="session")
def cohort(slides_dir) -> list[str]:
    return [write_slide(slides_dir / f"cohort_{i}.tif", tissue_image(100 + i)) for i in range(5)]


@pytest.fixture(scope="session")
def real_slide() -> str:
    path = CACHE / "CMU-1-Small-Region.svs"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(REAL_SLIDE_URL, tmp)
        except OSError as e:
            pytest.skip(f"real_slide unavailable offline: {e}")
        tmp.rename(path)
    return str(path)


@pytest.fixture
def mean_rgb():
    """An encoder whose features are the mean RGB of each tile, in 0 to 255."""
    from dataclasses import replace

    import torch

    from wsi_embed import wrap
    from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM

    class MeanRGB(torch.nn.Module):
        def forward(self, x):
            return x.mean((2, 3))

    spec = replace(VIT_TINY_RANDOM, name="mean-rgb", embed_dim=3, mean=(0.0,) * 3, std=(1 / 255,) * 3)
    return wrap(MeanRGB(), spec)
