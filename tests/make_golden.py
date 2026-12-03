"""Writes the frozen output dir `tests/data/golden/` with `to_disk` and `vit-tiny-random` on CPU.

Run `uv run python tests/make_golden.py` only for a deliberate format change, with a deviation and CHANGELOG entry.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from conftest import tissue_image, write_slide

GOLDEN = Path(__file__).parent / "data" / "golden"
SLIDES = ("tissue.tif", "blank.tif", "corrupt.tif")


def write_slides(d: Path) -> None:
    write_slide(d / "tissue.tif", tissue_image(0))
    write_slide(d / "blank.tif", np.full((1024, 1024, 3), 255, np.uint8))
    (d / "corrupt.tif").write_bytes(np.random.default_rng(0).bytes(4096))


def make(out: Path) -> None:
    """Embed `SLIDES` into `out` from a temp dir, so manifest paths are the bare file names."""
    from wsi_embed import Embedder

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        write_slides(Path(d))
        os.chdir(d)
        try:
            emb = Embedder("vit-tiny-random", device="cpu", batch_size=13, keep_meta=True, progress=False)
            emb.to_disk(list(SLIDES), out.resolve(), num_workers=1)
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    shutil.rmtree(GOLDEN, ignore_errors=True)
    make(GOLDEN)
