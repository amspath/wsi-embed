"""Per-slide HDF5 writer and reader with atomic renames."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import h5py
import numpy as np

if TYPE_CHECKING:
    from wsi_embed.engine.embedder import SlideEmbedding

JSON_ATTRS = ("spec", "patching", "versions")
TMP = ".h5.tmp-"


@dataclass
class H5Slide:
    features: np.ndarray
    coords: np.ndarray
    attrs: dict[str, Any]
    columns: dict[str, np.ndarray] = field(default_factory=dict)


def h5_path(encoder_dir: str | Path, wsi_id: str) -> Path:
    return Path(encoder_dir) / "h5" / f"{wsi_id}.h5"


def write_h5(
    path: str | Path,
    emb: SlideEmbedding,
    dtype: Literal["float16", "float32"] = "float16",
    compression: Literal["none", "lzf"] = "none",
) -> Path:
    """Write `emb` to a temp file next to `path`, then rename it. On error no file is left at `path`."""
    path = Path(path)
    tmp = path.with_name(f"{path.stem}{TMP}{os.getpid()}")
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"compression": None if compression == "none" else compression}
    try:
        with h5py.File(tmp, "w") as f:
            f.create_dataset("features", data=emb.features.numpy().astype(dtype), **kw)
            f.create_dataset("coords", data=np.asarray(emb.coords, dtype=np.int32), **kw)
            for k, v in emb.meta.get("columns", {}).items():
                v = np.asarray(v)
                f.create_dataset(f"meta/{k}", data=v.astype("S") if v.dtype.kind == "U" else v, **kw)
            f.attrs.update(
                {"wsi_id": emb.wsi_id, "encoder": emb.encoder, "patch_size_level0": emb.patch_size_level0}
                | ({"mpp": emb.meta["spec"]["mpp"]} if "spec" in emb.meta else {})
                | {k: json.dumps(emb.meta[k]) for k in JSON_ATTRS if k in emb.meta}
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def h5_attrs(f: h5py.File | str | Path) -> dict[str, Any]:
    if not isinstance(f, h5py.File):
        with h5py.File(f, "r") as f:
            return h5_attrs(f)
    return {
        k: json.loads(v) if k in JSON_ATTRS else v.item() if isinstance(v, np.generic) else v
        for k, v in f.attrs.items()
    }


def read_h5(path: str | Path, dim: int | None = None) -> H5Slide:
    """Read one slide. `dim` keeps the first `dim` feature columns and reads only those from disk."""
    with h5py.File(path, "r") as f:
        cols = {k: v[:] for k, v in f.get("meta", {}).items()}
        return H5Slide(
            f["features"][:, :dim],
            f["coords"][:],
            h5_attrs(f),
            {k: v.astype(str) if v.dtype.kind == "S" else v for k, v in cols.items()},
        )


def cleanup_stale_tmp(directory: str | Path, wsi_ids: Iterable[str] | None = None) -> list[Path]:
    """Remove temp files left by killed writers, only those of `wsi_ids` if given. Returns the removed paths."""
    keep = None if wsi_ids is None else set(wsi_ids)
    stale = [p for p in Path(directory).glob(f"*{TMP}*") if keep is None or p.name.split(TMP)[0] in keep]
    for p in stale:
        p.unlink(missing_ok=True)
    return stale
