"""Per-shard JSONL manifest of finished and failed slides, and the resume planner."""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import yaml

from wsi_embed.io._h5 import h5_path


@dataclass(frozen=True)
class ManifestRow:
    wsi_id: str
    path: str
    n_patches: int
    status: Literal["success", "failed"]
    seconds: float
    error: str | None = None


def manifest_path(encoder_dir: str | Path, shard: int = 0) -> Path:
    return Path(encoder_dir) / f"manifest.{shard}.jsonl"


def append_row(path: str | Path, row: ManifestRow) -> None:
    """Append one line and fsync it. Starts a new line first if a killed writer left a partial one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(size - 1, 0))
        lead = b"\n" if size and f.read(1) != b"\n" else b""
        f.write(lead + json.dumps(asdict(row)).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())


def read_manifest(encoder_dir: str | Path) -> dict[str, ManifestRow]:
    """Latest row per slide over all shard manifests. A success beats a failure. Partial lines are skipped."""
    rows: dict[str, ManifestRow] = {}
    for p in sorted(Path(encoder_dir).glob("manifest.*.jsonl")):
        for line in filter(str.strip, p.read_text().splitlines()):
            try:
                r = ManifestRow(**json.loads(line))
            except (ValueError, TypeError):
                warnings.warn(f"skipping a partial line in {p}: {line[:80]!r}", stacklevel=2)
                continue
            if r.status == "success" or rows.get(r.wsi_id, r).status != "success":
                rows[r.wsi_id] = r
    return rows


def write_yaml(path: str | Path, data: object) -> None:
    """Write `data` through a temp file and a rename. A file that already holds the same YAML is left untouched."""
    path, text = Path(path), yaml.safe_dump(data, sort_keys=False)
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def check_config_hash(encoder_dir: str | Path, current: str) -> None:
    """Raise if `encoder_dir` holds output made with another config hash."""
    p = Path(encoder_dir) / "config.yaml"
    if p.exists() and (old := (yaml.safe_load(p.read_text()) or {}).get("config_hash")) != current:
        raise ValueError(
            f"encoder {p.parent.name!r}: {p} has config hash {old}, but the current config hashes to {current}. "
            f"Write to a new output dir, or delete {p.parent} to start over. "
            "A wsi-patching upgrade can also change the hash."
        )


def plan_work(
    wsi_ids: Iterable[str], encoders: Mapping[str, str], out_dir: str | Path, retry_failed: bool = False
) -> dict[str, list[str]]:
    """Encoders still missing per slide, for `encoders` as name -> config hash. Slides with nothing to do are left out.

    Done means the final h5 exists. Failed slides are skipped unless `retry_failed`. Raises on a config hash mismatch.
    """
    out = Path(out_dir)
    for name, h in encoders.items():
        check_config_hash(out / name, h)
    failed = {
        n: set() if retry_failed else {w for w, r in read_manifest(out / n).items() if r.status == "failed"}
        for n in encoders
    }
    plan = {w: [n for n in encoders if w not in failed[n] and not h5_path(out / n, w).exists()] for w in wsi_ids}
    return {w: ns for w, ns in plan.items() if ns}
