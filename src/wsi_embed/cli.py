"""The `wsi-embed` command line: run, submit, status, verify, inspect, list-encoders and download."""

from __future__ import annotations

import csv
import glob
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import h5py
import tyro
import tyro.extras
import yaml

from wsi_embed.config import EmbedConfig
from wsi_embed.encoders.registry import download_weights, encoder_spec, list_encoders
from wsi_embed.io._h5 import h5_attrs, h5_path
from wsi_embed.io.manifest import read_manifest
from wsi_embed.slurm import Slurm, load_cluster, sbatch_script
from wsi_embed.slurm import submit as submit_job


def read_slides(entries: Sequence[str]) -> dict[str, str]:
    """`wsi_id -> path` from paths, globs and CSV files with `slide_id,path`. Raises ValueError on duplicate ids."""
    pairs: list[tuple[str, str]] = []
    for e in entries:
        if e.endswith(".csv"):
            with open(e, newline="") as f:
                pairs += [(r["slide_id"], r["path"]) for r in csv.DictReader(f)]
        elif any(c in e for c in "*?["):
            if not (hits := sorted(glob.glob(e))):
                raise ValueError(f"no slides match {e!r}")
            pairs += [(Path(p).stem, p) for p in hits]
        else:
            pairs.append((Path(e).stem, e))
    by_id: dict[str, str] = {}
    if dups := [f"{w!r}: {by_id[w]} and {p}" for w, p in pairs if by_id.setdefault(w, p) != p]:
        raise ValueError("duplicate slide ids:\n  " + "\n  ".join(dups))
    return by_id


def encoder_dirs(out: Path) -> list[Path]:
    """`out` itself if it is an encoder dir, else every encoder dir in it."""
    return [out] if (out / "config.yaml").exists() else sorted(p.parent for p in out.glob("*/config.yaml"))


def run_command(default: EmbedConfig):
    def run(cfg: Annotated[EmbedConfig, tyro.conf.arg(name="")] = default, config: Path | None = None) -> None:
        """Embed slides to disk, resumable. `--config` loads a YAML; flags override it."""
        from wsi_embed.engine.embedder import Embedder

        slides = read_slides(cfg.slides)
        if not slides or not cfg.encoders:
            raise ValueError("give at least one slide with --slides and one encoder with --encoders")
        emb = Embedder(
            cfg.encoders,
            batch_size={n: cfg.batch_sizes.get(n, cfg.batch_size) for n in cfg.encoders},
            precision=cfg.precision,
            keep_meta=cfg.keep_meta,
            preview=str(Path(cfg.out) / "previews" / "{group}" / "{slide_id}.png") if cfg.preview else None,
            progress=cfg.progress,
            profile=cfg.profile,
            compile=cfg.compile,
            cuda_graphs=cfg.cuda_graphs,
            verbosity_level=cfg.verbosity_level,
        )
        t = time.perf_counter()
        emb.to_disk(
            slides,
            cfg.out,
            cfg.num_workers,
            shard=cfg.shard,
            retry_failed=cfg.retry_failed,
            dtype=cfg.dtype,
            compression=cfg.compression,
        )
        for name in cfg.encoders:
            print(f"{name}: {emb.timings.get(f'model:{name}', (0.0,))[0]:.1f} s model")
        print(f"total: {time.perf_counter() - t:.1f} s, {len(emb.failed)} failed")

    return run


def submit_command(args: Sequence[str], default: Slurm):
    def submit(
        target: tyro.conf.Positional[Path],
        opts: Annotated[Slurm, tyro.conf.arg(name="")] = default,
        cluster: str | None = None,
        dry_run: bool = False,
    ) -> None:
        """Run a Python script or a run config on SLURM, one GPU and shard per array task. Arguments after `--` go
        to the script. `--cluster` loads defaults: a built-in name like `helios`, or a YAML file. Without it,
        WSI_EMBED_CLUSTER, else ~/.config/wsi-embed/slurm.yaml if it exists. `--dry-run` prints the sbatch script."""
        if dry_run:
            print(sbatch_script(target, args, opts), end="")
            return
        job = submit_job(target, args, opts)
        kind, count = opts.gpu()
        print(f"submitted array job {job}: {count} task(s) on {kind or 'any'} GPUs, logs in {opts.log_dir}/")

    return submit


def status(out: tyro.conf.Positional[Path], slides: tuple[str, ...] = ()) -> None:
    """Done, failed and missing slides per encoder. Missing counts `--slides`, or every slide seen in `out`."""
    dirs = encoder_dirs(out)
    rows = {d: read_manifest(d) for d in dirs}
    known = set(read_slides(slides)) if slides else {w for r in rows.values() for w in r}
    print(f"{'encoder':24} {'done':>8} {'failed':>8} {'missing':>8}")
    for d in dirs:
        done = {w for w in known if h5_path(d, w).exists()}
        failed = {w for w, r in rows[d].items() if r.status == "failed" and w in known} - done
        print(f"{d.name:24} {len(done):8} {len(failed):8} {len(known - done - failed):8}")


def verify(out: tyro.conf.Positional[Path]) -> None:
    """Check that every done slide's h5 opens and has as many rows as its manifest says. Exits 1 on any mismatch."""
    bad = []
    for d in encoder_dirs(out):
        for w, r in sorted(read_manifest(d).items()):
            if r.status != "success":
                continue
            try:
                with h5py.File(h5_path(d, w), "r") as f:
                    n = {len(f["features"]), len(f["coords"])}
            except (OSError, KeyError) as e:
                bad.append(f"{d.name}/{w}: {e}")
                continue
            if n != {r.n_patches}:
                bad.append(f"{d.name}/{w}: manifest has {r.n_patches} patches, h5 has {sorted(n)} rows")
    print("\n".join(bad) or "ok")
    if bad:
        sys.exit(1)


def inspect(path: tyro.conf.Positional[Path]) -> None:
    """Print the datasets with shape and dtype, then the attrs, of one h5 file."""
    with h5py.File(path, "r") as f:
        f.visititems(lambda k, v: print(f"{k}: {v.shape} {v.dtype}") if isinstance(v, h5py.Dataset) else None)
        print(yaml.safe_dump({"attrs": h5_attrs(f)}, sort_keys=False), end="")


def list_encoders_command(verbose: bool = False) -> None:
    """Registered encoders. `--verbose` adds license, gated and the source of each spec field."""
    for name, test_only in list_encoders():
        print(name + (" (test only)" if test_only else ""))
        if verbose:
            spec = encoder_spec(name)
            info = (
                {"spec": "unknown until loaded"}
                if spec is None
                else {"license": spec.license, "gated": spec.gated, "sources": spec.sources}
            )
            print("  " + yaml.safe_dump(info, sort_keys=False).replace("\n", "\n  ").rstrip())


def download(names: tyro.conf.Positional[tuple[str, ...]]) -> None:
    """Fetch the pinned hub weights of encoders into the HF cache, for offline runs. Gated repos need HF_TOKEN."""
    for name in names:
        print(f"{name}: {download_weights(name)}")


def config_arg(argv: list[str], flag: str = "--config") -> Path | None:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return Path(argv[i + 1])
        if a.startswith(f"{flag}="):
            return Path(a.split("=", 1)[1])
    return None


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    path = config_arg(argv) if argv[:1] == ["run"] else None
    submit, script_args = argv[:1] == ["submit"], []
    if submit and "--" in argv:
        argv, script_args = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    cluster = config_arg(argv, "--cluster")
    try:
        commands = {
            "run": run_command(EmbedConfig.from_yaml(path.read_text()) if path else EmbedConfig()),
            "submit": submit_command(script_args, load_cluster(cluster) if submit else Slurm()),
            "status": status,
            "verify": verify,
            "inspect": inspect,
            "list-encoders": list_encoders_command,
            "download": download,
        }
        tyro.extras.subcommand_cli_from_dict(commands, prog="wsi-embed", args=argv)
    except (ValueError, FileNotFoundError, PermissionError) as e:
        sys.exit(f"wsi-embed: {e}")
    except subprocess.CalledProcessError as e:
        sys.exit(f"wsi-embed: {shlex.join(e.cmd)} exited with {e.returncode}")
