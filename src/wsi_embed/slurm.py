"""Submit a Python script or a run config to SLURM as a job array: one GPU and one shard per task, requeued on 75."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from os import PathLike
from pathlib import Path
from typing import Annotated, Any

import tyro
import yaml


@dataclass
class Slurm:
    gpus: int | str = 1
    """`[type:]count`, for example `4` or `2g.24gb:4`: an array of `count` tasks, each with one GPU of that type and
    every `count`-th slide. Without a type, the cluster config's `gpu_type`, else any GPU."""
    time: str = "04:00:00"
    """Time limit per task. A task that hits it writes what it has and is requeued."""
    partition: str | None = None
    account: str | None = None
    gres: str | None = None
    """GRES per task, overrides the type in `gpus`. Default `gpu:<type>:1`, or `gpu:1` without a type."""
    cpus: int | None = None
    """CPUs per task. Default: the cluster config's entry for the GPU type, else 8."""
    mem: str | None = None
    """Memory per task. Default: the cluster config's entry for the GPU type, else 32G."""
    job_name: str | None = None
    """Default: `wsi-embed-<script stem>`."""
    log_dir: Path = Path("slurm-logs")
    """Where the sbatch script and one log per task go."""
    sbatch: tuple[str, ...] = ()
    """Extra sbatch options, for example `qos=high constraint=a100`."""
    gpu_type: Annotated[str | None, tyro.conf.Suppress] = None
    """GPU type when `gpus` has none. Set in a cluster config."""
    types: Annotated[dict[str, dict[str, Any]], tyro.conf.Suppress] = field(default_factory=dict)
    """GPU type -> `{cpus, mem}` it comes with. Set in a cluster config. When set, the GPU type must be one of them."""

    def gpu(self) -> tuple[str | None, int]:
        """`(type, count)` from `gpus`."""
        kind, _, count = str(self.gpus).rpartition(":")
        if not count.isdigit() or int(count) < 1:
            raise ValueError(f"gpus must be [type:]count with count >= 1, like 4 or 2g.24gb:4, got {self.gpus!r}")
        kind = kind or self.gpu_type
        if kind and self.types and kind not in self.types:
            raise ValueError(f"unknown gpu type {kind!r}, the cluster config has {', '.join(self.types)}")
        return kind, int(count)

    def resources(self) -> dict[str, Any]:
        """`array`, `gres`, `cpus-per-task` and `mem` of the job."""
        kind, count = self.gpu()
        t = self.types.get(kind or "", {})
        return {
            "array": f"0-{count - 1}",
            "gres": self.gres or (f"gpu:{kind}:1" if kind else "gpu:1"),
            "cpus-per-task": self.cpus or t.get("cpus", 8),
            "mem": self.mem or t.get("mem", "32G"),
        }


CLUSTERS = Path(__file__).parent / "clusters"


def clusters() -> list[str]:
    """Names of the cluster configs that ship with wsi-embed."""
    return sorted(p.stem for p in CLUSTERS.glob("*.yaml"))


def cluster_file(cluster: str | PathLike[str] | None = None) -> Path | None:
    """The cluster config: a YAML path or a name from `clusters()`. None reads WSI_EMBED_CLUSTER, else
    ~/.config/wsi-embed/slurm.yaml if it exists, else returns None."""
    if cluster is None:
        if cluster := os.environ.get("WSI_EMBED_CLUSTER"):
            return cluster_file(cluster)
        user = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "wsi-embed" / "slurm.yaml"
        return user if user.is_file() else None
    for path in (Path(cluster), CLUSTERS / f"{cluster}.yaml"):
        if path.is_file():
            return path
    raise ValueError(f"no cluster config {str(cluster)!r}: give a YAML file or one of {', '.join(clusters())}")


def load_cluster(cluster: str | PathLike[str] | None = None) -> Slurm:
    """`Slurm` options from the cluster config `cluster_file(cluster)`, a YAML with any `Slurm` field."""
    if (path := cluster_file(cluster)) is None:
        return Slurm()
    data = yaml.safe_load(path.read_text()) or {}
    if unknown := set(data) - {f.name for f in fields(Slurm)}:
        raise ValueError(f"unknown keys in cluster config {path}: {', '.join(sorted(unknown))}")
    opts = Slurm(**data)
    opts.log_dir, opts.sbatch = Path(opts.log_dir), tuple(opts.sbatch)
    return opts


def command(target: str | PathLike[str], args: Sequence[str] = ()) -> list[str]:
    """What each task runs: the Python script `target`, or `wsi-embed run --config target` for a YAML file."""
    target = Path(target).resolve()
    if target.suffix in (".yaml", ".yml"):
        return [sys.executable, "-m", "wsi_embed", "run", "--config", str(target), *args]
    return [sys.executable, str(target), *args]


def job_name(target: str | PathLike[str], opts: Slurm) -> str:
    return opts.job_name or f"wsi-embed-{Path(target).stem}"


def sbatch_script(target: str | PathLike[str], args: Sequence[str] = (), opts: Slurm = Slurm()) -> str:
    """The sbatch script that runs `command(target, args)` as an array of one task per GPU in `opts.gpus`."""
    options = {
        "job-name": job_name(target, opts),
        **opts.resources(),
        "time": opts.time,
        "partition": opts.partition,
        "account": opts.account,
        "chdir": Path.cwd(),
        "output": opts.log_dir.resolve() / "%x-%A_%a.log",
        "open-mode": "append",
        "signal": "TERM@120",
    }
    lines = [f"--{k}={v}" for k, v in options.items() if v is not None] + ["--requeue"]
    lines += ["--" + o.lstrip("-") for o in opts.sbatch]
    return "\n".join(
        ["#!/bin/bash", *(f"#SBATCH {x}" for x in lines)]
        + [
            "",
            "export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}",
            'echo "task $SLURM_ARRAY_TASK_ID of job $SLURM_JOB_ID on $(hostname), restart ${SLURM_RESTART_COUNT:-0}"',
            f"srun {shlex.join(command(target, args))}",
            "code=$?",
            '[ "$code" -eq 75 ] && scontrol requeue "$SLURM_JOB_ID"',
            'exit "$code"',
            "",
        ]
    )


def submit(target: str | PathLike[str], args: Sequence[str] = (), opts: Slurm = Slurm()) -> str:
    """Write the sbatch script to `opts.log_dir` and submit it. Returns the array's job id.

    Each task runs `target` with `args`. `Embedder.to_disk` in it picks the task's shard from the environment.
    On SIGTERM, 120 s before the time limit, the task writes what it has, exits 75 and is requeued.
    """
    if not Path(target).is_file():
        raise FileNotFoundError(f"no such script or config: {target}")
    opts.log_dir.mkdir(parents=True, exist_ok=True)
    path = opts.log_dir / f"{job_name(target, opts)}.sbatch"
    path.write_text(sbatch_script(target, args, opts))
    out = subprocess.run(["sbatch", "--parsable", str(path)], check=True, stdout=subprocess.PIPE, text=True).stdout
    return out.strip().split(";")[0]
