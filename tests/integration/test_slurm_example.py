"""`examples/slurm_array.sh` with stub `srun` and `scontrol`: the array task picks its shard and requeues on 75."""

import os
import subprocess
import sys
from pathlib import Path

import yaml

SCRIPT = Path(__file__).parents[2] / "examples" / "slurm_array.sh"
ENC = "vit-tiny-random"


def array_task(tmp_path: Path, config: Path, srun: str) -> tuple[subprocess.CompletedProcess, Path]:
    """Run the script as task 1 of 2 of job 42. `srun` is the stub's body. Returns the run and the scontrol log."""
    (bin_ := tmp_path / "bin").mkdir(exist_ok=True)
    log = tmp_path / "scontrol.log"
    for name, body in [("srun", srun), ("scontrol", f'echo "$@" >> {log}')]:
        (stub := bin_ / name).write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    env = os.environ | {
        "PATH": f"{bin_}:{Path(sys.executable).parent}:{os.environ['PATH']}",
        "SLURM_ARRAY_TASK_ID": "1",
        "SLURM_ARRAY_TASK_COUNT": "2",
        "SLURM_JOB_ID": "42",
        "CUDA_VISIBLE_DEVICES": "",
    }
    return subprocess.run(["bash", SCRIPT, config], env=env, capture_output=True, text=True), log


def test_syntax():
    assert subprocess.run(["bash", "-n", SCRIPT]).returncode == 0


def test_task_runs_its_shard(cohort, tmp_path):
    cfg = {"slides": cohort, "encoders": [ENC], "out": str(tmp_path / "out"), "batch_size": 13, "progress": False}
    (config := tmp_path / "embed.yaml").write_text(yaml.safe_dump(cfg))
    run, log = array_task(tmp_path, config, 'exec "$@"')
    assert run.returncode == 0, run.stderr
    rows = (tmp_path / "out" / ENC / "manifest.1.jsonl").read_text().splitlines()
    assert len(rows) == len(sorted(cohort)[1::2])
    assert not (tmp_path / "out" / ENC / "manifest.0.jsonl").exists() and not log.exists()


def test_exit_75_requeues(tmp_path):
    run, log = array_task(tmp_path, tmp_path / "embed.yaml", "exit 75")
    assert run.returncode == 75
    assert log.read_text().split() == ["requeue", "42"]
