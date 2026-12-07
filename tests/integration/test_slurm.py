"""`wsi-embed submit` with stub `sbatch`, `srun` and `scontrol`: each array task runs its shard and requeues on 75."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from wsi_embed.cli import main
from wsi_embed.slurm import Slurm, command, sbatch_script

EXAMPLE = Path(__file__).parents[2] / "examples" / "slurm_script.py"
ENC = "vit-tiny-random"


def stubs(tmp_path: Path, **bodies: str) -> dict[str, str]:
    """Env with a PATH that finds a stub script per name in `bodies`, and no RANK or WORLD_SIZE."""
    (bin_ := tmp_path / "bin").mkdir(exist_ok=True)
    for name, body in bodies.items():
        (stub := bin_ / name).write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE")}
    return env | {"PATH": f"{bin_}:{env['PATH']}", "CUDA_VISIBLE_DEVICES": ""}


def array_task(tmp_path: Path, args: list[str], srun: str) -> tuple[subprocess.CompletedProcess, Path]:
    """Run the example's sbatch script as task 1 of 2 of job 42. Returns the run and the scontrol log."""
    log = tmp_path / "scontrol.log"
    env = stubs(tmp_path, srun=srun, scontrol=f'echo "$@" >> {log}')
    env |= {"SLURM_ARRAY_TASK_ID": "1", "SLURM_ARRAY_TASK_COUNT": "2", "SLURM_JOB_ID": "42"}
    (script := tmp_path / "job.sbatch").write_text(sbatch_script(EXAMPLE, args, Slurm(gpus=2)))
    return subprocess.run(["bash", script], env=env, capture_output=True, text=True), log


def test_script(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opts = Slurm(gpus=4, partition="gpu", sbatch=("qos=high", "--constraint=a100"))
    text = sbatch_script("run.yaml", ["--retry-failed"], opts)
    for line in ("--array=0-3", "--partition=gpu", "--requeue", "--signal=TERM@120", "--qos=high", "--constraint=a100"):
        assert f"#SBATCH {line}\n" in text
    assert "--account" not in text
    assert f"srun {sys.executable} -m wsi_embed run --config {tmp_path / 'run.yaml'} --retry-failed\n" in text
    assert command("x.py", ["-a"]) == [sys.executable, str(tmp_path / "x.py"), "-a"]
    (tmp_path / "s.sh").write_text(text)
    assert subprocess.run(["bash", "-n", "s.sh"]).returncode == 0


def test_task_runs_its_shard(cohort, tmp_path):
    run, log = array_task(tmp_path, ["--device", "cpu", "--workdir", str(tmp_path), "--slides", *cohort], 'exec "$@"')
    assert run.returncode == 0, run.stderr
    out = tmp_path / "features" / ENC
    assert len((out / "manifest.1.jsonl").read_text().splitlines()) == len(sorted(cohort)[1::2])
    assert not (out / "manifest.0.jsonl").exists() and not log.exists()


def test_exit_75_requeues(tmp_path):
    run, log = array_task(tmp_path, [], "exit 75")
    assert run.returncode == 75
    assert log.read_text().split() == ["requeue", "42"]


def test_submit(tmp_path, monkeypatch, capsys):
    log = tmp_path / "sbatch.log"
    env = stubs(tmp_path, sbatch=f'echo "$@" > {log}; echo "123;cluster"')
    monkeypatch.setenv("PATH", env["PATH"])
    monkeypatch.chdir(tmp_path)
    main(["submit", str(EXAMPLE), "--gpus", "3", "--log-dir", "logs", "--", "--slides", "a b.svs"])
    assert capsys.readouterr().out == "submitted array job 123: 3 task(s) on any GPUs, logs in logs/\n"
    script = tmp_path / "logs" / "wsi-embed-slurm_script.sbatch"
    assert log.read_text().split() == ["--parsable", str(Path("logs") / script.name)]
    assert "--array=0-2" in script.read_text() and "--slides 'a b.svs'" in script.read_text()
    main(["submit", str(EXAMPLE), "--dry-run"])
    assert capsys.readouterr().out.startswith("#!/bin/bash\n")
    with pytest.raises(SystemExit, match="no such script"):
        main(["submit", "missing.py"])


HELIOS = Path(__file__).parents[2] / "src" / "wsi_embed" / "clusters" / "helios.yaml"


@pytest.fixture(autouse=True)
def no_user_cluster(tmp_path, monkeypatch):
    monkeypatch.delenv("WSI_EMBED_CLUSTER", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


@pytest.mark.parametrize(
    "flags, want",
    [
        (["--gpus", "2g.24gb:1"], ("0-0", "gpu:2g.24gb:1", 8, "52G")),
        (["--gpus", "h100:4"], ("0-3", "gpu:h100:1", 32, "188G")),
        (["--gpus", "1g.12gb:2", "--mem", "40G"], ("0-1", "gpu:1g.12gb:1", 4, "40G")),
        (["--gpus", "2g.24gb:3", "--gres", "gpu:2"], ("0-2", "gpu:2", 8, "52G")),
    ],
)
def test_helios(flags, want, capsys):
    main(["submit", str(EXAMPLE), "--cluster", "helios", *flags, "--dry-run"])
    text = capsys.readouterr().out
    array, gres, cpus, mem = want
    for line in (f"--array={array}", f"--gres={gres}", f"--cpus-per-task={cpus}", f"--mem={mem}", "--partition=gpu"):
        assert f"#SBATCH {line}\n" in text
    assert "--time" not in text


def test_cluster_errors(tmp_path):
    with pytest.raises(SystemExit, match=r"unknown gpu type '3g.40gb'. The cluster config has 1g.12gb, 2g.24gb"):
        main(["submit", str(EXAMPLE), "--cluster", "helios", "--gpus", "3g.40gb:2", "--dry-run"])
    with pytest.raises(SystemExit, match="--gpus needs a type, like 1g.12gb:4"):
        main(["submit", str(EXAMPLE), "--cluster", "helios", "--gpus", "4", "--dry-run"])
    for bad in ("0", "h100", "h100:0", "h100:x"):
        with pytest.raises(SystemExit, match="gpus must be"):
            main(["submit", str(EXAMPLE), "--gpus", bad, "--dry-run"])
    with pytest.raises(SystemExit, match="no cluster config 'nope': give a YAML file or one of helios"):
        main(["submit", str(EXAMPLE), "--cluster", "nope", "--dry-run"])
    (bad := tmp_path / "bad.yaml").write_text("partition: gpu\ngpu_type: h100\n")
    with pytest.raises(SystemExit, match="unknown keys in cluster config .*: gpu_type"):
        main(["submit", str(EXAMPLE), "--cluster", str(bad), "--dry-run"])


def test_default_cluster(tmp_path, monkeypatch, capsys):
    main(["submit", str(EXAMPLE), "--gpus", "2", "--time", "1:00:00", "--dry-run"])
    out = capsys.readouterr().out
    assert "#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=8\n#SBATCH --mem=32G\n#SBATCH --time=1:00:00\n" in out
    (user := tmp_path / "config" / "wsi-embed" / "slurm.yaml").parent.mkdir(parents=True)
    user.write_text("partition: mine\n")
    main(["submit", str(EXAMPLE), "--dry-run"])
    assert "#SBATCH --partition=mine\n" in capsys.readouterr().out
    monkeypatch.setenv("WSI_EMBED_CLUSTER", "helios")
    main(["submit", str(EXAMPLE), "--gpus", "h100:1", "--dry-run"])
    assert "#SBATCH --partition=gpu\n" in capsys.readouterr().out
