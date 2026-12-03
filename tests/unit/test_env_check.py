"""`scripts/env_check.py` output and its `--require` exit codes."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("env_check", Path(__file__).parents[2] / "scripts" / "env_check.py")
assert spec and spec.loader
env_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(env_check)


@pytest.fixture
def probes(monkeypatch):
    def set_(gpu: bool, hf: bool):
        monkeypatch.setattr(env_check, "gpus", lambda: ["Fake GPU (8.0 GiB)"] if gpu else [])
        monkeypatch.setattr(env_check, "hf_token", lambda: hf)
        monkeypatch.setattr(env_check, "repo_status", lambda repo: "unknown")

    return set_


@pytest.mark.parametrize(
    "gpu,hf,require,code",
    [
        (False, False, None, 0),
        (False, False, "gpu", 1),
        (True, False, "gpu", 0),
        (True, False, "gpu,hf", 1),
        (False, True, "hf", 0),
        (True, True, "gpu,hf", 0),
    ],
)
def test_require(probes, capsys, gpu, hf, require, code):
    probes(gpu, hf)
    assert env_check.main(["--require", require] if require else []) == code
    out = capsys.readouterr().out
    assert f"cuda: {'yes' if gpu else 'no'}" in out
    assert "hub MahmoodLab/UNI2-h: unknown" in out


def test_unknown_require_item(probes):
    with pytest.raises(SystemExit) as e:
        env_check.main(["--require", "tpu"])
    assert e.value.code == 2


def test_token_value_never_printed(probes, monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    probes(False, True)
    env_check.main([])
    out = capsys.readouterr().out
    assert "HF_TOKEN present: yes" in out and "hf_secret_value" not in out


def test_crashing_gpu_probe(probes, monkeypatch, capsys):
    probes(False, True)

    def crash():
        raise RuntimeError("gpu probe exited -11")

    monkeypatch.setattr(env_check, "gpus", crash)
    assert env_check.main([]) == 0
    assert env_check.main(["--require", "gpu"]) == 1
    assert "cuda: error (gpu probe exited -11)" in capsys.readouterr().out
