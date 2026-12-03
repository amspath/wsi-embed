"""`wsi-embed download` fetches pinned weights, and an offline `run` with missing weights fails before any slide."""

import os
import shutil
import subprocess
from dataclasses import replace

import pytest
from huggingface_hub import constants

from wsi_embed.cli import main
from wsi_embed.encoders import registry
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM


def cli(*args: str, **env: str) -> subprocess.CompletedProcess:
    exe = shutil.which("wsi-embed")
    assert exe
    env = os.environ | {"CUDA_VISIBLE_DEVICES": ""} | env
    p = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    return p


@pytest.fixture
def missing_preset(monkeypatch) -> str:
    registry._discover()
    monkeypatch.setattr(registry, "_factories", dict(registry._factories))
    monkeypatch.setattr(registry, "_specs", dict(registry._specs))
    spec = replace(VIT_TINY_RANDOM, name="missing-weights", hub_repo="wsi-embed/missing", hub_revision="0" * 40)
    registry.register_encoder(spec.name, spec=spec)(lambda: pytest.fail("loaded an encoder with missing weights"))
    return spec.name


def test_offline_run_fails_fast(missing_preset, monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    args = ["--slides", "no-such-slide.tif", "--encoders", "vit-tiny-random", missing_preset, "--out", str(tmp_path)]
    with pytest.raises(SystemExit) as e:
        main(["run", *args])
    assert f"wsi-embed download {missing_preset}" in str(e.value.code)
    assert not any(tmp_path.iterdir())


def test_download_needs_pinned_weights():
    with pytest.raises(SystemExit, match="'vit-tiny-random' has no pinned hub weights"):
        main(["download", "vit-tiny-random"])


def test_download_then_offline_run(tissue_slide, tmp_path):
    cli("download", "resnet50-tv")
    run = ["--slides", tissue_slide, "--encoders", "resnet50-tv", "--batch-size", "8", "--no-progress"]
    cli("run", *run, "--out", tmp_path, HF_HUB_OFFLINE="1")
    assert (tmp_path / "resnet50-tv" / "h5" / "tissue.h5").exists()
