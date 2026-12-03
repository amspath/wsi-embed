"""The `wsi-embed` CLI in a subprocess: run with a config or flags, duplicate ids, status, verify, inspect, list."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import h5py
import pytest
import yaml

ENC = "vit-tiny-random"
FLAGS = ["--encoders", ENC, "--batch-size", "13", "--dtype", "float32", "--num-workers", "2", "--no-progress"]


def cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = shutil.which("wsi-embed")
    assert exe
    env = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, env=env)
    assert not check or p.returncode == 0, p.stderr
    return p


@pytest.fixture(scope="module")
def out(cohort, corrupt_slide, tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("cli") / "features"
    cli("run", "--slides", *cohort[:3], corrupt_slide, "--out", d, *FLAGS)
    return d


def test_config_file_and_flags_give_same_config(out, cohort, corrupt_slide, tmp_path):
    cfg = tmp_path / "embed.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "slides": [*cohort[:3], corrupt_slide],
                "encoders": [ENC],
                "out": str(tmp_path / "f"),
                "batch_size": 13,
                "dtype": "float32",
                "num_workers": 2,
                "progress": False,
            }
        )
    )
    p = cli("run", "--config", cfg)
    assert f"{ENC}: " in p.stdout and "1 failed" in p.stdout
    assert (tmp_path / "f" / ENC / "config.yaml").read_text() == (out / ENC / "config.yaml").read_text()


def test_csv_ids_and_duplicates(tissue_slide, quadrant_slide, tmp_path):
    good = tmp_path / "good.csv"
    good.write_text(f"slide_id,path\ncase-1,{tissue_slide}\n")
    cli("run", "--slides", good, "--out", tmp_path / "f", *FLAGS)
    assert (tmp_path / "f" / ENC / "h5" / "case-1.h5").exists()

    dup = tmp_path / "dup.csv"
    dup.write_text(f"slide_id,path\na,{tissue_slide}\na,{quadrant_slide}\n")
    p = cli("run", "--slides", dup, *FLAGS, check=False)
    assert p.returncode != 0 and tissue_slide in p.stderr and quadrant_slide in p.stderr


def test_status_counts(out, cohort, corrupt_slide, tmp_path):
    row = lambda p: p.stdout.splitlines()[1].split()
    assert row(cli("status", out)) == [ENC, "3", "1", "0"]
    assert row(cli("status", out, "--slides", *cohort, corrupt_slide)) == [ENC, "3", "1", "2"]


def test_verify(out, tmp_path):
    assert cli("verify", out).stdout.strip() == "ok"

    bad = tmp_path / "bad"
    shutil.copytree(out, bad)
    h5 = sorted((bad / ENC / "h5").glob("*.h5"))
    h5[0].write_bytes(h5[0].read_bytes()[:1000])
    manifest = bad / ENC / "manifest.0.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for r in rows:
        r["n_patches"] += r["wsi_id"] == h5[1].stem
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))

    p = cli("verify", bad, check=False)
    assert p.returncode == 1
    assert h5[0].stem in p.stdout and f"{h5[1].stem}: manifest has" in p.stdout and h5[2].stem not in p.stdout


def test_inspect(out):
    h5 = next((out / ENC / "h5").glob("*.h5"))
    with h5py.File(h5) as f:
        n = len(f["coords"])
    p = cli("inspect", h5).stdout
    assert f"features: ({n}, 192) float32" in p and f"coords: ({n}, 2) int32" in p
    attrs = yaml.safe_load(p[p.index("attrs:") :])["attrs"]
    assert attrs["encoder"] == ENC and attrs["spec"]["embed_dim"] == 192


def test_list_encoders_verbose():
    p = cli("list-encoders", "--verbose").stdout
    blocks = dict(re.findall(r"^(\S.*)\n((?:  .*\n)*)", p, re.M))
    info = {name: yaml.safe_load(dedent(b)) for name, b in blocks.items()}
    tiny, resnet = info[f"{ENC} (test only)"], info["resnet50-tv"]
    assert tiny["license"] == "Apache-2.0" and tiny["gated"] is False and tiny["sources"]["mpp"] == "wsi-embed"
    assert resnet["license"] == "BSD-3-Clause" and resnet["sources"]["embed_dim"] == "trident"
