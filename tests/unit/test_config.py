"""`EmbedConfig` YAML round-trip and the config hash."""

import subprocess
import sys
from dataclasses import fields, replace

import pytest
import torch

from wsi_embed.config import SPEC_IGNORED, EmbedConfig, config_hash, describe_pipeline, parse_shard
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM as SPEC
from wsi_embed.engine.embedder import default_pipeline

GOLDEN = "57d64e9b6e7dd2a2"


def patching(spec=SPEC, slides=("a.tif",), use_gpu=False):
    return describe_pipeline(default_pipeline(slides, spec, use_gpu=use_gpu))


def h(spec=SPEC, patch=None, precision="auto", dtype="float16"):
    return config_hash(spec, patching(spec) if patch is None else patch, precision, dtype)


def test_yaml_round_trip():
    cfg = EmbedConfig(
        slides=["data/*.svs", "b.svs"],
        encoders=["uni2-h", "virchow2"],
        out="feats",
        batch_size=128,
        batch_sizes={"uni2-h": 64},
        precision="bf16",
        compile=True,
        dtype="float32",
        compression="lzf",
        keep_meta=True,
        shard="1/4",
        retry_failed=True,
        num_workers=8,
        progress=False,
        profile=True,
        verbosity_level="INFO",
    )
    assert EmbedConfig.from_yaml(cfg.to_yaml()) == cfg
    assert EmbedConfig.from_yaml(EmbedConfig().to_yaml()) == EmbedConfig()


def test_golden_hash():
    assert h() == GOLDEN


def test_describe_pipeline_drops_paths_and_speed_knobs():
    desc = patching()
    assert [s["stage"] for s in desc] == [
        "WSIGrid",
        "TilePlanner",
        "PlanTissueFilter",
        "ReadWindowChunker",
        "RegionReadAndBatch",
    ]
    assert desc[1]["tile_size"] == 64 and desc[3]["max_window_size"] == 4992 and desc[4]["dtype"] == "uint8"
    assert not {"slides", "use_gpu", "batch_size"} & {k for s in desc for k in s}


FEATURE_CHANGES = {
    "name": {"name": "other"},
    "embed_dim": {"embed_dim": 191},
    "mpp": {"mpp": 0.25},
    "tile_size": {"tile_size": 128, "interpolation": "bilinear"},
    "input_size": {"input_size": 32, "interpolation": "bilinear"},
    "interpolation": {"interpolation": "bilinear"},
    "center_crop": {"center_crop": True},
    "mean": {"mean": (0.5, 0.5, 0.5)},
    "std": {"std": (0.5, 0.5, 0.5)},
    "autocast_dtype": {"autocast_dtype": torch.float16},
    "nested_dims": {"nested_dims": (96,)},
    "hub_repo": {"hub_repo": "org/x"},
    "hub_revision": {"hub_revision": "0" * 40},
    "preset_version": {"preset_version": 2},
}


def test_every_feature_field_changes_hash():
    assert set(FEATURE_CHANGES) == {f.name for f in fields(SPEC)} - set(SPEC_IGNORED)
    for change in FEATURE_CHANGES.values():
        assert h(replace(SPEC, **change), patching()) != GOLDEN, change


def test_other_feature_inputs_change_hash():
    tweaked = patching()
    tweaked[2]["range_threshold"] = 0.3
    assert h(patch=tweaked) != GOLDEN
    assert h(precision="bf16") != GOLDEN
    assert h(dtype="float32") != GOLDEN


@pytest.mark.parametrize("change", [{"license": "MIT"}, {"gated": True}, {"sources": {"mpp": "card"}}])
def test_ignored_spec_fields(change):
    assert h(replace(SPEC, **change)) == GOLDEN


def test_ignored_run_fields():
    assert h(patch=patching(slides=("x/y.svs", "z.svs"), use_gpu=True)) == GOLDEN


def test_hash_stable_in_subprocess():
    code = (
        "from wsi_embed.config import config_hash, describe_pipeline;"
        "from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM as s;"
        "from wsi_embed.engine.embedder import default_pipeline;"
        "print(config_hash(s, describe_pipeline(default_pipeline(['a.tif'], s, use_gpu=False)), 'auto', 'float16'))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == GOLDEN


ENV_SHARD = ("RANK", "WORLD_SIZE", "SLURM_PROCID", "SLURM_NTASKS", "SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT")


@pytest.mark.parametrize(
    "shard, env, want",
    [
        (None, {}, (0, 1)),
        ("2/4", {}, (2, 4)),
        ((1, 3), {}, (1, 3)),
        (None, {"RANK": "3", "WORLD_SIZE": "8"}, (3, 8)),
        (None, {"SLURM_ARRAY_TASK_ID": "2", "SLURM_ARRAY_TASK_COUNT": "4"}, (2, 4)),
        (None, {"SLURM_ARRAY_TASK_ID": "2", "SLURM_ARRAY_TASK_MAX": "3"}, (2, 4)),
        (None, {"SLURM_PROCID": "1", "SLURM_NTASKS": "4"}, (1, 4)),
        (
            None,
            {"SLURM_ARRAY_TASK_ID": "2", "SLURM_ARRAY_TASK_COUNT": "3", "SLURM_PROCID": "1", "SLURM_NTASKS": "2"},
            (5, 6),
        ),
        (None, {"RANK": "1", "WORLD_SIZE": "2", "SLURM_ARRAY_TASK_ID": "3", "SLURM_ARRAY_TASK_COUNT": "4"}, (1, 2)),
    ],
)
def test_parse_shard(shard, env, want, monkeypatch):
    for k in ENV_SHARD:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert parse_shard(shard) == want


@pytest.mark.parametrize("shard", ["4/4", "-1/2", "1", "a/b", (0, 0)])
def test_parse_shard_rejects_bad_values(shard):
    with pytest.raises(ValueError, match="shard"):
        parse_shard(shard)
