"""The package layout and public names from plan.md."""

import importlib

import pytest

import wsi_embed

MODULES = [
    "encoders.spec",
    "encoders.registry",
    "encoders.preprocess",
    *(f"encoders.presets.{p}" for p in ("uni", "virchow", "hoptimus", "conch", "pathryoshka", "resnet")),
    "engine.embedder",
    "engine.sink",
    "engine.batcher",
    "engine.runtime",
    "engine.signals",
    "io._h5",
    "io.manifest",
    "io.writer",
    "io.dataset",
    "config",
    "cli",
    "slurm",
]


def test_public_names():
    plan = {"Embedder", "load_encoder", "register_encoder", "wrap", "EncoderSpec", "SlideEmbedding", "FeatureDataset"}
    assert plan <= set(wsi_embed.__all__) and all(hasattr(wsi_embed, n) for n in wsi_embed.__all__)


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(f"wsi_embed.{module}")
