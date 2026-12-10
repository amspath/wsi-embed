"""Encoder registry: names, entry points, `hf-hub:` and `vit-tiny-random`."""

from dataclasses import replace

import httpx2
import pytest
import timm
import torch
from huggingface_hub.errors import GatedRepoError
from torch import nn

from wsi_embed import list_encoders, load_encoder, register_encoder, wrap
from wsi_embed.encoders import registry
from wsi_embed.encoders.presets.test_models import VIT_TINY_RANDOM


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    registry._discover()
    monkeypatch.setattr(registry, "_factories", dict(registry._factories))
    monkeypatch.setattr(registry, "_test_only", set(registry._test_only))
    monkeypatch.setattr(registry, "_specs", dict(registry._specs))
    monkeypatch.setattr(registry, "_hub_files", dict(registry._hub_files))


def test_duplicate_name_raises():
    register_encoder("dup")(load_encoder)
    with pytest.raises(ValueError, match="'dup' is already registered"):
        register_encoder("dup")(load_encoder)


def test_unknown_name_suggests_close_matches():
    with pytest.raises(ValueError, match="Did you mean vit-tiny-random"):
        load_encoder("vit-tiny-randm")


def test_entry_point_registers_and_loads(monkeypatch):
    spec = replace(VIT_TINY_RANDOM, name="plugin-enc", embed_dim=3)

    class FakeEP:
        name = "plugin-enc"

        def load(self):
            return lambda scale=1: wrap(nn.Identity(), replace(spec, mpp=0.5 * scale))

    monkeypatch.setattr(
        registry, "entry_points", lambda group: [FakeEP()] if group == registry.ENTRY_POINT_GROUP else []
    )
    monkeypatch.setattr(registry, "_discovered", False)
    monkeypatch.setattr(registry, "_factories", {})
    assert ("plugin-enc", False) in list_encoders()
    assert load_encoder("plugin-enc", scale=2).spec.mpp == 1.0


def test_hf_hub_needs_spec():
    with pytest.raises(ValueError, match="needs spec="):
        load_encoder("hf-hub:org/model")


def test_hf_hub_loads_timm_model_with_spec(monkeypatch):
    calls = []
    monkeypatch.setattr(timm, "create_model", lambda name, **kw: calls.append((name, kw)) or nn.Identity())
    spec = replace(VIT_TINY_RANDOM, name="hub-enc")
    enc = load_encoder("hf-hub:org/model", spec=spec, img_size=64)
    assert enc.spec == spec
    assert calls == [("hf-hub:org/model", {"pretrained": True, "num_classes": 0, "img_size": 64})]


def test_vit_tiny_random_is_test_only():
    assert ("vit-tiny-random", True) in list_encoders()


def test_registered_spec_needs_no_load():
    register_encoder("no-spec")(load_encoder)
    assert registry.encoder_spec("vit-tiny-random") == VIT_TINY_RANDOM
    assert registry.encoder_spec("no-spec") is None


def test_vit_tiny_random_is_deterministic():
    a, b = load_encoder("vit-tiny-random"), load_encoder("vit-tiny-random")
    x = torch.randint(0, 256, (3, 3, 64, 64), dtype=torch.uint8)
    with torch.no_grad():
        out = a(a.preprocess(x))
        assert out.shape == (3, 192)
        assert torch.equal(out, b(b.preprocess(x)))


def test_download_fetches_only_hub_files(monkeypatch):
    calls = []
    monkeypatch.setattr(registry, "snapshot_download", lambda repo, **kw: calls.append((repo, kw)) or "dir")
    spec = replace(VIT_TINY_RANDOM, name="pinned", hub_repo="org/model", hub_revision="0" * 40)
    register_encoder("pinned", spec=spec, hub_files=["config.json"])(load_encoder)
    register_encoder("whole", spec=replace(spec, name="whole"))(load_encoder)
    registry.download_weights("pinned")
    registry.download_weights("whole", local_only=True)
    assert [kw["allow_patterns"] for _, kw in calls] == [["config.json"], None]
    assert calls[1][1]["local_files_only"]


@pytest.mark.parametrize("status,hint", [(401, "hf auth login"), (403, "wait for approval")])
def test_gated_repo_says_how_to_get_access(monkeypatch, status, hint):
    def gated(repo, **kw):
        response = httpx2.Response(status, request=httpx2.Request("GET", f"https://huggingface.co/{repo}"))
        e = GatedRepoError("gated", response=response)
        e.repo_id = repo
        raise e

    monkeypatch.setattr(registry, "snapshot_download", gated)
    monkeypatch.setattr(timm, "create_model", lambda name, **kw: gated("org/model"))
    spec = replace(VIT_TINY_RANDOM, name="gated", hub_repo="org/model", hub_revision="0" * 40)
    register_encoder("gated", spec=spec)(load_encoder)
    for call in (lambda: registry.download_weights("gated"), lambda: load_encoder("hf-hub:org/model", spec=spec)):
        with pytest.raises(PermissionError, match="(?i)request access at https://huggingface.co/org/model") as info:
            call()
        assert hint in str(info.value)
