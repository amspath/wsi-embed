"""Encoder registry: register, list and load encoders by name, from presets, entry points or the timm hub."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from difflib import get_close_matches
from importlib.metadata import entry_points
from typing import Any, NamedTuple

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError
from torch import nn

from wsi_embed.encoders.spec import Encoder, EncoderSpec, wrap

ENTRY_POINT_GROUP = "wsi_embed.encoders"
HF_HUB = "hf-hub:"
LOGIN = "Make a read token at https://huggingface.co/settings/tokens and run `hf auth login` (or set HF_TOKEN)."


class EncoderEntry(NamedTuple):
    name: str
    test_only: bool


_factories: dict[str, Callable[..., Encoder]] = {}
_test_only: set[str] = set()
_specs: dict[str, EncoderSpec] = {}
_hub_files: dict[str, list[str]] = {}
_discovered = False


def register_encoder(
    name: str, *, test_only: bool = False, spec: EncoderSpec | None = None, hub_files: list[str] | None = None
) -> Callable[[Callable[..., Encoder]], Callable[..., Encoder]]:
    """Register `factory` under `name`. Give `spec` so `encoder_spec` can show it without loading weights.

    `hub_files` limits `download_weights` to these files of `spec.hub_repo`. None means the whole repo.
    """

    def deco(factory: Callable[..., Encoder]) -> Callable[..., Encoder]:
        if name in _factories:
            raise ValueError(f"encoder {name!r} is already registered")
        _factories[name] = factory
        if test_only:
            _test_only.add(name)
        if spec is not None:
            _specs[name] = spec
        if hub_files is not None:
            _hub_files[name] = hub_files
        return factory

    return deco


def _discover() -> None:
    global _discovered
    if _discovered:
        return
    _discovered = True
    import wsi_embed.encoders.presets  # noqa: F401

    for ep in entry_points(group=ENTRY_POINT_GROUP):
        register_encoder(ep.name)(lambda ep=ep, **kw: ep.load()(**kw))


def list_encoders() -> list[EncoderEntry]:
    _discover()
    return [EncoderEntry(n, n in _test_only) for n in sorted(_factories)]


def encoder_spec(name: str) -> EncoderSpec | None:
    """The spec registered with `name`, or None if it is only known after loading."""
    _discover()
    return _specs.get(name)


@contextmanager
def _gated_help():
    """Turn a GatedRepoError into a PermissionError that says how to get access."""
    try:
        yield
    except GatedRepoError as e:
        url = f"https://huggingface.co/{e.repo_id}" if e.repo_id else "the model page on huggingface.co"
        login = e.response is not None and e.response.status_code == 401
        ask = f"Request access at {url}"
        steps = f"{LOGIN} {ask} with that account" if login else f"{ask} and wait for approval"
        why = "you are not logged in to Hugging Face" if login else "your Hugging Face account has no access yet"
        raise PermissionError(f"{e.repo_id or 'This model'} is gated and {why}. {steps}. Then try again.") from e


@_gated_help()
def load_encoder(name: str, **overrides: Any) -> Encoder:
    if name.startswith(HF_HUB):
        return _hf_hub(name, **overrides)
    _discover()
    if name not in _factories:
        close = get_close_matches(name, list(_factories), n=3)
        hint = f" Did you mean {', '.join(close)}?" if close else ""
        raise ValueError(f"unknown encoder {name!r}.{hint} Known: {', '.join(sorted(_factories))}")
    return _factories[name](**overrides)


def _hf_hub(name: str, spec: EncoderSpec | None = None, **kwargs: Any) -> Encoder:
    if spec is None:
        raise ValueError(f"{name!r} needs spec=EncoderSpec(...): a hub model has no known preprocessing or mpp")
    import timm

    return wrap(timm.create_model(name, pretrained=True, num_classes=0, **kwargs), spec)


def timm_hub(spec: EncoderSpec, **kwargs: Any) -> nn.Module:
    """The timm model at `spec.hub_repo`, pinned to `spec.hub_revision`, with pretrained weights."""
    import timm

    return timm.create_model(f"{HF_HUB}{spec.hub_repo}@{spec.hub_revision}", pretrained=True, **kwargs)


@_gated_help()
def download_weights(name: str, local_only: bool = False) -> str:
    """Fetch the pinned hub snapshot of `name` into the HF cache and return its dir.

    With `local_only`, raises LocalEntryNotFoundError if it is not cached. Raises ValueError if `name` has no pinned
    hub weights, and PermissionError with the access steps if the repo is gated for this account.
    """
    spec = encoder_spec(name)
    if spec is None or spec.hub_repo is None:
        raise ValueError(f"encoder {name!r} has no pinned hub weights to download")
    return snapshot_download(
        spec.hub_repo, revision=spec.hub_revision, allow_patterns=_hub_files.get(name), local_files_only=local_only
    )


def missing_weights(names: list[str]) -> list[str]:
    """The names with pinned hub weights that are not in the HF cache."""
    missing = []
    for name in names:
        if (spec := encoder_spec(name)) and spec.hub_repo:
            try:
                download_weights(name, local_only=True)
            except LocalEntryNotFoundError:
                missing.append(name)
    return missing
