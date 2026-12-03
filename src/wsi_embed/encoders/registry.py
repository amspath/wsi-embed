"""Encoder registry: register, list and load encoders by name, from presets, entry points or the timm hub."""

from __future__ import annotations

from collections.abc import Callable
from difflib import get_close_matches
from importlib.metadata import entry_points
from typing import Any, NamedTuple

from wsi_embed.encoders.spec import Encoder, EncoderSpec, wrap

ENTRY_POINT_GROUP = "wsi_embed.encoders"
HF_HUB = "hf-hub:"


class EncoderEntry(NamedTuple):
    name: str
    test_only: bool


_factories: dict[str, Callable[..., Encoder]] = {}
_test_only: set[str] = set()
_specs: dict[str, EncoderSpec] = {}
_discovered = False


def register_encoder(
    name: str, *, test_only: bool = False, spec: EncoderSpec | None = None
) -> Callable[[Callable[..., Encoder]], Callable[..., Encoder]]:
    """Register `factory` under `name`. Give `spec` so `encoder_spec` can show it without loading weights."""

    def deco(factory: Callable[..., Encoder]) -> Callable[..., Encoder]:
        if name in _factories:
            raise ValueError(f"encoder {name!r} is already registered")
        _factories[name] = factory
        if test_only:
            _test_only.add(name)
        if spec is not None:
            _specs[name] = spec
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
