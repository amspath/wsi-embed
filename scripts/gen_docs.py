"""Write the presets table in docs/presets.md from the registry. With --check, exit 1 if the committed table differs."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from wsi_embed.encoders.registry import encoder_spec, list_encoders
from wsi_embed.encoders.spec import IMAGENET, EncoderSpec

PAGE = Path(__file__).parent.parent / "docs" / "presets.md"
BLOCK = re.compile(r"(<!-- presets:start -->\n).*?(<!-- presets:end -->)", re.S)
HEADER = (
    "| Preset | Read | Model input | Mean / std | Output | Autocast | License | Gated | Weights |",
    "|---|---|---|---|---|---|---|---|---|",
)


def row(s: EncoderSpec) -> str:
    norm = "ImageNet" if (s.mean, s.std) == IMAGENET else f"{s.mean} / {s.std}"
    crop = ", center crop" if s.center_crop else ""
    nested = f", nested {'/'.join(map(str, s.nested_dims))}" if s.nested_dims else ""
    dtype = str(s.autocast_dtype).removeprefix("torch.") if s.autocast_dtype else "none"
    rev = s.hub_revision or "main"
    hub = f"[`{s.hub_repo}`](https://huggingface.co/{s.hub_repo}/tree/{rev}) `{rev[:7]}`" if s.hub_repo else ""
    cells = (f"`{s.name}`", f"{s.tile_size} px @ {s.mpp} mpp", f"{s.input_size}, {s.interpolation}{crop}", norm)
    cells += (f"{s.embed_dim}{nested}", dtype, s.license, "yes" if s.gated else "no", hub)
    return "| " + " | ".join(cells) + " |"


def table() -> str:
    specs = [encoder_spec(e.name) for e in list_encoders() if not e.test_only]
    return "\n".join([*HEADER, *(row(s) for s in specs if s)]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    text = PAGE.read_text()
    new, n = BLOCK.subn(lambda m: m[1] + table() + m[2], text)
    if n != 1:
        sys.exit(f"{PAGE} needs one presets:start / presets:end block, found {n}")
    if not parser.parse_args().check:
        PAGE.write_text(new)
    elif new != text:
        sys.exit(f"{PAGE} is out of date with the registry. Run: uv run python scripts/gen_docs.py")


if __name__ == "__main__":
    main()
