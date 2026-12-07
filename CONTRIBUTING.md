# Contributing

## Set up

wsi-embed uses [uv](https://docs.astral.sh/uv/). Clone the repo, then:

```bash
uv sync --extra dev --extra gpu
```

Leave out `--extra gpu` on a machine without CUDA. `uv run python scripts/env_check.py` prints what the environment has: Python, torch, CUDA, cupy and access to each gated hub repo.

## Check your change

```bash
./scripts/check.sh
```

This runs, in order, and stops at the first error: `ruff check`, `ruff format --check`, `ty check`, the presets table check, `mkdocs build --strict`, the unit tests and the integration tests. CI runs the same script on Python 3.11 and 3.14. A change is done when it passes.

Tests that need more than a CPU are behind markers, and the default `pytest` run leaves most of them out:

| Marker | Needs | In `check.sh` | Run with |
|---|---|---|---|
| `gpu` | CUDA and cupy | yes, if a GPU is found | `uv run pytest tests/integration -m gpu` |
| `gated` | gated weights and an `HF_TOKEN` with access | no | `uv run pytest tests/parity -m "gated and gpu"` |
| `slow` | over 30 s | no | `uv run pytest tests/integration -m "slow"` |
| `benchmark` | a GPU, for throughput runs | no | `uv run pytest tests/benchmarks -m "benchmark and gpu"` |
| `multigpu` | 2 or more GPUs | no | `uv run pytest tests/benchmarks -m "benchmark and multigpu"` |

Run the parity tests of a preset whenever you touch its spec, its loader or `preprocess`.

## Code style

- Format and lint with ruff, line length 120. Type check with ty.
- Short, plain code. No comments except contract comments: docstrings that say what a function takes, returns or raises.
- Match the style of the file you edit.
- Tests come first where practical. Never weaken, skip or delete a test to make it pass.

## Common changes

**A new preset.** Add a module in `src/wsi_embed/encoders/presets/` with an `EncoderSpec`, a `sources` entry per field, a pinned `hub_revision` and `@register_encoder(name, spec=...)`. Add a parity test in `tests/parity/` against the model card's own transform and forward, with min cosine >= 0.999 on real tiles. Then regenerate the presets table:

```bash
uv run python scripts/gen_docs.py
```

**A change to a preset.** Moving a hub pin or changing preprocessing bumps `preset_version` and needs a CHANGELOG entry.

**The on-disk format.** It is frozen, see [docs/format.md](https://github.com/amspath/wsi-embed/blob/main/docs/format.md). A change needs a new golden dir (`uv run python tests/make_golden.py`), a deviation entry in steps.md and a CHANGELOG entry.

**Docs.** Pages are in `docs/`. Preview them with `uv run mkdocs serve`. Link to files outside `docs/` by their GitHub URL, since `mkdocs build --strict` rejects relative links that leave `docs/`.

**Examples.** Scripts in `examples/` must run on the CPU with their defaults. `tests/integration/test_examples.py` runs each one.

## Workflow

The build order is in [steps.md](https://github.com/amspath/wsi-embed/blob/main/steps.md) and the design in [plan.md](https://github.com/amspath/wsi-embed/blob/main/plan.md). Each step is one branch (`step/<id>-<slug>`) and one pull request. When a step cannot be done as written, add a row to the deviations log at the bottom of steps.md. Add a line to the `Unreleased` section of CHANGELOG.md for any change a user would notice.
