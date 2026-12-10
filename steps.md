# wsi-embed build steps

This file turns [plan.md](plan.md) into steps. Each step fits one agent session and one PR. Each step says what to build, which files it touches, and how to prove it works with commands an agent can run.

plan.md is the source of truth for design. This file is the source of truth for order and checks.

## How an agent works a step

1. Pick the first step in the status table with status `todo` whose dependencies are all `done`.
2. Read plan.md and the step. Read the code the step builds on.
3. Create branch `step/<id>-<slug>` from `main`.
4. Write the tests under **Check** first where practical. Then build.
5. Run the step's checks and `scripts/check.sh`. All must pass. Never weaken, skip, xfail or delete a check to make it pass.
6. Set the step's status to `done` in the status table, in the same branch.
7. Commit as `<id>: <title>`. Run `git push origin HEAD`, then `gh pr create --head <branch>`. Paste the check output into the PR body.
8. After merge, run `scripts/check.sh` on `main` once more.

If a step cannot be done as written:

- Do not invent a new design. Use the fallback the plan or the step gives.
- Add a row to the deviations log at the bottom: step, what failed, what was tried, what was done instead.
- If there is no fallback, set the status to `blocked: <reason>` and move to another unblocked step.

If a step hits a human gate, set the status to `blocked: G<n>` and move on.

## Global definition of done

`scripts/check.sh` is created in M0.1. It runs, in order, and fails on the first error:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run python scripts/gen_docs.py --check
uv run mkdocs build --strict
uv run pytest tests/unit
uv run pytest tests/integration
```

## Test markers

Registered in `pyproject.toml` with `--strict-markers`.

| Marker | Meaning | Runs in `check.sh` |
|---|---|---|
| `gpu` | needs CUDA and cupy | yes, if a GPU is found |
| `gated` | needs gated HF weights and an `HF_TOKEN` with access | no, run per preset step |
| `slow` | over 30 s | no, run per step |
| `benchmark` | throughput runs | no |
| `multigpu` | needs 2 or more GPUs | no |

## Human gates

Things an agent cannot do alone. Each has a check the agent runs to see if it is cleared.

| Gate | Needed by | Human action | Agent check |
|---|---|---|---|
| G1 gated weights | M3.2 to M3.6 | Accept the license on Hugging Face for each gated repo, with the account whose token the agent uses | `uv run python scripts/env_check.py` shows `ok` for the repo |
| G2 upstream merge | M0.4 to M0.6 (not blocking) | Merge the wsi-patching PRs and tag a release | `gh pr view <n> --repo amspath/wsi-patching-pipeline --json state` says `MERGED` |
| G3 multi-GPU node | M4.4 | Give access to a node with 2 or more GPUs and, ideally, network storage | `nvidia-smi -L` lists 2 or more GPUs |
| G4 release | M4.8 | Approve the tag push and PyPI publish | `git tag -l v0.1.0` and the PyPI page exist |

G2 does not block: until a wsi-patching release exists, wsi-embed pins the PR commit through `[tool.uv.sources]`.

G2 is cleared: wsi-patching v0.5.6 contains M0.4 to M0.6, and v0.6.0 adds producer CUDA streams with a `ready_event` per batch. wsi-embed depends on `wsi-patching>=0.6.0` from PyPI and needs no `[tool.uv.sources]` pin.

## Status

| ID | Title | Depends on | Status |
|---|---|---|---|
| M0.1 | Repo scaffold, CI and check script | | done |
| M0.2 | Environment probe | M0.1 | done |
| M0.3 | Synthetic slide fixtures | M0.1 | done |
| M0.4 | Upstream: `EndOfStream(wsi_id)` and `on_slide_end` | M0.1 | done |
| M0.5 | Upstream: level-0 scale on `CollatedPatchBatch` | M0.4 | done |
| M0.6 | Upstream: `SlideFailed` event | M0.4 | done |
| M0.7 | `EncoderSpec` | M0.1 | done |
| M0.8 | `Encoder` protocol and `wrap()` | M0.7 | done |
| M0.9 | Registry, entry points, `hf-hub:`, `vit-tiny-random` | M0.8 | done |
| M0.10 | Config dataclasses, YAML, config hash | M0.7 | done |
| M0.11 | CPU reference path (test oracle) | M0.3, M0.5, M0.9 | done |
| M1.1 | Sink | M0.4, M0.5, M0.6 | done |
| M1.2 | Cross-slide batcher and reassembler | M0.1 | done |
| M1.3 | GPU preprocessing and DLPack | M0.7 | done |
| M1.4 | Runtime: device, precision, warmup, async D2H | M0.8 | done |
| M1.5 | `Embedder.embed()` and `embed_slide()` | M0.11, M1.1 to M1.4 | done |
| M1.6 | Custom patching factories | M1.5 | done |
| M1.7 | Real-slide GPU smoke test | M1.5 | done |
| M2.1 | HDF5 writer and reader | M0.7 | done |
| M2.2 | Manifest and resume planner | M0.10 | done |
| M2.3 | Writer thread with backpressure | M2.1 | done |
| M2.4 | `Embedder.to_disk()` | M1.5, M2.1 to M2.3 | done |
| M2.5 | Graceful shutdown and crash safety | M2.4 | done |
| M2.6 | Sharding | M2.4 | done |
| M2.7 | CLI | M2.4 to M2.6 | done |
| M2.8 | `FeatureDataset` | M2.1 | done |
| M2.9 | Freeze the on-disk format | M2.4, M2.7, M2.8 | done |
| M3.1 | Preset framework, parity harness, `resnet50-tv` | M1.5, M2.7 | done |
| M3.2 | `uni2-h` | M3.1 | done |
| M3.3 | `virchow2`, `virchow2-cls` | M3.1 | done |
| M3.4 | `h-optimus-1` | M3.1 | done |
| M3.5 | `conch-v1.5` | M3.1 | done |
| M3.6 | `pathryoshka-b` | M3.1 | done |
| M3.7 | `download` command and offline fail-fast | M3.1 | done |
| M3.8 | Multi-encoder groups and partial resume | M2.4, M3.1 | done |
| M4.1 | Profiler rows | M2.4 | done |
| M4.2 | `torch.compile` and CUDA graphs | M1.5 | done |
| M4.3 | Throughput benchmarks | M3.8, M4.1, M4.2 | done (target missed: amspath/wsi-embed#12) |
| M4.4 | Multi-GPU scaling and SLURM example | M2.6, M4.3 | done (2 MIG slices, local disk) |
| M4.5 | Docs site | M3.8 | done |
| M4.6 | Examples | M3.8 | done |
| M4.7 | Plan traceability audit | all above | done |
| M4.8 | Release v0.1.0 | M4.7 | todo |

---

## M0: Skeleton

### M0.1 Repo scaffold, CI and check script

Build:

- `pyproject.toml` matching wsi-patching tooling: hatchling + hatch-vcs (with `fallback-version = "0.0.0"`), Python >= 3.11, ruff (line length 120, same rule set), ty, pytest config with `--strict-markers --strict-config`, the five markers above.
- Dependencies: `wsi-patching`, `torch`, `timm`, `huggingface_hub`, `h5py`, `pyyaml`, `tyro`, `numpy`. Extras: `gpu` (`wsi-patching[gpu]`, `cupy-cuda12x`), `dev` (`ruff`, `ty`, `pytest`, `tifffile`, `hypothesis`, `pytest-benchmark`, `mkdocs-material`).
- `[tool.uv.sources]` pins `wsi-patching` to a git commit of `amspath/wsi-patching-pipeline`.
- Console script `wsi-embed = "wsi_embed.cli:main"`, with a stub `main` that prints the version.
- The package layout from plan.md with empty modules, and `tests/unit`, `tests/integration`, `tests/parity`, `tests/benchmarks`, `examples`, `docs`.
- `scripts/check.sh` as in the global definition of done. Executable.
- `.github/workflows/ci.yaml`: lint, format, ty, unit and CPU integration tests on push and PR.
- `.gitignore` adds `.upstream/`, `tests/.cache/`, `features/`.
- `uv.lock` committed.
- `CHANGELOG.md` with an `Unreleased` section.

Check:

```bash
uv sync --extra dev
uv run python -c "import wsi_embed, wsi_patching; print(wsi_embed.__version__)"
uv run wsi-embed
./scripts/check.sh
```

Done when:

- All commands exit 0.
- `gh pr checks` on the PR shows CI green.

### M0.2 Environment probe

Build `scripts/env_check.py`. It prints one line per item and never fails on a missing optional item:

- Python, torch, timm, cupy, wsi-patching versions.
- CUDA available, GPU names and memory.
- `HF_TOKEN` present (yes or no, never the value).
- For each hub repo used by presets, `ok`, `no access`, `cached` or `unknown`, using `huggingface_hub.auth_check` and the local cache.
- Exit code 0 always. With `--require gpu,hf` it exits 1 if a required item is missing.

Check:

```bash
uv run python scripts/env_check.py
uv run python scripts/env_check.py --require gpu; echo $?
```

Done when the output is correct on this machine (GPU found, cached repos listed) and a unit test covers the `--require` logic with monkeypatched probes.

### M0.3 Synthetic slide fixtures

Build `tests/conftest.py` with session fixtures, modeled on wsi-patching's `tests/integration/conftest.py`:

- `tissue_slide`: 1024 x 1024 pyramidal TIFF with MPP 0.5 metadata, white background and textured "tissue" blobs that survive `OtsuFilter` and `PenArtifactFilter`.
- `quadrant_slide`: four flat color quadrants, MPP 0.5, for coord tests. Used only with a filter-free pipeline.
- `blank_slide`: all white. Zero patches after filtering.
- `corrupt_slide`: a file with a `.tif` name and garbage bytes.
- `cohort`: 5 distinct `tissue_slide` variants with different seeds.
- `real_slide`: downloads OpenSlide test data `Aperio/CMU-1-Small-Region.svs` into `tests/.cache/` once. Skips the test if offline.

First confirm that wsi-patching reads MPP from the synthetic TIFF. If fastslide does not read TIFF resolution tags, write an Aperio-style `ImageDescription` with `MPP = 0.5`. If neither works, log a deviation and use `unit="downsample"` in tests that use synthetic slides.

Check:

```bash
uv run pytest tests/unit/test_fixtures.py
```

Done when tests show: `WSIGrid(tissue_slide, resolution=0.5, unit="mpp")` with the default filters yields more than 0 patches, `blank_slide` yields 0, and `corrupt_slide` raises.

### M0.4 Upstream: `EndOfStream(wsi_id)` and `on_slide_end`

Blocking for M1. Work in a clone at `.upstream/wsi-patching-pipeline` (gitignored).

Build, non-breaking:

- `EndOfStream` gets `wsi_id: str | None = None`. Every place that emits it per slide passes the id.
- `StreamWriterBase.on_slide_end(self, wsi_id) -> Iterable[Any]` with a no-op default. `start_writer` yields from it when it receives an `EndOfStream` with an id.
- Tests in wsi-patching: with 3 slides and 2 workers, a recording writer sees exactly one `on_slide_end` per slide, each after that slide's last batch. Old writers without the hook behave as before.

Check (in the clone):

```bash
uv run pytest
uv run pytest tests/integration
uv run ruff check . && uv run ruff format --check .
```

Done when:

- The wsi-patching PR is open and its CI is green.
- wsi-embed's `[tool.uv.sources]` points at the PR head commit, `uv lock` is updated, and `./scripts/check.sh` passes.

### M0.5 Upstream: level-0 scale on `CollatedPatchBatch`

Same workflow as M0.4. Build: `CollatedPatchBatch` exposes the level-0 scale (read downsample times resample factor), so `coords * scale` gives level-0 pixels.

Check: a new wsi-patching test on the pyramid fixture reads at level 1 and with `fallback_mode="resample"`, and asserts that scaled coords hit the right color quadrant at level 0. Upstream suite passes.

Done when the PR is open with green CI and wsi-embed pins the new commit.

### M0.6 Upstream: `SlideFailed` event

Same workflow as M0.4. Build: a `SlideFailed(wsi_id, error)` event reaches stream consumers when a producer fails on a slide. Other slides keep going.

Check: a new wsi-patching test runs `[good, corrupt, good]` through a stream writer and sees two slide ends, one `SlideFailed` with the corrupt id and a non-empty error, and no hang.

Done when the PR is open with green CI and wsi-embed pins the new commit.

### M0.7 `EncoderSpec`

Files: `encoders/spec.py`, `tests/unit/encoders/test_spec.py`.

Build the frozen dataclass from plan.md, with validation in `__post_init__`:

- `embed_dim`, `tile_size`, `input_size` > 0. `mpp` > 0.
- `interpolation` in a fixed set (`bilinear`, `bicubic`, `nearest`, `none`). `none` requires `tile_size == input_size` unless `center_crop`.
- `mean` and `std` have 3 values, `std` > 0.
- `nested_dims` strictly descending and each < `embed_dim`.
- `sources` keys are field names, values in `{"card", "official-code", "trident", "wsi-embed"}`.
- `hub_revision`, if set, is a 40-char hex sha.
- `to_dict()` / `from_dict()` round-trip, with `autocast_dtype` as a string.

Check:

```bash
uv run pytest tests/unit/encoders/test_spec.py
```

Done when each rule has a failing-input test and the round-trip test passes for a fully filled spec.

### M0.8 `Encoder` protocol and `wrap()`

Files: `encoders/spec.py`, `encoders/preprocess.py` (CPU torch version of the default preprocess only), tests.

Build:

- `Encoder` protocol as in plan.md.
- `wrap(module, spec) -> Encoder`. Default `preprocess`: uint8 (B,3,H,W) to float, resize by `interpolation`, optional center crop, normalize by mean and std.
- `check_encoder(enc, device)`: runs one dummy batch and raises a clear error if the output is not `(B, embed_dim)`.

Check:

```bash
uv run pytest tests/unit/encoders/test_wrap.py
```

Done when: a wrapped tiny module gives `(B, D)`; a module with the wrong output dim fails `check_encoder` with a message naming the expected and actual shapes; default preprocess matches a torchvision `Compose` reference within 1e-5 on CPU.

### M0.9 Registry, entry points, `hf-hub:`, `vit-tiny-random`

Files: `encoders/registry.py`, `encoders/presets/test_models.py`, tests.

Build:

- `register_encoder(name)` decorator, `load_encoder(name, **overrides)`, `list_encoders()`.
- Lazy discovery of the `wsi_embed.encoders` entry point group.
- `load_encoder("hf-hub:org/model", spec=...)` builds a timm model and requires a spec.
- Built-in `vit-tiny-random`: a timm ViT-tiny with fixed seed and no download. Tile 64 px at 0.5 mpp, input 64, fp32. Used by all CPU tests. Mark it as test-only in `list_encoders()`.

Check:

```bash
uv run pytest tests/unit/encoders/test_registry.py
```

Done when tests cover: duplicate name raises; unknown name raises with close matches; an entry point (faked with a monkeypatched `importlib.metadata.entry_points`) registers and loads; `hf-hub:` without spec raises; `vit-tiny-random` gives identical outputs across two loads.

### M0.10 Config dataclasses, YAML, config hash

Files: `config.py`, tests.

Build:

- `EmbedConfig` dataclasses covering every CLI flag in plan.md (slides, encoders, out, batch sizes, precision, compile, dtype, compression, keep_meta, shard, retry_failed, num_workers, progress, profile).
- YAML dump and load. Round-trip is exact.
- `config_hash(encoder_spec, patching_desc, precision, dtype)` per encoder. It covers everything that changes the numbers on disk: all spec fields except `license`, `gated`, `sources`; the patching description (pipeline stages and their params); precision; output dtype. It ignores batch size, workers, paths, progress, shard.
- Stable across processes and Python versions: hash a canonical JSON, not `hash()`.

Check:

```bash
uv run pytest tests/unit/test_config.py
```

Done when tests show: YAML round-trip; a golden hash for `vit-tiny-random` defaults is pinned in the test; changing each feature-affecting field changes the hash; changing each ignored field does not; the hash is the same in a subprocess.

### M0.11 CPU reference path (test oracle)

Files: `tests/oracle.py` (test code, not shipped).

Build a slow, single-thread, obviously correct path: wsi-patching `NumpyStreamWriter` with `use_gpu=False`, default pipeline from the spec, CPU preprocess from M0.8, forward per batch, level-0 coords from M0.5. Returns features, coords, patch size at level 0.

This oracle stays for the life of the project. The engine is tested against it.

Check:

```bash
uv run pytest tests/integration/test_oracle.py
```

Done when: on `tissue_slide` the oracle returns `N > 0` rows equal to the patch count from a `dry_run()`; on `blank_slide` it returns `(0, D)`.

---

## M1: Engine

### M1.1 Sink

Files: `engine/sink.py`, tests.

Build a `StreamWriterBase` subclass that yields raw `CollatedPatchBatch` objects (arrays untouched, cupy on GPU) plus `SlideEnd(wsi_id)` from `on_slide_end` and `SlideFailed` events. On GPU it calls `batch.wait_ready(stream)` with the consumer's torch stream before it yields a batch, so the model never reads patches still being written and the host never blocks.

Check:

```bash
uv run pytest tests/integration/test_sink.py
uv run pytest tests/integration/test_sink.py -m gpu
```

Done when: with `cohort` + `corrupt_slide` and 3 workers, every good slide yields its batches then one `SlideEnd`, the corrupt one yields one `SlideFailed`, patch totals match the oracle, and on GPU the arrays are `cupy.ndarray` and every batch was passed to `wait_ready` with the consumer stream.

### M1.2 Cross-slide batcher and reassembler

Files: `engine/batcher.py`, tests. Pure logic, CPU only.

Build:

- `Batcher(batch_size)`: takes `(wsi_id, images, coords)` chunks and slide events. Emits fixed-size batches with a slot map `slot -> (wsi_id, row)`. The last batch is padded, and padded slots are marked.
- `Reassembler`: takes model outputs with the slot map, collects rows per slide, and emits a slide once its `SlideEnd` arrived and all its rows are back. Drops a slide's rows on `SlideFailed`.
- Slides with 0 patches emit an empty result.

Check:

```bash
uv run pytest tests/unit/engine/test_batcher.py
```

Done when hypothesis tests over random chunk sizes, batch sizes 1 to 64, interleaved slides, zero-patch slides and mid-stream failures show: every row comes back once, in original order per slide; every emitted batch has exactly `batch_size` rows; no slide is emitted before its end event; failed slides never emit.

### M1.3 GPU preprocessing and DLPack

Files: `encoders/preprocess.py`, tests.

Build: cupy uint8 NHWC to torch via DLPack, zero copy. On GPU: permute, resize by spec (`antialias` where the spec says), center crop, float, normalize, `channels_last`, dtype. Same function works on CPU torch tensors. `Encoder.preprocess` override is honored.

Check:

```bash
uv run pytest tests/unit/encoders/test_preprocess.py -m gpu
uv run pytest tests/unit/encoders/test_preprocess.py
```

Done when: DLPack view shares `data_ptr` with the cupy array; GPU output matches the CPU torchvision reference within 1e-3 for each interpolation mode; output is `channels_last` contiguous.

### M1.4 Runtime: device, precision, warmup, async D2H

Files: `engine/runtime.py`, tests.

Build:

- Device pick (`cuda` if available, else `cpu`, or user value).
- Precision: per-spec autocast by default; global override `fp32`, `fp16`, `bf16`, `bf16-weights`.
- Warmup: one forward at full batch size per encoder before any slide is read. On OOM, raise an error that names the encoder and batch size and suggests a smaller `batch_size` or splitting encoders over runs.
- Async D2H on a side stream into pinned host buffers, with events so a buffer is reused only after its copy is done.

Check:

```bash
uv run pytest tests/unit/engine/test_runtime.py
uv run pytest tests/unit/engine/test_runtime.py -m gpu
```

Done when: precision table tests pass; a monkeypatched forward raising `torch.OutOfMemoryError` gives the friendly error; async D2H results equal `.cpu()` over 100 batches with buffer reuse.

### M1.5 `Embedder.embed()` and `embed_slide()`

Files: `engine/embedder.py`, `SlideEmbedding` in `__init__.py`, tests.

Build the consumer loop from plan.md: sink, batcher, preprocess, model, D2H, reassemble, `SlideEmbedding`. Options: `device`, `batch_size` (int or per-encoder dict), `precision`, `patching`, `keep_meta`, `progress`, `num_workers`, `ordered`. Failed slides go to `emb.failed` in `embed()`. `embed_slide()` raises on failure. Zero-patch slides give `(0, D)` features and a warning. Single encoder group only here; multi-group is M3.8.

Check:

```bash
uv run pytest tests/integration/test_embed.py
uv run pytest tests/integration/test_embed.py -m gpu
```

Done when:

- `embed_slide(tissue_slide)` with `vit-tiny-random` on CPU equals the oracle (max abs diff < 1e-5, same coords).
- `embed(cohort, num_workers=3)` returns one result per slide, each equal to the oracle. `ordered=True` keeps input order.
- `corrupt_slide` lands in `emb.failed`; `embed_slide(corrupt_slide)` raises.
- Coords test: on `quadrant_slide` with a filter-free pipeline and a `wrap()`ed mean-RGB encoder, each patch's mean color matches the slide pixels at its level-0 coords.
- A forward hook records that the model only ever sees batch shape `batch_size`.
- On GPU, cosine with the oracle is >= 0.9999 per row.

### M1.6 Custom patching factories

Build: `patching=` accepts an unsealed pipeline factory. wsi-embed adds the sink. Warn when the pipeline mpp or tile size differs from the spec.

Check:

```bash
uv run pytest tests/integration/test_custom_patching.py
```

Done when: an `AttachROIs` pipeline with the wsi-patching XML fixture embeds only ROI patches; a tile size mismatch emits one warning naming both values; `dry_run()` works on the same factory.

### M1.7 Real-slide GPU smoke test

Check:

```bash
uv run pytest tests/integration/test_real_slide.py -m "gpu and slow"
```

Done when `embed_slide(real_slide)` on GPU returns features with no NaN, coords inside slide bounds, and patch count equal to `dry_run()`.

---

## M2: Disk output and CLI

### M2.1 HDF5 writer and reader

Files: `io/_h5.py`, tests.

Build: write `features` (N,D) float16 or float32, `coords` (N,2) int32, attrs (spec dict, mpp, `patch_size_level0`, versions), optional meta columns. Optional `lzf`. Write to `<name>.h5.tmp-<pid>` then `os.replace`. `cleanup_stale_tmp(dir)`.

Check:

```bash
uv run pytest tests/unit/io/test_h5.py
```

Done when: round-trip is exact for both dtypes and with and without `lzf`; a write that raises halfway leaves no final file; empty `(0, D)` files round-trip; stale tmp files are removed.

### M2.2 Manifest and resume planner

Files: `io/manifest.py`, tests.

Build:

- `manifest.<shard>.jsonl`, one line per finished or failed `(slide, encoder)`: `wsi_id`, `path`, `n_patches`, `status`, `seconds`, `error`. Append, flush, fsync per line.
- Reader merges all shard files and tolerates a truncated last line.
- `plan_work(slides, encoders, out_dir, retry_failed)` returns, per slide, the encoders still missing. Done means the final `.h5` exists. Failed slides are skipped unless `retry_failed`.
- Config hash guard: an encoder dir whose `config.yaml` hash differs from the current one raises before any work.

Check:

```bash
uv run pytest tests/unit/io/test_manifest.py
```

Done when tests cover: empty dir, partial dir, all done, failed with and without retry, truncated line, mismatched hash error message naming the encoder and both hashes.

### M2.3 Writer thread with backpressure

Build a writer thread with a bounded queue that takes finished `SlideEmbedding`s, writes the h5, then appends the manifest row. Errors in the writer surface in the main thread.

Check:

```bash
uv run pytest tests/unit/io/test_writer_thread.py
```

Done when: with a writer slowed by a sleep, the producer blocks and the queue never exceeds its max; a writer exception is raised in the caller; close drains the queue.

### M2.4 `Embedder.to_disk()`

Build the full layout from plan.md: `run.yaml`, `<encoder>/config.yaml`, `manifest.<shard>.jsonl`, `h5/<wsi_id>.h5`. Resume and stale tmp cleanup on start.

Check:

```bash
uv run pytest tests/integration/test_to_disk.py
```

Done when:

- Each h5 equals `embed_slide` output for the same slide (float16 tolerance).
- A second run does no model calls (counted with a forward hook) and leaves files untouched (mtimes equal).
- Deleting one h5 recomputes only that slide.
- A changed config raises the hash guard error.
- `blank_slide` gives an empty file and a `success` row with `n_patches: 0`.
- `corrupt_slide` gives a `failed` row and no file. `retry_failed=True` retries it.

### M2.5 Graceful shutdown and crash safety

Files: `engine/signals.py`, tests.

Build: on SIGTERM or SIGINT, stop new slides, finish slides already fully embedded, drop partial ones, flush manifests, exit with a named constant `EXIT_REQUEUE` (use 75, `EX_TEMPFAIL`). A second signal exits at once.

Check:

```bash
uv run pytest tests/integration/test_signals.py -m slow
```

Done when, driving `to_disk` in a subprocess over `cohort` with a slowed encoder:

- SIGTERM after the first manifest row: exit code is 75, no `.tmp` files, every manifest row has a matching file.
- SIGKILL mid-run, then rerun: final files are byte-identical in `features` and `coords` to an uninterrupted run.

### M2.6 Sharding

Build: `shard=(i, n)` or `RANK` / `WORLD_SIZE` from env. Assignment is `sorted(wsi_ids)[i::n]`. Each shard writes its own manifest.

Check:

```bash
uv run pytest tests/integration/test_sharding.py
```

Done when: shards are disjoint and their union is all slides; two shard processes run at the same time on CPU and the merged manifest covers every slide once; output equals a single-shard run.

### M2.7 CLI

Files: `cli.py`, tests.

Build with tyro from `EmbedConfig`: `run`, `status`, `verify`, `inspect`, `list-encoders [--verbose]`. Slides from a list, a glob, or a CSV with `slide_id,path`. Duplicate ids raise at startup. One progress line: slides done / total, patches/s, ETA, failures. Run ends with per-encoder timings. `verify` exits non-zero on any mismatch.

Check:

```bash
uv run pytest tests/integration/test_cli.py
uv run wsi-embed --help
uv run wsi-embed run --help
```

Done when tests via subprocess show:

- `run --config x.yaml` and the same values as flags give the same `config.yaml`.
- Duplicate ids in a CSV exit non-zero with both paths in the message.
- `status` reports done, failed and missing counts per encoder.
- `verify` passes on a clean dir and fails on a truncated h5 and on a row count mismatch.
- `inspect` prints shape, dtype and attrs.
- `list-encoders --verbose` shows license, gated and field sources.

### M2.8 `FeatureDataset`

Build as in plan.md: one item per slide, `(features, coords, wsi_id[, label])`. `dim=` slices `[:, :dim]` and must be in `nested_dims` or equal `embed_dim`.

Check:

```bash
uv run pytest tests/unit/io/test_dataset.py
```

Done when: length and items match the manifest; labels attach by `wsi_id`; an invalid `dim` raises; slicing happens on read, not on disk.

### M2.9 Freeze the on-disk format

Build:

- `docs/format.md`: every file, dataset, attr, dtype and manifest field.
- A small golden output dir in `tests/data/golden/`, made by `to_disk` with `vit-tiny-random`.
- A test that the current reader, `verify` and `FeatureDataset` read the golden dir, and that a fresh run reproduces its features and coords.

Check:

```bash
uv run pytest tests/integration/test_format_freeze.py
```

Done when the test passes and `docs/format.md` names every key the test reads. From here on, changing the golden files needs a deviation entry and a CHANGELOG entry.

---

## M3: Presets and multi-encoder runs

### Parity rule for every preset step

- Source order: model card, then official code, then TRIDENT. Every feature-affecting spec field has a `sources` entry. Fields with no source for mpp use 0.5 and `"wsi-embed"`.
- Pin `hub_revision` to a full commit sha. Record why that commit in the PR body.
- Reference = the card's own transform on PIL tiles and the card's own forward, on 64 real tiles from `real_slide`.
- Parity: per-tile cosine between our GPU pipeline and the reference >= 0.999 (min, not mean). Report min and mean in the PR body.
- `list-encoders --verbose` shows the preset with its license and sources.

Each preset test file runs with:

```bash
uv run pytest tests/parity/test_<preset>.py -m "gated and gpu"
```

### M3.1 Preset framework, parity harness, `resnet50-tv`

Build:

- `encoders/presets/` with one module per family, auto-registered.
- `tests/parity/harness.py`: loads `real_slide` tiles, runs reference and ours, asserts the parity rule, prints min and mean cosine.
- `resnet50-tv`: timm `resnet50.tv_in1k`, layer3 + avg pool, 1024-d, 256 px read, 224 input, bilinear with antialias, ImageNet stats, no autocast. Not gated, so its parity test is marked `gpu` only.
- A unit test that every registered preset has a pinned sha and full `sources`.

Check:

```bash
uv run pytest tests/parity/test_resnet50_tv.py -m gpu
uv run pytest tests/unit/encoders/test_presets.py
```

Done when parity passes and the unit test passes.

### M3.2 `uni2-h`

Needs G1 for `MahmoodLab/UNI2-h` (cached on this machine). Values per the plan table. Use the card's timm kwargs.

Done when the parity test passes.

### M3.3 `virchow2`, `virchow2-cls`

Needs G1 for `paige-ai/Virchow2` (cached). SwiGLUPacked, SiLU. `virchow2` is CLS concat mean of patch tokens with registers excluded (2560). `virchow2-cls` is CLS only (1280). fp16 autocast.

Done when both parity tests pass and a test shows `virchow2[:, :1280] == virchow2-cls` on the same tiles.

### M3.4 `h-optimus-1`

Needs G1 for `bioptimus/H-optimus-1` (cached). List hub commits with `huggingface_hub.list_repo_commits`. Read what changed on 2026-11-26 and summarize it in the PR body. Pin the newest commit unless the change breaks parity with the card, then log a deviation.

Done when the parity test passes.

### M3.5 `conch-v1.5`

Needs G1 for the TITAN repo that holds CONCH v1.5. Build our own loader with the trunk at the checkpoint's native pos-embed grid, 512 px read, 448 input, attentional pooler + LayerNorm, 768-d. Reference is TITAN's `return_conch()` with TITAN's own eval transform.

Done when the parity test passes. Fallback from plan.md: if parity fails, do not register the preset, log a deviation with the cosine numbers, and set status `done (deferred)`.

### M3.6 `pathryoshka-b`

Find the hub repo from the model card or paper. Read size, interpolation, mean, std and autocast from the hub config. Mpp 0.5 marked `"wsi-embed"`. `nested_dims = (384, 192, 96, 48)`. Slice on the feature axis, `output[:, :d]`, not `output[:d]`.

Done when the parity test passes and a test shows `FeatureDataset(dim=48)` returns the first 48 columns of the stored features.

### M3.7 `download` command and offline fail-fast

Build `wsi-embed download <names...>` that fetches pinned revisions into the HF cache. With `HF_HUB_OFFLINE=1` and missing weights, `run` fails before reading any slide, with a message that contains the exact `wsi-embed download ...` command.

Check:

```bash
uv run pytest tests/integration/test_download.py
```

Done when tests use a fake preset pointing at a missing repo and show the fail-fast message, and `download resnet50-tv` then offline `run` succeeds.

### M3.8 Multi-encoder groups and partial resume

Build: group encoders by patching key (mpp, tile size, pipeline description). One read pass per group, groups in sequence. All models in a group live on the GPU, each with its own batch size, all warmed up before the first read. Resume per `(slide, encoder)`: a slide is read once and runs only the encoders still missing it.

Check:

```bash
uv run pytest tests/integration/test_groups.py
uv run pytest tests/unit/engine/test_grouping.py
```

Done when:

- Grouping unit test reproduces the plan's preset grouping: `{uni2-h, resnet50-tv}`, `{virchow2, h-optimus-1, pathryoshka-b}`, `{conch-v1.5}`.
- Two `vit-tiny-random` variants with the same patching share one read pass (sink counter shows one read per slide).
- Two variants with different tile sizes make two groups.
- Deleting encoder B's files only reruns B, and each slide is read once.
- Per-encoder output equals a single-encoder run.

---

## M4: Performance, docs, release

### M4.1 Profiler rows

Build: plug into the wsi-patching profiler with `preprocess`, `model:<encoder>` and `write` rows. `profile=True` prints the table at the end.

Check:

```bash
uv run pytest tests/integration/test_profile.py
```

Done when the table contains all three row kinds with non-zero times.

### M4.2 `torch.compile` and CUDA graphs

Build: `compile=True` compiles each encoder at its fixed batch shape during warmup. Optional CUDA graphs behind the same flag or a second one, as plan.md allows.

Check:

```bash
uv run pytest tests/integration/test_compile.py -m "gpu and slow"
```

Done when compiled output matches eager with cosine >= 0.999, and the dynamo recompile counter stays 0 after warmup across a 5-slide run.

### M4.3 Throughput benchmarks

Files: `tests/benchmarks/`, results in `benchmarks/results/`. Add `nvidia-ml-py` to `dev`.

Build:

- patches/s per preset and batch size.
- Multi-encoder group vs separate runs.
- GPU busy % sampled with NVML at 10 Hz during the model phase.
- ViT-L target run: a random-init timm ViT-L at batch 512 on slides on local NVMe (OpenSlide `CMU-1.svs` and similar, cached in `tests/.cache/`).
- Output: one JSON per run with host, GPU, versions and numbers.

Check:

```bash
uv run pytest tests/benchmarks -m "benchmark and gpu"
```

Done when the JSON is committed. If GPU busy is under 90% for the ViT-L run, open a GitHub issue with the profiler table and the likely bottleneck, link it in the status cell as `done (target missed: <issue>)`.

### M4.4 Multi-GPU scaling and SLURM example

Needs G3. Build `examples/slurm_array.sh` with one process per GPU, `RANK`/`WORLD_SIZE`, and requeue on exit code 75. Run the scaling benchmark on 1, 2, 4 GPUs, local NVMe and network storage.

Check:

```bash
uv run pytest tests/benchmarks/test_scaling.py -m "benchmark and multigpu"
bash -n examples/slurm_array.sh
```

Done when results are committed with scaling efficiency per GPU count. If efficiency is under 90% of linear while disk is not the bottleneck, open an issue as plan.md says.

### M4.5 Docs site

Build mkdocs-material: quickstart (script and dataset uses), CLI reference, encoders, presets table, format (from M2.9), resume and SLURM, extending (custom encoders, entry points, custom patching). The presets table is generated from the registry by `scripts/gen_docs.py`.

Check:

```bash
uv run python scripts/gen_docs.py --check
uv run mkdocs build --strict
```

Done when both pass. `--check` fails if the committed table differs from the registry.

### M4.6 Examples

Build runnable scripts in `examples/`: in-memory inference into a toy MIL head, `to_disk` cohort, custom encoder via `wrap()`, custom patching with ROIs, training loop over `FeatureDataset`. Each accepts `--encoder` and defaults to `vit-tiny-random` on synthetic slides.

Check:

```bash
uv run pytest tests/integration/test_examples.py
```

Done when every example runs to exit 0 on CPU in the test.

### M4.7 Plan traceability audit

Build `docs/traceability.md`: one row per concrete claim in plan.md (each bullet, table row, API line and CLI line), with the test that proves it, or `untested` with a reason.

Check:

```bash
uv run python scripts/check_traceability.py
```

The script checks that every test named in the table exists and passes collection.

Done when there are no `untested` rows without a reason, and every gap found is fixed or logged as a deviation.

### M4.8 Release v0.1.0

Needs G2 (wsi-patching release) and G4. Build: switch `wsi-patching` from the git pin to a version range, move CHANGELOG `Unreleased` to `0.1.0`, add a publish workflow like wsi-patching's.

Check:

```bash
uv lock --check
./scripts/check.sh
uv build
uvx twine check dist/*
```

Done when all pass and, after G4, the tag `v0.1.0` and the PyPI release exist.

---

## Deviations log

| Date | Step | What failed | Tried | Done instead |
|---|---|---|---|---|
| 2026-12-01 | M0.3 | `OtsuFilter()` with defaults keeps every patch (`min_tissue_fraction=0.0`), so `blank_slide` yields 16 patches, not 0. Per-patch Otsu also gives about 0.5 tissue on noisy white background. | Measured tissue fractions: blank 0.0, tissue slide up to 0.62. | Fixture tests use `OtsuFilter(min_tissue_fraction=0.05)`. The plan's default pipeline needs a nonzero `min_tissue_fraction` in M1. Resolved 2026-12-03: the default pipeline puts `LowContrastBackgroundFilter` before `OtsuFilter()`, so no custom threshold is needed. |
| 2026-12-01 | M0.3 | `PenArtifactFilter` crashes on an empty batch (`reshape(0, -1)`), so `OtsuFilter` then `PenArtifactFilter` fails on a slide where every patch is dropped. Upstream bug, filed as amspath/wsi-patching-pipeline#88. | Reproduced on wsi-patching e9aac8c. | Fixture tests ran `PenArtifactFilter` before `OtsuFilter`. Resolved 2026-12-01: fixed in wsi-patching 0.5.6, wsi-embed now depends on `wsi-patching>=0.5.6` from PyPI and the tests use the plan's order again. |
| 2026-12-01 | M0.2 | torch 2.15's `libcudart.so.13` segfaults in `cudaGetDeviceCount` on the dev machine, in and out of the sandbox. Cause: the native Linux driver package `libnvidia-compute-580` is installed inside WSL. The WSL `libcuda` (Windows driver 597) then loads the native 580 `libnvidia-ptxjitcompiler.so.1`, and the mismatch crashes. Not a wsi-embed bug. | `LD_DEBUG=libs` traced the load. Preloading the WSL driver-store `libnvidia-ptxjitcompiler.so.1` makes torch see the GPU and run a kernel. | `env_check.py` probes GPUs in a subprocess and prints `cuda: error (...)` instead of crashing. Resolved 2026-12-01 by removing the native driver packages from WSL; the probe now finds the GPU. |
| 2026-12-01 | M0.4 to M0.6 | The PR-commit pin in `[tool.uv.sources]` was not needed. | Opened amspath/wsi-patching-pipeline#87, #89, #90; all merged with green CI and released as v0.5.6. | wsi-embed depends on `wsi-patching>=0.5.6`. Final API: `EndOfStream.wsi_id`, `StreamWriterBase.on_slide_end(wsi_id)`, `CollatedPatchBatch.level0_scale`, `SlideFailed(wsi_id, error)` (a subclass of `EndOfStream`) and `StreamWriterBase.on_slide_failed(wsi_id, error)`. |
| 2026-12-01 | M0.10, M0.11 | The plan's default pipeline uses `OtsuFilter()`, which keeps every patch (see the M0.3 row). | Same measurement as M0.3. | `default_pipeline` in `engine/embedder.py` uses `OtsuFilter(min_tissue_fraction=0.05)`. The value is in the config hash. Resolved 2026-12-03, see the wsi-patching 0.6.0 row. |
| 2026-12-01 | M0.8 | `EncoderSpec` has no antialias field, but `resnet50-tv` needs "bilinear with antialias". | Matched torchvision v2 `Resize`, which antialiases by default. | `preprocess` always antialiases `bilinear` and `bicubic`. M1.3 and M3.1 revisit this if a preset needs it off. |
| 2026-12-01 | M0.7 | The rule "`none` requires `tile_size == input_size` unless `center_crop`" allows a crop larger than the tile. | | With `none` and `center_crop`, `tile_size` must also be greater than `input_size`. |
| 2026-12-01 | M0.10 | `describe_pipeline` reads every public stage attribute except a fixed ignore list. A wsi-patching upgrade that adds any attribute changes the config hash, so resume refuses old output dirs. | An allowlist per stage, rejected: it breaks custom pipelines. | Kept. It fails safe. M2.2 must say in the hash mismatch error that a wsi-patching upgrade can cause it. |
| 2026-12-03 | M0.10, M1.1 | Benchmarking showed GPU patching ran 82% slower next to a model on its own stream, and moving only the model to a side stream did not help (amspath/wsi-patching-pipeline#92). Separately, `OtsuFilter` alone keeps every patch of noisy glass. | Fixed upstream in wsi-patching 0.6.0. Compared filter setups on clean, noisy-glass and blank slides: the old default kept 16 of 16 noisy-glass patches, `LowContrastBackgroundFilter` first keeps 0. | Depend on `wsi-patching>=0.6.0`. The sink must call `batch.wait_ready(stream)`. Default pipeline is `LowContrastBackgroundFilter -> OtsuFilter() -> PenArtifactFilter`, which changed the golden config hash. |
| 2026-12-03 | M1.1 | `StreamWriterBase.start_writer` calls `batch.wait_ready()` with no stream before `stream()` runs, so overriding `stream()` alone blocks the host on every batch. | Read wsi-patching 0.6.0 `start_writer`. | `Sink.start_writer` wraps the queue: each batch gets `wait_ready(consumer_stream)` and its `ready_event` cleared, so the base wait is a no-op. Resolved 2026-12-03: fixed upstream in wsi-patching 0.6.1 (amspath/wsi-patching-pipeline#96). wsi-embed depends on `wsi-patching>=0.6.1`, and the sink sets `consumer_stream` instead of wrapping the queue. |
| 2026-12-03 | M1.5 | The consumer copies cupy patches into a torch tensor and drops its reference. cupy frees the block on the producer stream, which can reuse it before the consumer stream reads it. | | The embedder clones each GPU batch on the consumer stream and keeps the cupy array until a CUDA event after the clone has fired. Costs one extra uint8 copy on the GPU. |
| 2026-12-03 | M1.5 | The embedder shows progress with `tqdm`, which M0.1 did not list. | | Added `tqdm` to the dependencies. It was already installed through `huggingface_hub`. |
| 2026-12-03 | M2.3 | plan.md's layout has no module for the writer thread. | | Added `io/writer.py` with `WriterThread` and `save_slide` (h5 first, then the manifest row). A failed job does not stop later jobs, so close still drains finished slides. |
| 2026-12-03 | M2.1 | `cleanup_stale_tmp(dir)` removes every temp file, including those of another shard writing into the same dir at the same time (M2.6). | | `cleanup_stale_tmp(dir, wsi_ids=None)` takes an optional set of ids. `to_disk` passes its shard's slides. |
| 2026-12-03 | M2.8 | The step does not say what happens to a slide with no label. | | `FeatureDataset` raises `KeyError` at construction when `labels` misses a finished slide. Extra labels are ignored. |
| 2026-12-03 | M2.2 | Two shards can hold rows for one slide after the shard count changes. | | `read_manifest` keeps the latest row per slide, and a success row beats a failed one. Done still means the h5 exists. |
| 2026-12-03 | M2.4 | Embedder takes one encoder until M3.8, and `run.yaml` has no groups yet. | | `to_disk` writes one encoder dir. `run.yaml` holds `encoders`, `shards` and `versions`. Groups come with M3.8. |
| 2026-12-03 | M2.4 | The plan does not say how to time one slide when slides are read and embedded interleaved. | | The manifest's `seconds` is the wall time since the previous slide finished. |
| 2026-12-03 | M2.5 | A SIGTERM that lands after the last slide finished still raises `SystemExit(EXIT_REQUEUE)`. | | Kept. The requeued run finds nothing to do and exits 0. |
| 2026-12-03 | M2.5 | Two signals sent back to back reach Python as one, since CPython coalesces pending signals of one kind. | | The test waits for the first signal's message on stderr before sending the second. |
| 2026-12-03 | M2.7 | `Embedder` takes one encoder until M3.8. | | `run` with several encoders runs them one after another, each with its own read pass. `to_disk` keeps every encoder already listed in `run.yaml`. |
| 2026-12-03 | M2.7 | wsi-patching names each slide by its file stem, so a CSV `slide_id` cannot reach the pipeline. | | `to_disk` also takes a mapping of `wsi_id` to path and renames results from the stem. Two paths with one stem still raise. |
| 2026-12-03 | M2.7 | The output dir does not record the slide list, so `status` cannot know which slides are missing. | | `status --slides ...` counts against those slides. Without it, missing counts slides seen in any manifest of the dir. |
| 2026-12-03 | M2.7 | `compile` and `profile` are config fields, but come with M4.2 and M4.1. | | `run` warns and ignores them. |
| 2026-12-03 | M2.7 | `list-encoders --verbose` would have to build each model, and download gated weights, to read its spec. | | `register_encoder(name, spec=...)` stores the spec, and `encoder_spec(name)` reads it without loading. Encoders without one show `unknown until loaded`. |
| 2026-12-03 | M2.9 | CPU kernels can round differently across machines. | | The fresh run must match the golden `coords` exactly and `features` within float16 tolerance (1e-3), not byte for byte. `tests/make_golden.py` rebuilds the golden dir. |
| 2026-12-03 | M3.1 | `CMU-1-Small-Region` has fewer than 64 disjoint tissue tiles: 58 at 224 px, 45 at 256 px, 14 at 512 px. | Counted tiles kept by the default pipeline. | The parity harness reads with stride `tile_size // 4` and takes 64 tiles spread evenly over the slide. |
| 2026-12-03 | M3.1 | `resnet50-tv` parity was 0.998996 min cosine. The model matched to 0.9999998; the gap was the resize. PIL resizes uint8 tiles width first, then height, and rounds to uint8 after each pass. Our float resize did not round. | One float resize then rounding: 0.99937 on CPU. | `preprocess` resizes width then height and rounds to uint8 after each pass. It now matches PIL and torchvision uint8 resizing to one level on under 1% of values. Parity is 0.999833 min. |
| 2026-12-03 | M3.1 | timm's `resnet50.tv_in1k` card transform resizes to 256 and center crops 224, which differs from the plan's 256 px read resized to 224. | | Followed the plan and TRIDENT. `tile_size`, `center_crop` and `mpp` are marked `wsi-embed`. |
| 2026-12-03 | M3.2 | `uni2-h` with bf16 autocast (plan table, from TRIDENT) gave min cosine 0.991 against the card's fp32 forward. bf16 alone costs that much on identical input. The GPU resize also differed from PIL by up to 2 uint8 levels, which alone gave 0.998: UNI2-h is very sensitive to input. | fp32, fp16 and bf16 each against the card's fp32 reference. 1-level noise on 1% of pixels gives cosine 0.94. | `preprocess` resizes with PIL's fixed-point weights and matches PIL exactly. `uni2-h` runs in fp32 like the card (min 0.99928); `precision="fp16"` also passes (0.99930). This also changes `resnet50-tv` features slightly; it is unreleased, so `preset_version` stays 1. |
| 2026-12-03 | M3.5 | The CONCH v1.5 checkpoint holds a 14x14 pos-embed grid. TITAN's `return_conch()` resamples it bicubic to 28x28 on every forward. | | The loader does the same resample once at load time, with TITAN's exact `F.interpolate` call, into a timm ViT-L at 448. Min cosine 0.99995 against `return_conch()`. |
| 2026-12-03 | M3.5 | TITAN's repo holds 720 MB besides the CONCH weights, and H-optimus-1 ships its weights twice. | | `register_encoder` takes `hub_files`, and `download` fetches only those. |
| 2026-12-03 | M3.5 | TITAN's `conch_v1_5.py` needs `einops` and `einops-exts`. | | Added both to the `dev` extra for the parity reference only. |
| 2026-12-03 | M3.6 | The plan says "per hub config" for Pathryoshka's autocast, but the hub config has none. | | fp16 from the card's "Training precision: fp16". Parity against the card's fp32 forward: min 0.99996. |
| 2026-12-03 | M3.8 | plan.md does not say where the encoders of other groups live while one group runs, or what `embed_slide` does with several encoders. | | Only the running group's encoders sit on the device; the others move to the CPU. `embed_slide` and the `encoder` and `spec` attributes need exactly one encoder and raise ValueError otherwise. |
| 2026-12-03 | M3.8 | `to_disk` returned the encoder dir, which has no meaning with several encoders. | | `to_disk` returns the output dir. `run.yaml` gains `groups`. The golden `run.yaml` was edited by hand, since the h5 files did not change. |
| 2026-12-03 | M3.8 | A manifest row's `seconds` was the time since the previous slide finished, but slides now finish per encoder. | | `seconds` is the time since the previous slide of the same encoder finished. |
| 2026-12-03 | M4.1 | The wsi-patching 0.6.1 profiler never records stage times: no stage calls `Profiler.add_time`, so `get_profile()` is always empty. | Ran `stream(profile=True)` on the cohort and read `pipeline.py` and `profiling.py`. | `profile=True` still turns it on and merges any stage rows it reports. wsi-embed adds its own `patching` row: host time the consumer waited for patch batches. GPU rows use CUDA events, so they do not sync the host. Resolved 2026-12-07: fixed in wsi-patching 0.6.2 (stages are timed in `Pipeline`, by class name). wsi-embed depends on `wsi-patching>=0.6.2` and reads the profile from the pipeline with the sink, which is where 0.6.2 stores it. |
| 2026-12-07 | M4.2 | `compile` and `cuda_graphs` change features slightly (cosine >= 0.999 to eager), but the config hash leaves them out, so a resumed dir can mix compiled and eager slides. | | Kept. The hash covers what changes features beyond float tolerance, like `precision`. |
| 2026-12-07 | M4.2 | `torch.compile(mode="reduce-overhead")` reuses its output buffer on the next replay, while the async copy to the host still reads it on a side stream. | | With `cuda_graphs`, each call marks a new cudagraph step and clones the output. Costs one (B, D) copy per batch. |
| 2026-12-07 | M4.3 | The step does not say how to bound "the model phase" for GPU busy. | | NVML samples from the first read of the timed run to its last result, after a warmup run on `CMU-1-Small-Region`. This counts the reading ramp-up and tail. |
| 2026-12-07 | M4.4 | The dev machine has one GPU (`nvidia-smi -L`), so G3 is not met. | | Status `blocked: G3`. M4.5 and M4.6 went first. `docs/resume.md` has a SLURM array sketch; `examples/slurm_array.sh` stays with M4.4. |
| 2026-12-07 | M4.4 | G3 met only as 2 H100 NVL `2g.24gb` MIG slices (on 2 physical cards) on the Helios SLURM cluster, not 4 full GPUs, and no network storage run. The benchmark was cut to about 5 minutes (CMU-1, 2 copies per GPU, ViT-L at batch 512). | `benchmarks/results/scaling-local-20261207-111510.json` | 1 slice: 740 patches/s. 2 slices: 1209 patches/s, efficiency 0.82. Not an issue: rank 0 kept 98% of its solo speed and patch waits were under 2 s, so neither disk nor CPU nor the process setup limits it. Rank 1's slice ran the same model work 21% slower (39.7 s vs 32.7 s), most likely clocks on a shared card. A later run on full GPUs can add a per-device baseline. |
| 2026-12-07 | M4.4 | On the cluster, `scancel --signal=TERM` interrupted an NVRTC header open on BeeGFS in a reader thread, so a slide was written as failed and resume skipped it. | `benchmarks/slurm/array_check.sh` | `GracefulExit` sets `siginterrupt(False)`, so system calls restart. `to_disk` no longer records failures after a signal. The rerun on the cluster: 12 done, 0 failed, requeue and resume work. |
| 2026-12-07 | M4.5 | mkdocs `--strict` fails on links out of `docs/`, and the step does not say how CI runs the docs checks. | | Links to `plan.md`, `steps.md`, tests and examples point at GitHub. `scripts/check.sh` runs `gen_docs.py --check` and `mkdocs build --strict`. |
| 2026-12-07 | M4.6 | Synthetic slides need `tifffile`, which is only in the `dev` extra. | | The examples import it only when they write synthetic slides. With `--slides`, they need only the base install. Each example exits 1 if any slide fails, so the test cannot pass on skipped slides. |
| 2026-12-09 | M4.8 | wsi-patching 0.6.3 adds a tissue segmenter, which the plan planned to switch to. On 15 OpenSlide test slides it misses most tissue on two IHC slides and on an image with no glass, and the old default kept about 6,000 glass tiles on CMU-1 and dropped all trichrome tissue as pen. | Overlays of the mask on every thumbnail, tile counts of the old and new pipelines, and a stained-area estimate (HSV saturation > 0.05) on the same thumbnail. | `PlanTissueFilter` runs the segmenter on the tile plan and falls back below half coverage: it adds the stained area and everything at least 4 grey levels darker than the glass. Colour alone kept mostly pen ink on the pale IHC slides, and brightness alone flagged good Leica and Philips slides as failures, so colour decides and brightness only widens the fallback. No pen filter. Regenerated `tests/data/golden/`. Philips sparse TIFFs still fail: fastslide cannot read their empty tiles. |
| 2026-12-10 | M0.10 | The hash left out `max_window_size` as a speed knob, but it changes pixels. When the slide mpp differs from the spec mpp, wsi-patching resizes each read window with Lanczos, so tile pixels depend on where windows start. The tissue plan filter does not change this: `ReadWindowChunker` still places windows on a grid from the ROI origin. | Shrinking windows to the bounding box of their tiles changed 2131 of 4338 tiles on CMU-1 (mean abs diff about 4, max 224). `integration/test_oracle.py::test_window_size_changes_resampled_patches` shows it on a 0.499 mpp synthetic slide. | `max_window_size` is part of the hash. The default pipeline sets it to the value wsi-patching would pick, so features do not change. The golden dir was regenerated for the new hash. |
| 2026-12-10 | #14 | `uni2-h` and `resnet50-tv` ran in fp32 like their references, 5.6 and 2.5 times slower than fp16. bf16 was expected to be faster on H100s. | `benchmarks/precision/bench_precision.py` on all presets, RTX 4000 Ada: speed, min cosine to fp32 on 3000 PanNuke tiles, a tissue-type linear probe, inf and NaN counts, and the largest fp32 activation. fp16 kept min cosine >= 0.9995 and the same probe result everywhere. bf16 was no faster (same tensor core rate as fp16 on A100, H100 and Ada) and drifted more: min cosine 0.91 on `pathryoshka-b`, 0.74 with bf16 weights. The largest activation was 1175, far below the fp16 limit. | Every preset defaults to fp16 autocast with fp32 weights. `uni2-h` and `resnet50-tv` are `preset_version` 2. New `fp16-weights` precision, up to 25% faster on the smaller ViTs with the same drift, not on `h-optimus-1`. `bf16` and `bf16-weights` warn. The 0.999 parity rule stays. |
