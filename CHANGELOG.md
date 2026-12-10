# Changelog

## Unreleased

- `Embedder(preview="previews/{group}/{slide_id}.png")` and `wsi-embed run --preview` write a PNG per slide of the tiles kept and dropped, with wsi-patching's `SlidePreview`. Depend on `wsi-patching>=0.6.5`. `SlidePreview` stages are left out of the config hash.

- Depend on `wsi-patching>=0.6.4`, which has `PlanTissueFilter`. The default pipeline uses it with `fallback=True`, and `wsi_embed.engine.tissue` is gone: import `PlanTissueFilter` from `wsi_patching`. Tiles do not change, but the new `fallback` param changes the config hash, so dirs from earlier runs refuse to resume. With `keep_meta`, tiles carry a `segmenter_tissue_fraction` column.
- `uni2-h` and `resnet50-tv` run under fp16 autocast, not fp32, and their `preset_version` is 2. `uni2-h` is 5.6 times faster and `resnet50-tv` 2.5 times, with min cosine 0.9997 to fp32 and the same linear probe result. This changes their config hash, so their dirs from earlier runs refuse to resume.
- `precision="fp16-weights"` casts the weights to fp16, up to 25% faster than `fp16` on the smaller ViTs with the same drift. It is not faster on `h-optimus-1`.
- `precision="bf16"` and `"bf16-weights"` warn. They drift more than fp16 and are not faster.
- `benchmarks/precision/bench_precision.py` measures speed, drift and a linear probe for each precision and preset. `docs/precision.md` shows the results.

## 0.1.0 (2026-12-07)

- A gated model that this account cannot reach fails with a short message: log in with `hf auth login` if needed, request access at the linked model page, then try again. `wsi-embed download` prints it without a traceback, and `scripts/env_check.py` links the page for repos with no access.
- Docs: a Helios guide, a Patching and tissue page with the segmenter, its fallback and how to check it, install from GitHub until the PyPI release, and the quickstart and `examples/slurm_script.py` use the default patching.
- The config hash covers `max_window_size`, and the default pipeline sets it to `(5000 // tile_size) * tile_size`. When a slide is resampled to the spec mpp, tile pixels depend on where read windows start. This changes the config hash, so dirs from earlier runs refuse to resume. Features from the default pipeline do not change.
- `wsi-embed submit embed.py --gpus 8` (or `--gpus h100:8`): runs a Python script or a run config on SLURM as a job array, one GPU and shard per task, requeued on SIGTERM. `--cluster helios` (or `WSI_EMBED_CLUSTER=helios`) sets the partition and the CPUs and memory of each GPU type. Other clusters take a YAML file. It replaces `examples/slurm_array.sh`. `examples/slurm_script.py` shows such a script.
- `to_disk` reads its shard from the SLURM array and `srun` task when `RANK` and `WORLD_SIZE` are not set, and logs it. `python -m wsi_embed` runs the CLI.
- `Embedder` fails at once with the `download` command when `HF_HUB_OFFLINE` is set and preset weights are not cached, not only `wsi-embed run`.
- Repo scaffold, CI and check script.
- `scripts/env_check.py` environment probe.
- Synthetic slide test fixtures.
- Depend on `wsi-patching>=0.5.6` from PyPI instead of a git commit.
- `EncoderSpec` with validation and dict round-trip, `Encoder` protocol, `wrap()`, `check_encoder()` and CPU preprocessing.
- Encoder registry with `wsi_embed.encoders` entry points, `hf-hub:` models and the test-only `vit-tiny-random`.
- `EmbedConfig` with YAML round-trip, per-encoder `config_hash` and the default patching pipeline.
- CPU reference path in `tests/oracle.py`.
- Depend on `wsi-patching>=0.6.0`: producers run on their own CUDA streams and batches carry a `ready_event`.
- The default pipeline drops glass with `LowContrastBackgroundFilter` before `OtsuFilter()`. This changes the config hash.
- Depend on `wsi-patching>=0.6.1`: writers can wait on a consumer stream instead of the host.
- Engine parts: `Sink` stream writer, cross-slide `Batcher` and `Reassembler`, DLPack `as_nchw` and `model_input`, and a runtime with device pick, precision plans, warmup with a friendly out-of-memory error, and async device-to-host copies.
- `Embedder` with `embed()`, `embed_slide()` and `pipeline()`, and `SlideEmbedding`. Failed slides go to `Embedder.failed`.
- `patching=` takes a factory for any unsealed wsi-patching pipeline, and warns when its mpp or tile size differs from the spec.
- On-disk io: atomic per-slide HDF5 writer and reader with `lzf` and float16 or float32, stale temp cleanup, per-shard JSONL manifest with fsync per row, the resume planner `plan_work` with a config hash guard, a bounded `WriterThread`, and `FeatureDataset` with labels and nested-dim slicing on read.
- `Embedder.to_disk()`: resumable output with `run.yaml`, `config.yaml`, per-slide h5 and per-shard manifests, `retry_failed`, sharding by `shard="i/n"` or `RANK` and `WORLD_SIZE`, and graceful SIGTERM and SIGINT handling that exits with `EXIT_REQUEUE` (75).
- `wsi-embed` CLI with `run`, `status`, `verify`, `inspect` and `list-encoders [--verbose]`. `run` takes a YAML `--config` and flags, and slides as paths, globs or a CSV with `slide_id,path`. The progress line shows patches/s and failures.
- `to_disk` takes a mapping of `wsi_id` to path, and `run.yaml` lists every encoder in the dir.
- `register_encoder(..., spec=)` and `encoder_spec()` give a spec without loading the model.
- Frozen on-disk format, documented in `docs/format.md`, with a golden output dir in `tests/data/golden/`.
- `resnet50-tv` preset, pinned to a hub commit, and a parity harness in `tests/parity/`.
- Resizing in `preprocess` rounds to uint8 after the width pass and after the height pass, like PIL, so it matches reference transforms.
- `wsi-embed download` fetches pinned weights into the HF cache. With `HF_HUB_OFFLINE=1`, `run` fails before reading any slide if weights are missing, and prints the `download` command to run.
- Presets `uni2-h`, `virchow2`, `virchow2-cls`, `h-optimus-1`, `conch-v1.5` and `pathryoshka-b`, each pinned to a hub commit with a parity test against its reference.
- Bilinear and bicubic resizes in `preprocess` now give the same uint8 values as PIL, using PIL's fixed-point weights.
- `register_encoder(..., hub_files=)` limits `download` to the files a preset needs.
- `Embedder` takes several encoders and groups them by patching. Each group reads a slide once, and `to_disk` resumes per `(slide, encoder)`. `run.yaml` gains `groups`. `to_disk` now returns the output dir, not the encoder dir. `wsi-embed run` embeds all encoders in one run.
- `Embedder.timings` with `patching`, `preprocess`, `model:<encoder>` and `write` rows. `profile=True` adds a row per wsi-patching stage (`PatchExtractor`, `OtsuFilter`, ...) and prints them as a table at the end of a run. Needs `wsi-patching>=0.6.2`.
- `Embedder(compile=True)` and `wsi-embed run --compile` run each encoder under `torch.compile` at its fixed batch shape, compiled during warmup. `cuda_graphs=True` (`--cuda-graphs`) also replays each forward pass as a CUDA graph.
- Throughput benchmarks in `tests/benchmarks/` with results in `benchmarks/results/`: patches/s per preset and batch size, a multi-encoder group vs separate runs, and GPU busy % for a ViT-L at batch 512.
- Docs site with mkdocs-material: quickstart, CLI reference, encoders, presets, format, resume and SLURM, and extending. `scripts/gen_docs.py` writes the presets table from the registry, and `scripts/check.sh` fails when it is out of date or the docs do not build.
- Runnable examples in `examples/`: in-memory inference into a toy MIL head, a `to_disk` cohort, a custom encoder via `wrap()`, custom patching with ROIs, and a training loop over `FeatureDataset`.
- `examples/slurm_array.sh`: a SLURM job array with one GPU and shard per task, requeued on exit 75. Multi-GPU scaling benchmark in `tests/benchmarks/test_scaling.py` with SLURM scripts in `benchmarks/slurm/`.
- A signal no longer interrupts system calls in reader threads (an NVRTC header read on BeeGFS failed a slide), and failures after a signal are not recorded, so the slide reruns on resume.
- `verbosity_level` on `Embedder` and `--verbosity-level` on `run` set the wsi-patching log level.
- `docs/traceability.md` maps every claim in plan.md to the tests that prove it. `scripts/check_traceability.py` checks it in `scripts/check.sh`.
- Depend on `wsi-patching>=0.6.3`. The default pipeline keeps the tiles that its tissue segmenter (`tissue_seg_v5`) marks on a slide thumbnail, and drops background from the tile plan, so it is never read. It replaces `LowContrastBackgroundFilter`, `OtsuFilter` and `PenArtifactFilter`, which kept most of the glass on CMU-1 and dropped tissue as pen. When the segmenter covers less than half of the stained area, as on IHC, it warns and also keeps the stained area and everything darker than the glass. This changes the config hash and the golden output dir.
