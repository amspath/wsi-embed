# wsi-embed plan

## Goal

A fast library that patches whole slide images and embeds the patches with pathology foundation models. Built on top of [wsi-patching](https://github.com/amspath/wsi-patching-pipeline). Two first-class uses:

1. **Script / inference**: embed one or many slides in memory and hand the features to the next model.
2. **Dataset generation**: embed a cohort to disk with one or more encoders, crash-resumable, sharded over GPUs, ready for MIL training.

## Scope

In scope for v1: patch-level encoders that take an RGB tile and return one vector. Built-in presets, any timm hub model, and any user `nn.Module` that fits the contract.

Out of scope for v1: patch token outputs, slide-level encoders (TITAN, PRISM, GigaPath slide), multi-scale inputs, training, ONNX / TensorRT, zarr output. The encoder contract leaves room for tokens and slide encoders as extra methods later.

## Architecture

wsi-embed is a separate package that depends on `wsi-patching`. Inference runs in the consumer, not in a Stage.

wsi-patching runs one producer thread per slide, and all producers share the same Stage instances. A model inside a Stage would get small, ragged, per-slide batches from several threads at once. So:

```
producers (wsi-patching, N threads)            consumer (wsi-embed, 1 thread)
read -> tissue filter -> GPU patches  --queue-->  wait on batch ready_event (GPU side, host never blocks)
(one CUDA stream per producer)                     -> rebatch across slides to fixed B
                                                   -> GPU preprocess -> model(s) -> async D2H
                                                   -> reassemble per slide
                                                   -> yield SlideEmbedding / hand to writer thread
```

- wsi-embed attaches its own `StreamWriter` sink that yields raw `CollatedPatchBatch` objects with cupy arrays untouched.
- Each producer runs on its own CUDA stream, so patching keeps its speed while the model uses the GPU. Each batch carries a `ready_event`. The sink calls `batch.wait_ready(stream)` with the consumer's stream, so the model waits on the GPU, not the host.
- One thread calls the models. Fixed batch size, so `torch.compile` and CUDA graphs work.
- cupy to torch via DLPack, zero copy. Resize, normalize, dtype and `channels_last` run on GPU.
- Disk writes run in a separate writer thread with a bounded queue, so slow disks cause backpressure, not memory growth.

### Needed in wsi-patching (all non-breaking)

1. `EndOfStream(wsi_id=None)` carries the slide id, and `StreamWriterBase` gets an `on_slide_end(wsi_id)` hook that may yield items. Default is a no-op. **Blocking for M1.**
2. `CollatedPatchBatch` exposes the level-0 scale (downsample times resample factor), so coords map to level 0.
3. A `SlideFailed(wsi_id, error)` event reaches stream consumers, so the manifest can record failures.
4. Producers run on their own CUDA streams, with pinned uploads and few host syncs. Each batch carries a `ready_event` and `wait_ready(stream)`.

Items 1 to 3 shipped in wsi-patching 0.5.6, item 4 in 0.6.0 (amspath/wsi-patching-pipeline#92). wsi-embed needs `wsi-patching>=0.6.0`.

## Package layout

```
src/wsi_embed/
  __init__.py            Embedder, load_encoder, register_encoder, wrap, EncoderSpec, SlideEmbedding, FeatureDataset
  encoders/
    spec.py              EncoderSpec, Encoder protocol, wrap()
    registry.py          register / load / list, entry point group wsi_embed.encoders
    presets/             one module per preset family (uni, virchow, hoptimus, conch, pathryoshka, resnet)
    preprocess.py        GPU uint8 NHWC -> model input
  engine/
    embedder.py          Embedder: groups encoders, builds patching pipelines, runs inference
    sink.py              wsi-patching StreamWriter yielding raw batches and slide-end events
    batcher.py           cross-slide rebatching and per-slide reassembly
    runtime.py           device, autocast, compile, CUDA streams, warmup
    signals.py           SIGTERM / SIGINT graceful shutdown
  io/
    _h5.py               per-slide HDF5 writer and reader (private seam, no public Store protocol yet)
    manifest.py          per-shard JSONL manifest, resume, retry-failed
    writer.py            writer thread with a bounded queue: h5, then manifest row
    dataset.py           FeatureDataset
  config.py              EmbedConfig dataclasses, YAML round-trip, config hash
  cli.py                 tyro-generated CLI
tests/  unit/ integration/ parity/ benchmarks/
examples/
docs/
```

Tooling matches wsi-patching: Python >= 3.11, uv, hatch-vcs, ruff, ty, pytest, mkdocs-material. Extras: `[gpu]`, `[dev]`. Dependencies: `wsi-patching`, `torch`, `timm`, `huggingface_hub`, `h5py`, `pyyaml`, `tyro`.

## Encoders

### Contract

```python
@dataclass(frozen=True)
class EncoderSpec:
    name: str                          # registry name, also the output subdir
    embed_dim: int
    mpp: float                         # resolution to read at
    tile_size: int                     # px read from the slide
    input_size: int                    # model input px, GPU resize if different
    interpolation: str                 # resize mode for tile_size -> input_size
    center_crop: bool
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    autocast_dtype: torch.dtype | None # None means fp32
    nested_dims: tuple[int, ...] = ()  # Matryoshka sizes, validated on slice
    hub_repo: str | None = None
    hub_revision: str | None = None    # pinned commit
    preset_version: int = 1
    license: str = "unknown"
    gated: bool = False
    sources: dict[str, str] = field(default_factory=dict)  # field -> "card" | "official-code" | "trident" | "wsi-embed"

class Encoder(Protocol):
    spec: EncoderSpec
    def forward(self, x: Tensor) -> Tensor: ...    # (B,3,S,S) preprocessed -> (B,D)
    def preprocess(self, x: Tensor) -> Tensor: ... # optional override; input (B,3,H,W) uint8 on GPU
```

Weights stay fp32. The forward pass runs under `torch.autocast(spec.autocast_dtype)`, like the reference setups. A global `precision=` overrides this, including `"bf16-weights"` for speed.

### Registry

```python
load_encoder("uni2-h")                        # preset
load_encoder("hf-hub:org/model", spec=...)    # any timm hub model
wrap(my_module, spec=EncoderSpec(...))        # any nn.Module

@register_encoder("my-model")
def my_model() -> Encoder: ...
```

Third-party packages register through the `wsi_embed.encoders` entry point. Variants are separate names (`virchow2`, `virchow2-cls`), never kwargs, so the name in the output dir always identifies the features.

### Presets (v1)

Each preset copies its model's reference setup 1-on-1. Source order: model card, then official code, then TRIDENT. Each field records its source. Where no source gives an mpp, the default is 0.5 mpp, marked as `"wsi-embed"`.

| Preset | Read | Model input | Mean / std | Output | Autocast | Load |
|---|---|---|---|---|---|---|
| `uni2-h` | 256 px @ 0.5 mpp | 224, bilinear | ImageNet | 1536, CLS | none | timm hf-hub with card kwargs |
| `virchow2` | 224 px @ 0.5 mpp | 224, bicubic | ImageNet | 2560, CLS + mean of patch tokens (registers excluded) | fp16 | timm hf-hub, SwiGLUPacked, SiLU |
| `virchow2-cls` | as `virchow2` | as `virchow2` | ImageNet | 1280, CLS | fp16 | as `virchow2` |
| `h-optimus-1` | 224 px @ 0.5 mpp | 224, none | (0.707, 0.579, 0.704) / (0.212, 0.230, 0.178) | 1536, CLS | fp16 | timm hf-hub, no Bioptimus SDK |
| `conch-v1.5` | 512 px @ 0.5 mpp | 448, bilinear | ImageNet | 768, attentional pooler + LayerNorm | fp16 | own loader, native pos-embed grid |
| `pathryoshka-b` | 224 px @ 0.5 mpp (wsi-embed) | 224, bicubic | ImageNet | 768, CLS, nested 384/192/96/48 | fp16 | timm hf-hub |
| `resnet50-tv` | 256 px @ 0.5 mpp | 224, bilinear, antialias | ImageNet | 1024, layer3 + avg pool | none | timm `resnet50.tv_in1k` |

Exact values are confirmed against the gated configs during M3. Notes:

- All foundation-model presets are gated and CC-BY-NC-ND. ResNet50 is BSD-3.
- `conch-v1.5`: TRIDENT resamples the positional embedding 14x14 to 28x28 at runtime, which may lose information. Our loader builds the trunk at the checkpoint's native grid and is checked against TITAN's `return_conch()`. If the check fails, the preset is deferred.
- `h-optimus-1`: pin to the newest hub commit after reading what changed on 2026-11-26.
- Pathryoshka's card example slices `output[:48]`, which cuts the batch axis. The feature slice is `output[:, :48]`.

Hub revisions are pinned. Moving a pin or changing preprocessing bumps `preset_version`, is a minor release with a changelog entry, and changes the config hash.

## Patching

The default pipeline is built from the spec:

```python
WSIGrid(slides, resolution=spec.mpp, unit="mpp", fallback_mode="resample", use_gpu=True)
  .then(TilePlanner(tile_size=spec.tile_size, stride=spec.tile_size))
  .then(PlanTissueFilter())
  .then(ReadWindowChunker(max_window_size=5000 // spec.tile_size * spec.tile_size))
  .then(RegionReadAndBatch())
```

`PlanTissueFilter` runs wsi-patching's tissue segmenter (`tissue_seg_v5`, a U-Net++ on a slide thumbnail, Apache 2.0) once per slide and keeps tiles at least half covered by its mask. It works on the tile plan, so background tiles are never read, and gives the same tiles and pixels as `TissueSegmentationFilter` after the read. There is no pen filter: `PenArtifactFilter` dropped a third of the tissue tiles on clean H&E and all of them on trichrome.

The segmenter misses most tissue on some slides: IHC, and images with no glass in view. When its mask covers less than half of the stained area (HSV saturation above 0.05 on the same thumbnail), the filter warns and also keeps the stained area and every pixel at least 4 grey levels darker than the glass, so pale IHC tissue with little colour is kept too. The tissue filter is library-wide, not per model. Reading at a non-native mpp uses the wsi-patching default (Lanczos), recorded in `config.yaml`.

Any wsi-patching pipeline works. Pass an unsealed pipeline factory and wsi-embed adds the sink:

```python
emb = Embedder("uni2-h", patching=lambda slides: (
    WSIGrid(slides, resolution=0.5, unit="mpp", use_gpu=True)
    .then(AttachROIs(providers=[RectROIfromXMLProvider(xml_dir)]))
    .then(PatchExtractor(tile_size=256, stride=256))
    .then(TissueSegmentationFilter())
))
```

wsi-embed warns when the pipeline's mpp or tile size differs from the spec. `dry_run()` and `visualize_audit()` from wsi-patching work on the same pipeline for tuning.

## Multi-encoder runs

- Encoders are grouped by identical patching config (mpp, tile size, pipeline). Each group is one read pass, and groups run one after another. With 1-on-1 defaults, `uni2-h` and `resnet50-tv` share a group, `virchow2`, `h-optimus-1` and `pathryoshka-b` share another, and `conch-v1.5` runs alone.
- All models in a group stay on the GPU together, each with its own batch size. A warmup forward pass at full batch size runs before any slide is read, so out-of-memory fails in seconds. The error suggests a smaller batch or splitting encoders over runs.
- A `shared_grid=` override (one grid for all encoders, not 1-on-1) is a later option if reads dominate.

## UX

### Python

```python
from wsi_embed import Embedder

emb = Embedder("uni2-h")                                 # or Embedder(["uni2-h", "virchow2"])

se = emb.embed_slide("slide.svs")                        # raises on failure
logits = mil_model(se.features)

for se in emb.embed(slides, num_workers=4):              # completion order; ordered=True keeps input order
    predict(se)                                          # one SlideEmbedding per (slide, encoder)

emb.to_disk(slides, out_dir="features", num_workers=8)   # resumable
```

```python
@dataclass
class SlideEmbedding:
    wsi_id: str
    encoder: str
    features: Tensor        # (N, D)
    coords: np.ndarray      # (N, 2) level-0 px, top-left
    patch_size_level0: int
    meta: dict              # spec, versions, optional per-patch metadata columns
```

`Embedder` options: `device`, `batch_size` (per encoder allowed), `precision`, `compile`, `patching`, `keep_meta`, `progress`. Failed slides in `embed()` are skipped and collected in `emb.failed`.

### CLI

`tyro` generates the CLI from the `EmbedConfig` dataclasses, so every flag is a config field and YAML configs round-trip.

```bash
wsi-embed run --slides "data/*.svs" --encoders uni2-h virchow2 --out features/
wsi-embed run --config embed.yaml --shard 0/4        # or RANK / WORLD_SIZE from env
wsi-embed run --config embed.yaml --retry-failed
wsi-embed status features/
wsi-embed verify features/
wsi-embed download uni2-h virchow2                   # prefetch gated weights for offline nodes
wsi-embed list-encoders --verbose                    # license, gated, field sources
wsi-embed inspect features/uni2-h/h5/slide_a.h5
```

Slides can be a list, a glob, or a CSV with `slide_id,path`. `wsi_id` is the file stem unless the CSV gives one. Duplicate ids raise at startup. A run with missing weights in offline mode fails fast with the `download` command to run.

The CLI shows one progress line: slides done / total, patches/s, ETA, failures. Logging follows wsi-patching's `verbosity_level`. The run ends with per-encoder timings, plus the profiler table with `profile=True`.

### Training side

```python
ds = FeatureDataset("features/uni2-h", labels=label_map, dim=192)  # (features, coords, wsi_id[, label]) per slide
```

Minimal by design: no patch sampling, caching or collate logic.

## Output and resume

```
features/
  run.yaml                     encoders, groups, shards, package versions
  uni2-h/
    config.yaml                resolved config, preset_version, hub revision, license, config hash
    manifest.0.jsonl           one line per finished or failed slide: wsi_id, path, n_patches, status, seconds, error
    h5/slide_a.h5              features (N,D) float16, coords (N,2) int32, attrs: spec, mpp, patch_size_level0
  virchow2/
    ...
```

- The unit of completion is one `(slide, encoder)` pair. Each writes to a temp file, then renames it. The file existing means done.
- HDF5 follows CLAM / TRIDENT naming (`features`, `coords`). float16 by default, `--dtype float32` optional. No compression by default, `lzf` optional. Metadata columns only with `keep_meta=True`.
- Nested dims are never truncated on disk. Slice at read time.
- Resume: rerun the same command. Each slide reads once and runs only the encoders still missing it. Slides done for every encoder are skipped. A changed config hash for an encoder refuses to write into that encoder's dir.
- Crashes: SIGTERM / SIGINT stop new slides, finish slides already fully embedded, drop partial ones, flush manifests, and exit with a distinct code for SLURM requeue. Hard kills are safe through atomic renames. Each start removes stale temp files. Nothing is checkpointed within a slide.
- Failures: failed slides are recorded in the manifest and skipped. `--retry-failed` reruns them. A slide with zero patches after filtering is a success with an empty file and a warning.
- `verify` checks that every done file opens and matches its manifest row count.

## Performance

- Reading and filtering stay in wsi-patching (threads, GPU filters, one CUDA stream per producer).
- Fixed batch size across slide boundaries, last batch padded.
- Per-preset autocast, `channels_last`, optional `torch.compile` and CUDA graphs.
- Async D2H on a side stream into pinned host buffers.
- Multi-GPU: one process per GPU, slides sharded. Each shard writes its own manifest, so no locking.
- Profiling plugs into the wsi-patching profiler with extra `preprocess`, `model:<encoder>` and `write` rows.

Benchmarks in `tests/benchmarks`:

- patches/s per preset and batch size.
- Multi-GPU scaling on 1, 2 and 4 GPUs, from local NVMe and from network storage. Revisit in-process multi-GPU only if scaling drops below about 90% of linear while the disk is not the bottleneck.
- Multi-encoder group vs separate runs.
- Target: GPU busy > 90% for a ViT-L at batch 512 on local NVMe.

## Testing

- Unit: spec validation, registry and entry points, config hash, batcher reassembly with random batch sizes and interleaved slides, manifest resume logic, signal handling.
- Integration on a small synthetic TIFF (as wsi-patching does) with `vit-tiny-random` on CPU: `embed_slide` equals `to_disk` output, resume after a killed run gives identical files, partial multi-encoder resume runs only missing encoders, coords map back to the right tissue.
- Parity: each preset's GPU preprocessing and forward vs its reference transform on real tiles, cosine similarity >= 0.999. Needs gated weights, so it runs locally behind a marker before each release. A lab GPU runner with an `HF_TOKEN` can come later.
- GPU tests behind a marker.

## Milestones

1. **M0** Skeleton, `EncoderSpec`, registry, `wrap()`, config and hash, CPU path. Upstream wsi-patching changes 1 to 3.
2. **M1** Engine: sink, cross-slide batcher, GPU preprocessing, DLPack, `embed()` and `embed_slide()`.
3. **M2** `to_disk` with the `(slide, encoder)` format and layout, HDF5 writer thread, JSONL manifest, resume, signal handling, `verify`, CLI, `FeatureDataset`. The on-disk format is frozen here.
4. **M3** Presets with pinned revisions, parity tests, `download`, multi-encoder groups and their resume.
5. **M4** Benchmarks, sharding at scale, `torch.compile` and CUDA graphs, docs.
6. **Later** Patch tokens, slide-level encoders on top of `SlideEmbedding`, `shared_grid=`, zarr store, CI parity on a GPU runner.
