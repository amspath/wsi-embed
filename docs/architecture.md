# How wsi-embed is built

A 3 minute tour. Read this before you touch the code. [plan.md](https://github.com/amspath/wsi-embed/blob/main/plan.md) has the full design and [steps.md](https://github.com/amspath/wsi-embed/blob/main/steps.md) has the build order and status.

## What it does

wsi-embed takes whole slide images, cuts them into patches, and runs each patch through an image model (an "encoder"). The result is one vector per patch. You use it in two ways:

- **In memory**: embed a slide and pass the features straight to the next model.
- **To disk**: embed a cohort into HDF5 files, one per slide and encoder. Runs can resume after a crash and split over GPUs.

Reading, tissue filtering and patching come from [wsi-patching](https://github.com/amspath/wsi-patching-pipeline). wsi-embed adds the models, the inference loop and the disk format.

## Core concepts

**`EncoderSpec`**: a frozen dataclass that says everything about how an encoder sees a slide. Resolution to read at (`mpp`), tile size, model input size, resize mode, mean and std, autocast dtype, output size, and where the weights live. Each field can record its source (model card, official code, TRIDENT, or our own choice). The spec is the single source of truth for patching and preprocessing.

**`Encoder`**: the model contract. Anything with a `spec`, a `preprocess(x)` (uint8 tiles to model input) and a `forward(x)` (model input to `(B, D)` features). Call it as `enc(x)`, not `enc.forward(x)`, so PyTorch hooks run.

**`wrap(module, spec)`**: turns any `nn.Module` into an `Encoder`. It adds the default preprocessing and puts the module in eval mode.

**Registry**: encoders have names. `load_encoder("uni2-h")` builds a preset. `load_encoder("hf-hub:org/model", spec=...)` builds any timm hub model. `@register_encoder("name")` adds your own, and other packages can add theirs through the `wsi_embed.encoders` entry point. Variants get their own names (`virchow2`, `virchow2-cls`), so a name always identifies the features.

**Patching pipeline**: a wsi-patching pipeline. By default it is built from the spec (`default_pipeline` in `engine/embedder.py`): read at `spec.mpp`, plan a grid of `spec.tile_size` tiles, keep the tiles a tissue segmenter marks on a slide thumbnail, then read only those. You can pass your own pipeline instead. See [Patching and tissue](patching.md).

**`PlanTissueFilter`** (`engine/tissue.py`): a wsi-patching `Stage` on the tile plan. It runs wsi-patching's segmenter once per slide on a thumbnail, and drops tiles less than half covered by the mask. When the mask covers less than half of the stained area, it warns and adds the stained and dark areas. Because it works on the plan, background tiles are never read.

**Config hash**: a short hash of everything that changes the numbers on disk. That is the spec (minus license and sources), the patching pipeline, precision and output dtype. Batch size, workers and paths do not count. A run refuses to write into an output folder made with a different hash.

**`Embedder`**: the entry point. `Embedder("uni2-h").embed_slide(path)` gives a `SlideEmbedding`: features, level-0 coords and metadata for one slide and encoder. `embed(slides)` yields one per slide and encoder and collects failures in `emb.failed`. `emb.pipeline(slides)` returns the patching pipeline, so `dry_run()` shows what will be read.

**Groups**: `Embedder(["uni2-h", "virchow2", "resnet50-tv"])` groups encoders by patching (mpp, tile size, pipeline) in `emb.groups`. Each group reads every slide once and feeds each batch to all its encoders, each with its own batch size. Groups run one after another, and only the running group's models sit on the GPU. `emb.timings` holds seconds per row (`patching`, `preprocess`, `model:<encoder>`, `write`), and `profile=True` adds a row per wsi-patching stage and prints them as a table.

**`to_disk`**: `emb.to_disk(slides, out_dir)` writes `run.yaml`, then `<encoder>/config.yaml`, one `h5/<wsi_id>.h5` per slide and a `manifest.<shard>.jsonl` row per finished or failed slide. A file that exists is done, so a rerun only embeds what is missing: a slide is read once and runs only the encoders still missing it. Each process takes the shard `sorted(wsi_ids)[i::n]`, from `shard="i/n"`, `RANK` and `WORLD_SIZE`, or the SLURM task. On SIGTERM or SIGINT it stops reading, writes the slides already embedded and exits with 75, so SLURM can requeue it.

**CLI**: `wsi-embed run --slides "data/*.svs" --encoders uni2-h virchow2 --out features/` calls `to_disk` once with all encoders. Every flag is an `EmbedConfig` field, and `--config embed.yaml` loads the same fields from YAML. `submit` runs a script or config as a SLURM array, one GPU and shard per task (`slurm.py`). `status`, `verify` and `inspect` read an output dir. The files are described in [format.md](format.md).

**Oracle**: [tests/oracle.py](https://github.com/amspath/wsi-embed/blob/main/tests/oracle.py) is a slow, plain CPU version of the whole path. The fast engine is tested against it. It stays for the life of the project.

## Data flow

```
slides -> wsi-patching producers (one thread and one CUDA stream per slide: plan tiles, drop background, read, upload)
       -> queue of patch batches, each with a ready event
consumer thread (one):
       -> sink: make the model stream wait on the ready event, rebatch to a fixed size across slides
       -> preprocess -> model -> async copy to CPU
       -> reassemble per slide -> SlideEmbedding, or the writer thread -> HDF5 + manifest
```

The producers and the model each run on their own CUDA stream, so patching keeps its speed while the model uses the GPU. The handoff is a GPU-side wait on each batch's ready event, so the consumer thread never blocks on patching. The sink and the batcher are one stage in the consumer thread. They are separate modules only so the batching logic can be tested without slides.

Only one thread calls the models, always with the same batch size. That keeps the GPU busy and makes `torch.compile` work. `compile=True` compiles each encoder once, at its batch shape, during warmup. The last batch is padded, so nothing recompiles. `cuda_graphs=True` also records the forward pass as a CUDA graph and copies each output, since the next replay overwrites it.

## Where the code is

| Module | What it holds |
|---|---|
| `engine/embedder.py` | `Embedder`, `SlideEmbedding`, `default_pipeline`, grouping, `to_disk`. |
| `engine/tissue.py` | `PlanTissueFilter` and its fallback masks. |
| `engine/sink.py` | The wsi-patching sink that hands batches and slide events to the consumer. |
| `engine/batcher.py` | Fixed-size batches across slides, and per-slide reassembly. |
| `engine/runtime.py` | Device pick, precision plans, `torch.compile`, warmup, async device-to-host copies, timings. |
| `engine/signals.py` | SIGTERM and SIGINT handling, exit code 75. |
| `encoders/spec.py` | `EncoderSpec`, the `Encoder` protocol, `wrap()`, `check_encoder()`. |
| `encoders/preprocess.py` | GPU resize, crop and normalize, matching PIL. |
| `encoders/registry.py` | Names, entry points, `hf-hub:` models, `download`. |
| `encoders/presets/` | One module per model family. |
| `io/_h5.py`, `io/manifest.py`, `io/writer.py` | Atomic h5 files, manifests and the resume planner, the writer thread. |
| `io/dataset.py` | `FeatureDataset`. |
| `config.py` | `EmbedConfig`, sharding from the environment, `config_hash`. |
| `cli.py`, `slurm.py`, `clusters/` | The `wsi-embed` command, `submit` and the cluster configs. |

Tests live in `tests/unit`, `tests/integration`, `tests/parity` (gated weights) and `tests/benchmarks`. Run `./scripts/check.sh` before a PR: it lints, type checks, runs the tests and builds the docs.

## Adding an encoder

```python
from wsi_embed import EncoderSpec, register_encoder, wrap

@register_encoder("my-model")
def my_model():
    spec = EncoderSpec(name="my-model", embed_dim=768, mpp=0.5, tile_size=224, input_size=224,
                       interpolation="none", center_crop=False, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                       autocast_dtype=None)
    return wrap(build_my_module(), spec)
```

Check it with `check_encoder(load_encoder("my-model"))`. It runs one dummy batch and fails with a clear message if the output shape is wrong.
