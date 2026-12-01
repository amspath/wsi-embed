# How wsi-embed is built

A 3 minute tour. Read this before you touch the code. [plan.md](../plan.md) has the full design and [steps.md](../steps.md) has the build order and status.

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

**Patching pipeline**: a wsi-patching pipeline. By default it is built from the spec: read at `spec.mpp`, cut a grid of `spec.tile_size` tiles, drop background with Otsu, drop pen marks. You can pass your own pipeline instead.

**Config hash**: a short hash of everything that changes the numbers on disk. That is the spec (minus license and sources), the patching pipeline, precision and output dtype. Batch size, workers and paths do not count. A run refuses to write into an output folder made with a different hash.

**Oracle**: [tests/oracle.py](../tests/oracle.py) is a slow, plain CPU version of the whole path. The fast engine is tested against it. It stays for the life of the project.

## Data flow

```
slides -> wsi-patching producers (one thread per slide)
       -> sink (raw patch batches + slide end / failed events)
       -> batcher (fixed batch size across slides)
       -> preprocess -> model -> copy to CPU
       -> reassemble per slide -> SlideEmbedding, or the writer thread -> HDF5 + manifest
```

Only one thread calls the models, always with the same batch size. That keeps the GPU busy and makes `torch.compile` work.

## Where things live

Status: **built** means it exists now. **Planned** means it is an empty file waiting for its step.

| Module | What it holds | Status |
|---|---|---|
| `encoders/spec.py` | `EncoderSpec`, `Encoder`, `wrap()`, `check_encoder()` | built |
| `encoders/preprocess.py` | resize, center crop, normalize | built (CPU), GPU in M1.3 |
| `encoders/registry.py` | `register_encoder`, `load_encoder`, `list_encoders` | built |
| `encoders/presets/` | one module per model family, imported on first registry use | `vit-tiny-random` only; real presets in M3 |
| `config.py` | `EmbedConfig` (YAML), `describe_pipeline()`, `config_hash()` | built |
| `engine/embedder.py` | `default_pipeline()`; later `Embedder` | partly built, M1.5 |
| `engine/sink.py` | wsi-patching writer that yields raw batches and slide events | M1.1 |
| `engine/batcher.py` | cross-slide batching and per-slide reassembly | M1.2 |
| `engine/runtime.py` | device, precision, warmup, async copies | M1.4 |
| `engine/signals.py` | clean stop on SIGTERM / SIGINT | M2.5 |
| `io/_h5.py` | one HDF5 file per slide and encoder | M2.1 |
| `io/manifest.py` | JSONL log of done and failed slides, resume planning | M2.2 |
| `io/dataset.py` | `FeatureDataset` for training | M2.8 |
| `cli.py` | `wsi-embed` command | stub, M2.7 |

## Tests

- `tests/unit`: fast, pure logic. `tests/integration`: real pipelines on small synthetic slides from [tests/conftest.py](../tests/conftest.py).
- All CPU tests use `vit-tiny-random`: a tiny ViT with fixed random weights, 64 px tiles, no download.
- Markers: `gpu`, `gated` (needs gated Hugging Face weights), `slow`, `benchmark`, `multigpu`. By default `gated`, `slow`, `benchmark` and `multigpu` tests are left out, and `gpu` tests run only when a GPU is found.
- `./scripts/check.sh` runs lint, format, types and both test folders. It must pass before every PR.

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
