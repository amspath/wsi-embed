# Quickstart

## In a script

```python
from wsi_embed import Embedder

emb = Embedder("uni2-h")
se = emb.embed_slide("slide.svs")
se.features  # (N, 1536) float32 tensor, one row per tile
se.coords    # (N, 2) level-0 px of each tile's top-left corner
```

`embed_slide` raises if the slide fails. For many slides, use `embed`. It yields one `SlideEmbedding` per slide and encoder, in completion order, while the next slides are read:

```python
for se in emb.embed(slides, num_workers=4):  # ordered=True keeps input order
    score = mil_model(se.features)

print(emb.failed)  # wsi_id -> error, for slides that failed
```

`SlideEmbedding` holds `wsi_id`, `encoder`, `features`, `coords`, `patch_size_level0` and `meta` (spec, patching, versions).

`Embedder` options:

| Option | Default | Meaning |
|---|---|---|
| `device` | CUDA if available, else CPU | Where the models run. Patching runs on the GPU when the device is CUDA. |
| `batch_size` | 256 | Model batch size, an int or a dict by encoder name. |
| `precision` | `auto` | `auto` uses each preset's autocast. `fp32`, `fp16`, `bf16`, or `bf16-weights` for speed. |
| `patching` | from the spec | A factory for your own wsi-patching pipeline. See [Extending](extending.md). |
| `keep_meta` | `False` | Keep per-tile metadata columns from the pipeline. |
| `progress` | `True` | Show a progress bar. |
| `profile` | `False` | Print a table of time per stage at the end of a run. |
| `compile` | `False` | Run each encoder under `torch.compile`. |
| `cuda_graphs` | `False` | Also replay each forward pass as a CUDA graph. Implies `compile`. |
| `verbosity_level` | `WARNING` | wsi-patching log level. |

## A cohort to disk

```python
emb = Embedder(["uni2-h", "virchow2"])
emb.to_disk(slides, out_dir="features", num_workers=8)
```

This writes one HDF5 file per slide and encoder, under `features/<encoder>/h5/`. Rerun the same call after a crash and it embeds only what is missing. The same from the command line:

```bash
wsi-embed run --slides "data/*.svs" --encoders uni2-h virchow2 --out features/
```

To run a script like this on many GPUs of a SLURM cluster, one shard per GPU:

```bash
wsi-embed submit embed.py --gpus 8 --time 08:00:00
```

See the [CLI reference](cli.md), the [format](format.md) and [Resume and SLURM](resume.md).

## Train on the features

```python
from torch.utils.data import DataLoader
from wsi_embed import FeatureDataset

ds = FeatureDataset("features/uni2-h", labels=label_map)
for features, coords, wsi_id, label in DataLoader(ds, batch_size=1, shuffle=True):
    ...
```

Each item is one slide: `(features, coords, wsi_id)`, plus `label` when you pass `labels`. For a Matryoshka encoder, `dim=` reads only the first `dim` features from disk, for example `FeatureDataset("features/pathryoshka-b", dim=192)`. `FeatureDataset` does no tile sampling, caching or collate logic.
