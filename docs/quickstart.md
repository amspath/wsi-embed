# Quickstart

## A cohort to disk

Embed a cohort with two encoders and the default patching, written out. Put the `to_disk` call in a script, `embed.py`:

```python
from glob import glob

from wsi_patching import PlanTissueFilter, ReadWindowChunker, RegionReadAndBatch, TilePlanner, WSIGrid

from wsi_embed import Embedder

slides = sorted(glob("/data/cohort/*.svs"))


def patching(paths):
    return (
        WSIGrid(paths, resolution=0.5, unit="mpp", fallback_mode="resample", use_gpu=True)
        .then(TilePlanner(tile_size=224, stride=224))
        .then(PlanTissueFilter(fallback=True))
        .then(ReadWindowChunker(max_window_size=4928))
        .then(RegionReadAndBatch())
    )


# This is the default pipeline. Omit patching= to get the same result.
emb = Embedder(["virchow2", "h-optimus-1"], patching=patching)
emb.to_disk(slides, "/scratch/features", num_workers=8)
```

`patching` reads at 0.5 mpp in 224 px tiles, as both presets do, and keeps the tiles the tissue segmenter marks on a thumbnail. Background is never read. It takes any [wsi-patching](https://github.com/amspath/wsi-patching-pipeline) pipeline. Without `patching=`, each encoder builds this pipeline from its own preset. To check what is kept, or to use ROIs or your own filter, see [Patching and tissue](patching.md).

This writes one HDF5 file per slide and encoder, under `/scratch/features/<encoder>/h5/`.

On a SLURM cluster, submit it over 6 GPUs:

```bash
wsi-embed submit embed.py --cluster helios --gpus 2g.24gb:6 --time 08:00:00
```

Each GPU embeds its own share of the slides, and a task that hits its time limit is requeued and resumes. `--cluster helios` sets the partition, CPUs and memory for Helios. The [Helios guide](helios.md) walks through it from the start.

On a local GPU, run it directly:

```bash
python embed.py
```

Rerun the same command after a crash and it embeds only what is missing. `wsi-embed status /scratch/features` shows the progress. Without a script, `wsi-embed run` does the same from the command line:

```bash
wsi-embed run --slides "/data/cohort/*.svs" --encoders virchow2 h-optimus-1 --out /scratch/features
```

See the [CLI reference](cli.md), the [format](format.md) and [Resume and SLURM](resume.md).

## In a script

To skip the disk and feed the features to a MIL model:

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
| `precision` | `auto` | `auto` uses each preset's autocast. `fp32`, `fp16`, `bf16`, `fp16-weights` or `bf16-weights`. See [precision](encoders.md#precision). |
| `patching` | from the spec | A factory for your own wsi-patching pipeline. See [Patching and tissue](patching.md). |
| `keep_meta` | `False` | Keep per-tile metadata columns from the pipeline. |
| `preview` | `None` | Path template with `{slide_id}` and `{group}` for a PNG per slide of what was patched. See [Patching and tissue](patching.md#previews). |
| `progress` | `True` | Show a progress bar. |
| `profile` | `False` | Print a table of time per stage at the end of a run. |
| `compile` | `False` | Run each encoder under `torch.compile`. |
| `cuda_graphs` | `False` | Also replay each forward pass as a CUDA graph. Implies `compile`. |
| `verbosity_level` | `WARNING` | wsi-patching log level. |

## Train on the features

```python
from torch.utils.data import DataLoader
from wsi_embed import FeatureDataset

ds = FeatureDataset("/scratch/features/virchow2", labels=label_map)
for features, coords, wsi_id, label in DataLoader(ds, batch_size=1, shuffle=True):
    ...
```

Each item is one slide: `(features, coords, wsi_id)`, plus `label` when you pass `labels`. For a Matryoshka encoder, `dim=` reads only the first `dim` features from disk, for example `FeatureDataset("/scratch/features/pathryoshka-b", dim=192)`. `FeatureDataset` does no tile sampling, caching or collate logic.
