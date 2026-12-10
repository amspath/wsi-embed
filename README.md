# wsi-embed

Patch whole slide images and embed the patches with pathology foundation models. Built on [wsi-patching](https://github.com/amspath/wsi-patching-pipeline).

wsi-embed reads a slide, keeps the tissue, cuts it into tiles and runs each tile through an encoder. You get one vector per tile, with its level-0 coordinates. Two uses come first:

- **Script / inference**: embed one or many slides in memory and hand the features to the next model.
- **Dataset generation**: embed a cohort to disk with one or more encoders, crash-resumable, sharded over GPUs, ready for MIL training.

Status: alpha. The on-disk format is frozen.

## Features

- Presets that copy each model's reference setup: `uni2-h`, `virchow2`, `virchow2-cls`, `h-optimus-1`, `conch-v1.5`, `pathryoshka-b` and `resnet50-tv`. Each is pinned to a hub commit and checked against its reference (cosine >= 0.999).
- Any timm hub model (`hf-hub:org/model`) or any `nn.Module` through `wrap()`.
- Tissue detection with wsi-patching's tissue segmenter on a slide thumbnail. Background tiles are dropped before they are read. When the segmenter misses tissue, as on some IHC slides, it warns and falls back to the stained area.
- Patching and preprocessing on the GPU. One thread feeds the models fixed-size batches across slide boundaries, with optional `torch.compile` and CUDA graphs.
- Several encoders in one run. Encoders that read the slide the same way share one read pass.
- HDF5 output in CLAM / TRIDENT naming (`features`, `coords`). Resume per `(slide, encoder)`, sharding over processes, and a clean exit on SIGTERM for SLURM requeue.
- `wsi-embed submit` runs a script as a SLURM job array, one GPU per task, with a built-in config for Helios.
- `FeatureDataset` for training on the stored features.
- Any [wsi-patching](https://github.com/amspath/wsi-patching-pipeline) pipeline, for example with ROIs.

## Install

Needs Python 3.11 or newer and, for the GPU, CUDA 12. wsi-embed is not on PyPI yet. Install it from GitHub:

```bash
uv add "wsi-embed[gpu] @ git+https://github.com/amspath/wsi-embed"
```

or with pip:

```bash
pip install "wsi-embed[gpu] @ git+https://github.com/amspath/wsi-embed"
```

The `gpu` extra adds cupy, so patching runs on the GPU. Without it, everything runs on the CPU.

The foundation-model presets are gated on Hugging Face. Accept each model's license on its hub page, log in with `hf auth login` (or set `HF_TOKEN`), and fetch the weights:

```bash
wsi-embed download uni2-h virchow2
```

On Helios, follow the [Helios guide](https://amspath.github.io/wsi-embed/helios/).

## Quickstart

Embed a cohort to disk with two encoders and the default patching, written out. Put the `to_disk` call in a script, `embed.py`:

```python
from glob import glob

from wsi_patching import ReadWindowChunker, RegionReadAndBatch, TilePlanner, WSIGrid

from wsi_embed import Embedder
from wsi_embed.engine.tissue import PlanTissueFilter

slides = sorted(glob("/data/cohort/*.svs"))


def patching(paths):
    return (
        WSIGrid(paths, resolution=0.5, unit="mpp", fallback_mode="resample", use_gpu=True)
        .then(TilePlanner(tile_size=224, stride=224))
        .then(PlanTissueFilter())
        .then(ReadWindowChunker(max_window_size=4928))
        .then(RegionReadAndBatch())
    )


# This is the default pipeline. Omit patching= to get the same result.
emb = Embedder(["virchow2", "h-optimus-1"], patching=patching)
emb.to_disk(slides, "/scratch/features", num_workers=8)
```

`patching` reads at 0.5 mpp in 224 px tiles, as both presets do, and keeps the tiles the tissue segmenter marks on a thumbnail. Background is never read. It takes any [wsi-patching](https://github.com/amspath/wsi-patching-pipeline) pipeline. To check what is kept, or to use ROIs or your own filter, see [Patching and tissue](https://amspath.github.io/wsi-embed/patching/).

On a SLURM cluster, submit it over 6 GPUs:

```bash
wsi-embed submit embed.py --cluster helios --gpus 2g.24gb:6 --time 08:00:00
```

Each GPU embeds its own share of the slides, and a task that hits its time limit is requeued and resumes. `--cluster helios` sets the partition, CPUs and memory for Helios. See [Resume and SLURM](https://amspath.github.io/wsi-embed/resume/).

On a local GPU, run it directly:

```bash
python embed.py
```

Rerun the same command after a crash and it embeds only what is missing. `wsi-embed status /scratch/features` shows the progress.

To skip the disk and feed the features to a MIL model in a script:

```python
from wsi_embed import Embedder

emb = Embedder("uni2-h")
se = emb.embed_slide("slide.svs")
se.features  # (N, 1536) float32 tensor, one row per tile
se.coords    # (N, 2) level-0 px of each tile's top-left corner

for se in emb.embed(slides, num_workers=4):  # one SlideEmbedding per slide, in completion order
    score = mil_model(se.features)
```

To train on the features on disk:

```python
from wsi_embed import FeatureDataset

ds = FeatureDataset("/scratch/features/virchow2", labels=label_map)  # (features, coords, wsi_id, label) per slide
```

Runnable versions of these are in [examples/](https://github.com/amspath/wsi-embed/tree/main/examples). They run on the CPU with a tiny random model and synthetic slides, so they need no GPU and no download.

## Documentation

The docs are at [amspath.github.io/wsi-embed](https://amspath.github.io/wsi-embed/).

- [Helios guide](https://amspath.github.io/wsi-embed/helios/): from zero to features on Helios, step by step.
- [Quickstart](https://amspath.github.io/wsi-embed/quickstart/): `Embedder` options, `embed`, `to_disk` and `FeatureDataset`.
- [Patching and tissue](https://amspath.github.io/wsi-embed/patching/): the default pipeline, the tissue segmenter, checking what is read, and your own pipeline.
- [CLI reference](https://amspath.github.io/wsi-embed/cli/): `run`, `submit`, `status`, `verify`, `inspect`, `list-encoders` and `download`.
- [Encoders](https://amspath.github.io/wsi-embed/encoders/) and [presets](https://amspath.github.io/wsi-embed/presets/): the encoder contract and each preset's settings.
- [On-disk format](https://amspath.github.io/wsi-embed/format/): the files `to_disk` writes.
- [Resume and SLURM](https://amspath.github.io/wsi-embed/resume/): a script on many GPUs with `submit`, crashes, requeues and sharding.
- [Extending](https://amspath.github.io/wsi-embed/extending/): your own encoders and entry points.
- [Architecture](https://amspath.github.io/wsi-embed/architecture/): a short tour of the code.

[plan.md](https://github.com/amspath/wsi-embed/blob/main/plan.md) holds the design and [steps.md](https://github.com/amspath/wsi-embed/blob/main/steps.md) the build order and status.

## License

MIT, see [LICENSE](https://github.com/amspath/wsi-embed/blob/main/LICENSE). The model weights have their own licenses: the foundation-model presets are CC-BY-NC-ND-4.0, `resnet50-tv` is BSD-3-Clause. `wsi-embed list-encoders --verbose` shows them. The tissue segmenter's weights ship with wsi-patching under Apache 2.0.
