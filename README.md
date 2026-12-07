# wsi-embed

Patch whole slide images and embed the patches with pathology foundation models. Built on [wsi-patching](https://github.com/amspath/wsi-patching-pipeline).

wsi-embed reads a slide, keeps the tissue, cuts it into tiles and runs each tile through an encoder. You get one vector per tile, with its level-0 coordinates. Two uses come first:

- **Script / inference**: embed one or many slides in memory and hand the features to the next model.
- **Dataset generation**: embed a cohort to disk with one or more encoders, crash-resumable, sharded over GPUs, ready for MIL training.

Status: pre-release. The on-disk format is frozen. v0.1.0 is not on PyPI yet, so install from git.

## Features

- Presets that copy each model's reference setup: `uni2-h`, `virchow2`, `virchow2-cls`, `h-optimus-1`, `conch-v1.5`, `pathryoshka-b` and `resnet50-tv`. Each is pinned to a hub commit and checked against its reference (cosine >= 0.999).
- Any timm hub model (`hf-hub:org/model`) or any `nn.Module` through `wrap()`.
- Patching, tissue filtering and preprocessing on the GPU. One thread feeds the models fixed-size batches across slide boundaries, with optional `torch.compile` and CUDA graphs.
- Several encoders in one run. Encoders that read the slide the same way share one read pass.
- HDF5 output in CLAM / TRIDENT naming (`features`, `coords`). Resume per `(slide, encoder)`, sharding over processes, and a clean exit on SIGTERM for SLURM requeue.
- `FeatureDataset` for training on the stored features.
- Any [wsi-patching](https://github.com/amspath/wsi-patching-pipeline) pipeline, for example with ROIs or another tissue filter.

## Install

Needs Python 3.11 or newer.

```bash
pip install "wsi-embed[gpu] @ git+https://github.com/amspath/wsi-embed"
```

The `gpu` extra adds cupy (CUDA 12), so patching runs on the GPU. Without it, everything runs on the CPU.

The foundation-model presets are gated on Hugging Face. Accept each model's license on its hub page, set `HF_TOKEN`, and fetch the weights:

```bash
wsi-embed download uni2-h virchow2
```

## Quickstart

In a script:

```python
from wsi_embed import Embedder

emb = Embedder("uni2-h")
se = emb.embed_slide("slide.svs")
se.features  # (N, 1536) float32 tensor, one row per tile
se.coords    # (N, 2) level-0 px of each tile's top-left corner

for se in emb.embed(slides, num_workers=4):  # one SlideEmbedding per slide, in completion order
    score = mil_model(se.features)
```

A cohort to disk, with two encoders:

```bash
wsi-embed run --slides "data/*.svs" --encoders uni2-h virchow2 --out features/
wsi-embed status features/
```

Rerun the same command after a crash and it embeds only what is missing.

On a SLURM cluster, put the `to_disk` call in a script, with your slides and your own patching if you like, and submit it over 8 GPUs:

```bash
wsi-embed submit embed.py --gpus 8 --time 08:00:00 --partition gpu
wsi-embed submit embed.py --cluster helios --gpus 2g.24gb:8   # partition, CPUs and memory for Helios
```

Each GPU embeds its own share of the slides, and a task that hits its time limit is requeued and resumes. See [Resume and SLURM](docs/resume.md).

Then train on the features:

```python
from wsi_embed import FeatureDataset

ds = FeatureDataset("features/uni2-h", labels=label_map)  # (features, coords, wsi_id, label) per slide
```

Runnable versions of these are in [examples/](examples/README.md). They run on the CPU with a tiny random model and synthetic slides, so they need no GPU and no download.

## Documentation

The docs are in [docs/](docs/index.md). Build and view them with `uv run mkdocs serve`.

- [Quickstart](docs/quickstart.md): `Embedder` options, `embed`, `to_disk` and `FeatureDataset`.
- [CLI reference](docs/cli.md): `run`, `submit`, `status`, `verify`, `inspect`, `list-encoders` and `download`.
- [Encoders](docs/encoders.md) and [presets](docs/presets.md): the encoder contract and each preset's settings.
- [On-disk format](docs/format.md): the files `to_disk` writes.
- [Resume and SLURM](docs/resume.md): a script on many GPUs with `submit`, crashes, requeues and sharding.
- [Extending](docs/extending.md): your own encoders, entry points and custom patching.
- [Architecture](docs/architecture.md): a short tour of the code.

[plan.md](plan.md) holds the design and [steps.md](steps.md) the build order and status.

## License

MIT, see [LICENSE](LICENSE). The model weights have their own licenses: the foundation-model presets are CC-BY-NC-ND-4.0, `resnet50-tv` is BSD-3-Clause. `wsi-embed list-encoders --verbose` shows them.
