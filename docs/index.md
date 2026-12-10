# wsi-embed

Patch whole slide images and embed the patches with pathology foundation models. Built on [wsi-patching](https://github.com/amspath/wsi-patching-pipeline).

wsi-embed reads a slide, keeps the tissue, cuts it into tiles and runs each tile through an encoder. You get one vector per tile, with its level-0 coordinates. Two uses come first:

- **Script / inference**: embed one or many slides in memory and hand the features to the next model.
- **Dataset generation**: embed a cohort to disk with one or more encoders, crash-resumable, sharded over GPUs, ready for MIL training.

Status: alpha. The on-disk format is frozen.

## Install

wsi-embed is not on PyPI yet. Install it from GitHub:

```bash
uv add "wsi-embed[gpu] @ git+https://github.com/amspath/wsi-embed"
```

Python 3.11 or newer. The `gpu` extra adds cupy for CUDA 12, so patching runs on the GPU. Without it, everything runs on the CPU, which is fine for tests and small slides.

On Helios, start with the [Helios guide](helios.md).

## Where to go next

- [Helios guide](helios.md): from zero to features on Helios, step by step.
- [Quickstart](quickstart.md): a cohort to disk, on SLURM or a local GPU, and a slide in a script.
- [Patching and tissue](patching.md): the default pipeline, the tissue segmenter, checking what is read, and your own pipeline.
- [CLI reference](cli.md): every `wsi-embed` command.
- [Encoders](encoders.md) and [presets](presets.md): which models there are and how they read a slide.
- [On-disk format](format.md): what `to_disk` writes.
- [Resume and SLURM](resume.md): a script on many GPUs with `submit`, crashes, requeues and sharding.
- [Extending](extending.md): your own encoder and entry points.
- [Examples](https://github.com/amspath/wsi-embed/tree/main/examples): runnable scripts for each use.
