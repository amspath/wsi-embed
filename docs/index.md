# wsi-embed

Patch whole slide images and embed the patches with pathology foundation models. Built on [wsi-patching](https://github.com/amspath/wsi-patching-pipeline).

wsi-embed reads a slide, keeps the tissue, cuts it into tiles and runs each tile through an encoder. You get one vector per tile, with its level-0 coordinates. Two uses come first:

- **Script / inference**: embed one or many slides in memory and hand the features to the next model.
- **Dataset generation**: embed a cohort to disk with one or more encoders, crash-resumable, sharded over GPUs, ready for MIL training.

## Install

```bash
pip install "wsi-embed[gpu] @ git+https://github.com/amspath/wsi-embed"
```

Python 3.11 or newer. v0.1.0 is not on PyPI yet, so install from git. The `gpu` extra adds cupy, so patching runs on the GPU. Without it, everything runs on the CPU, which is fine for tests and small slides.

## Where to go next

- [Quickstart](quickstart.md): embed a slide in a script, and a cohort to disk.
- [CLI reference](cli.md): every `wsi-embed` command.
- [Encoders](encoders.md) and [presets](presets.md): which models there are and how they read a slide.
- [On-disk format](format.md): what `to_disk` writes.
- [Resume and SLURM](resume.md): crashes, requeues and sharding.
- [Extending](extending.md): your own encoder, entry points and custom patching.
- [Examples](https://github.com/amspath/wsi-embed/tree/main/examples): runnable scripts for each use.
- [Contributing](contributing.md): set up, checks and workflow.
