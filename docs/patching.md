# Patching and tissue

wsi-embed uses [wsi-patching](https://github.com/amspath/wsi-patching-pipeline) to read slides, find tissue and cut it into tiles. This page shows what the default does, how to check it on your slides, and how to change it.

## The default pipeline

Each encoder's spec sets the resolution and tile size. With no `patching=`, wsi-embed builds this pipeline per encoder group:

```python
WSIGrid(slides, resolution=spec.mpp, unit="mpp", fallback_mode="resample")
    .then(TilePlanner(tile_size=spec.tile_size, stride=spec.tile_size))
    .then(PlanTissueFilter(fallback=True))
    .then(ReadWindowChunker(max_window_size=5000 // spec.tile_size * spec.tile_size))
    .then(RegionReadAndBatch())
```

1. `WSIGrid` reads at the spec's mpp. When no pyramid level is within 5% of it, it reads a sharper level and resamples with Lanczos.
2. `TilePlanner` plans a grid of `tile_size` tiles with no overlap.
3. `PlanTissueFilter` runs the tissue segmenter on a slide thumbnail and keeps the tiles that are at least half tissue. It works on the plan, so background tiles are never read.
4. `ReadWindowChunker` merges the kept tiles into read windows of about 5000 px.
5. `RegionReadAndBatch` reads the windows and cuts them into tiles. Tiles past the slide edge are padded with zeros.

Patching runs on the GPU when the encoders run on CUDA, and on the CPU otherwise.

## The tissue segmenter

`PlanTissueFilter` (in wsi-patching since 0.6.4) uses `tissue_seg_v5`, a U-Net++ that runs once per slide on a thumbnail with a short side of 1024 px. Its weights ship inside wsi-patching under Apache 2.0, so there is nothing to download. It gives the same tiles and pixels as wsi-patching's `TissueSegmentationFilter`, but that filter runs after the read.

There is no pen filter. `PenArtifactFilter` dropped a third of the tissue on clean H&E and all of it on trichrome.

On some slides the segmenter misses most of the tissue, such as IHC or images with no glass in view. So with `fallback=True`, which the default sets, the filter checks its mask against the stained area of the thumbnail (HSV saturation above 0.05). When the mask covers less than half of it, the filter warns:

```
tissue segmenter covers 3.1% of the slide, but 41.0% is stained; adding stained and dark areas
```

and also keeps the stained area and every pixel at least 4 grey levels darker than the glass. This catches pale IHC tissue with little colour. The slide still succeeds. If you see this warning on many slides, check a few of them as shown below.

The filter is the same for every encoder: it is part of the patching, not of the model.

## Check what is read

Before a long run, look at what the pipeline keeps on a few slides. `emb.pipeline(slides)` returns the exact pipeline the embedder will run, and wsi-patching can draw it:

```python
from wsi_patching import visualize_audit

from wsi_embed import Embedder

emb = Embedder("uni2-h")
pipe = emb.pipeline(slides[:3]).dry_run(num_workers=4)
visualize_audit(pipe, slides[0], save_path="audit.html")
```

Open `audit.html` in a browser: kept tiles are green on the thumbnail. A dry run reads the tiles but runs no model. With several encoders, pass the encoder: `emb.pipeline(slides, encoder="virchow2")`.

`pipe.print_audit()` prints a per-stage table. The default pipeline drops background before the read, so that table counts only the kept tiles.

## Your own pipeline

Pass `patching=`, a function that takes the list of slide paths and returns an unsealed wsi-patching pipeline. wsi-embed adds its own sink.

To keep the default and change one thing, build it yourself. This one adds rectangle ROIs from ASAP XML files and keeps tiles that are at least a quarter tissue:

```python
from wsi_patching import (
    AttachROIs, PlanTissueFilter, ReadWindowChunker, RectROIfromXMLProvider, RegionReadAndBatch, TilePlanner, WSIGrid,
)

from wsi_embed import Embedder


def patching(paths):
    return (
        WSIGrid(paths, resolution=0.5, unit="mpp", fallback_mode="resample", use_gpu=True)
        .then(AttachROIs([RectROIfromXMLProvider("/data/cohort/rois")]))
        .then(TilePlanner(tile_size=224, stride=224))
        .then(PlanTissueFilter(min_tissue_fraction=0.25, fallback=True))
        .then(ReadWindowChunker(max_window_size=4928))
        .then(RegionReadAndBatch())
    )


emb = Embedder(["virchow2", "h-optimus-1"], patching=patching)
```

Any other wsi-patching pipeline works too, for example one that reads every tile and filters afterwards:

```python
from wsi_patching import PatchExtractor, WSIGrid
from wsi_patching.filtering.tissue_segmentation_filter import TissueSegmentationFilter


def patching(paths):
    return (
        WSIGrid(paths, resolution=0.5, unit="mpp", use_gpu=True)
        .then(PatchExtractor(tile_size=224, stride=224))
        .then(TissueSegmentationFilter())
    )
```

This reads the glass as well, so it is slower than the plan filter.

Rules for `patching=`:

- It must match the encoders. wsi-embed warns when the pipeline reads at another mpp or tile size than an encoder's spec.
- All encoders share one read pass, so pick encoders with the same mpp and tile size. The Read column on the [presets](presets.md) page shows them.
- The pipeline's params are part of the config hash, so a changed pipeline needs a new output dir.
- `wsi-embed run` always uses the default. For your own pipeline, write a Python script. `wsi-embed submit` runs it on SLURM.

See [examples/custom_patching_rois.py](https://github.com/amspath/wsi-embed/blob/main/examples/custom_patching_rois.py) for a runnable version.

### Previews

`preview` writes a PNG per slide during a run: kept tiles in green, dropped tiles in the color of the stage that dropped them, the tissue mask outlined in cyan, and a side panel with the counts. It uses wsi-patching's `SlidePreview` stage, added at the end of the pipeline.

```python
emb = Embedder(["uni2-h", "virchow2"], preview="previews/{group}/{slide_id}.png")
emb.to_disk(slides, "features")
```

`{group}` is the group's encoder names joined by `+`. It must be in the path when the encoders form several groups, since each group reads the slides on its own grid. On the CLI, `--preview` writes to `<out>/previews/<group>/<slide_id>.png`.

A preview costs about 0.5 s per slide on a patching worker, and each PNG is 1 to 1.5 MB. On three CMU slides with `resnet50-tv` a run was 4 to 8% slower, and with larger models it is mostly hidden. Previews do not change the features or the config hash, so you can turn them on to resume a run.

To preview a cohort without a model, dry run the pipeline: `emb.pipeline(slides).dry_run(tune=False)` writes the same PNGs.

## Config hash and upgrades

Every param of every stage that changes pixels goes into the config hash: mpp, tile size, the segmenter's thresholds and model file, the read window size, and so on. A run refuses to write into an output dir made with another hash. An upgrade of wsi-patching that changes a default changes the hash too. Pin your versions (`uv.lock` does this) for the length of a project.

## Known limits

- Philips sparse TIFFs fail: the reader cannot read their empty tiles. They are recorded as failed in the manifest.
