# Extending

## Your own encoder

Wrap any `nn.Module` that maps a preprocessed `(B, 3, S, S)` batch to `(B, D)`:

```python
from wsi_embed import Embedder, EncoderSpec, check_encoder, wrap

spec = EncoderSpec(name="my-model", embed_dim=768, mpp=0.5, tile_size=224, input_size=224,
                   interpolation="none", center_crop=False, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                   autocast_dtype=None)
enc = wrap(build_my_module(), spec)
check_encoder(enc)  # one dummy batch, fails with a clear message on a wrong output shape
emb = Embedder(enc)
```

`wrap` adds the default `preprocess` and puts the module in eval mode. For other preprocessing, write a class with `spec`, `preprocess` and `forward` (see [Encoders](encoders.md)).

To load it by name, register a factory:

```python
from wsi_embed import register_encoder

@register_encoder("my-model", spec=spec)
def my_model():
    return wrap(build_my_module(), spec)

Embedder("my-model")
```

Passing `spec=` lets `list-encoders --verbose` and `download` read the spec without building the model.

## Entry points

A package can add encoders without any import from the user. Point an entry point in the `wsi_embed.encoders` group at a factory:

```toml
[project.entry-points."wsi_embed.encoders"]
my-model = "my_package.encoders:my_model"
```

Once the package is installed, `Embedder("my-model")` and `wsi-embed run --encoders my-model` work, and `wsi-embed list-encoders` shows it.

## Custom patching

By default the pipeline is built from the spec: read at `spec.mpp`, plan a grid of `spec.tile_size` tiles, keep the tiles a tissue segmenter marks on a slide thumbnail, and read only those. Any [wsi-patching](https://github.com/amspath/wsi-patching-pipeline) pipeline works instead. Pass a factory that takes the slide paths and returns an unsealed pipeline. wsi-embed adds its own sink.

```python
from wsi_patching import AttachROIs, PatchExtractor, RectROIfromXMLProvider, WSIGrid

emb = Embedder("uni2-h", patching=lambda slides: (
    WSIGrid(slides, resolution=0.5, unit="mpp", use_gpu=True)
    .then(AttachROIs(providers=[RectROIfromXMLProvider(xml_dir)]))
    .then(PatchExtractor(tile_size=256, stride=256))
))
```

wsi-embed warns when the pipeline reads at another mpp or tile size than the spec expects. With `patching=`, all encoders share one group. The pipeline is part of the config hash.

To tune a pipeline, run wsi-patching's `dry_run()` on the pipeline the embedder will use:

```python
emb.pipeline(slides).dry_run(num_workers=4).get_audit()
```

See [examples/custom_patching_rois.py](https://github.com/amspath/wsi-embed/blob/main/examples/custom_patching_rois.py) and [examples/custom_encoder.py](https://github.com/amspath/wsi-embed/blob/main/examples/custom_encoder.py).
