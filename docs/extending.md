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

Any [wsi-patching](https://github.com/amspath/wsi-patching-pipeline) pipeline works in place of the default, for example with ROIs or another tissue filter. See [Patching and tissue](patching.md#your-own-pipeline), and [examples/custom_encoder.py](https://github.com/amspath/wsi-embed/blob/main/examples/custom_encoder.py) for a runnable custom encoder.
