# Encoders

An encoder takes an RGB tile and returns one vector. wsi-embed knows how each encoder wants to see a slide through its `EncoderSpec`.

## `EncoderSpec`

A frozen dataclass. It drives both patching and preprocessing.

| Field | Meaning |
|---|---|
| `name` | Registry name, also the output dir name. |
| `embed_dim` | Output size. |
| `mpp` | Resolution to read the slide at, in microns per pixel. |
| `tile_size` | Tile side in px, read from the slide at `mpp`. |
| `input_size` | Model input side in px. The GPU resizes or crops tiles to it. |
| `interpolation` | `bilinear`, `bicubic`, `nearest`, or `none` when no resize is needed. |
| `center_crop` | Crop the center `input_size` px instead of resizing. |
| `mean`, `std` | Normalization, on the 0 to 1 scale. |
| `autocast_dtype` | Autocast dtype for the forward pass, or `None` for fp32. Weights stay fp32. |
| `nested_dims` | Matryoshka sizes, largest first. Slice features to any of them. |
| `hub_repo`, `hub_revision` | Where the weights live, pinned to a commit. |
| `preset_version` | Bumped when a preset changes its weights or preprocessing. |
| `license`, `gated` | The weights' license, and whether the hub repo needs an accepted license. |
| `sources` | Where each field comes from: `card`, `official-code`, `trident` or `wsi-embed`. |

The spec validates itself. For example, `interpolation="none"` needs `tile_size == input_size` or a center crop.

## The `Encoder` contract

```python
class Encoder(Protocol):
    spec: EncoderSpec
    def preprocess(self, x: Tensor) -> Tensor: ...  # (B, 3, H, W) uint8 -> (B, 3, S, S) model input
    def forward(self, x: Tensor) -> Tensor: ...     # (B, 3, S, S) -> (B, embed_dim)
```

wsi-embed calls `enc(enc.preprocess(x))`. Calling `enc(...)`, not `enc.forward(...)`, keeps PyTorch hooks working. The default `preprocess` resizes, crops and normalizes on the device, and matches PIL's uint8 resize exactly.

## Loading encoders

```python
from wsi_embed import EncoderSpec, load_encoder, list_encoders, wrap

load_encoder("uni2-h")                                # a preset
load_encoder("hf-hub:org/model", spec=EncoderSpec(...))  # any timm hub model
wrap(my_module, spec=EncoderSpec(...))                # any nn.Module
list_encoders()                                       # every registered name
```

A timm hub model needs a spec, since wsi-embed cannot guess its mpp or preprocessing. `Embedder` takes names and encoder objects alike, and a list of them for a multi-encoder run.

Variants get their own names (`virchow2`, `virchow2-cls`), never kwargs. So the name in an output dir always identifies the features.

## Multi-encoder runs

`Embedder(["uni2-h", "virchow2", "resnet50-tv"])` groups encoders by patching: mpp, tile size and pipeline. Each group reads each slide once and feeds every batch to all its encoders. Groups run one after another. `emb.groups` shows them.

All encoders of a group sit on the GPU together, each with its own batch size. A warmup pass at full batch size runs before any slide is read, so running out of memory fails in seconds. The error suggests a smaller batch or fewer encoders per run.

## Precision

Each preset runs under fp16 autocast with fp32 weights. `precision=` overrides this for every encoder. Precision changes the config hash.

| `precision` | Weights | Forward | Use |
|---|---|---|---|
| `fp32` | fp32 | fp32 | Exact, 3 to 6 times slower than `fp16`. |
| `fp16` | fp32 | fp16 autocast | The preset default. |
| `fp16-weights` | fp16 | fp16 | Up to 25% faster than `fp16` on the smaller ViTs, not on `h-optimus-1`. Same drift. |
| `bf16` | fp32 | bf16 autocast | Warns. |
| `bf16-weights` | bf16 | bf16 | Warns. |

Measured on PanNuke tiles against fp32 features, for every preset. [Precision benchmark](precision.md) has the full results:

- `fp16` and `fp16-weights` keep a min cosine of 0.9995 or more, and a linear probe on tissue type does not change.
- `bf16` and `bf16-weights` are no faster than fp16. A100, H100 and Ada GPUs have the same tensor core rate for both. bf16 has 3 fewer mantissa bits, so it drifts more: min cosine down to 0.91 (`bf16`) and 0.74 (`bf16-weights`) on `pathryoshka-b`. Its wider range is not needed: the largest fp32 activation of any preset is far below the fp16 limit of 65504, and no fp16 feature was inf or NaN.
