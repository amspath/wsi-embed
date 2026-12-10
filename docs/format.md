# On-disk format

This is the format `Embedder.to_disk()` and `wsi-embed run` write. It is frozen. [tests/data/golden/](https://github.com/amspath/wsi-embed/tree/main/tests/data/golden) holds a small example, and [tests/integration/test_format_freeze.py](https://github.com/amspath/wsi-embed/blob/main/tests/integration/test_format_freeze.py) checks that the current code reads it and writes it again. A change to the format needs a new golden dir, a deviation entry in `steps.md` and a CHANGELOG entry.

## Layout

```
<out>/
  run.yaml
  <encoder>/
    config.yaml
    manifest.<shard>.jsonl
    h5/<wsi_id>.h5
```

One dir per encoder, named by the encoder's registry name. One h5 file per finished slide. One manifest per shard.

Writers write each file to a temp name next to it, then rename it. A temp h5 is named `<wsi_id>.h5.tmp-<pid>`. Each run removes stale temp files of its own slides before it starts.

## `run.yaml`

| Key | Type | Meaning |
|---|---|---|
| `encoders` | list of str | Every encoder written into this dir, sorted. |
| `groups` | list of lists of str | Encoders that shared one read pass, in run order. Groups of the last run replace older groups with any of the same encoders. |
| `shards` | int | Number of shards of the last run. |
| `versions` | map str to str | Versions of `wsi-embed`, `wsi-patching`, `torch` and `timm` of the last run. |

## `<encoder>/config.yaml`

| Key | Type | Meaning |
|---|---|---|
| `encoder` | str | Encoder name, same as the dir name. |
| `config_hash` | str | 16 hex chars. Hash of `spec` (without `license`, `gated` and `sources`), `patching`, `precision` and `dtype`. A run with another hash refuses to write into this dir. |
| `precision` | str | `auto`, `fp32`, `fp16`, `bf16`, `fp16-weights` or `bf16-weights`. |
| `dtype` | str | `float16` or `float32`, the dtype of `features`. |
| `compression` | str | `none` or `lzf`, for every dataset in the h5 files. |
| `batch_size` | int | Model batch size. Does not change the features. |
| `keep_meta` | bool | Whether the h5 files hold a `meta` group. |
| `spec` | map | The `EncoderSpec` as a plain dict, see below. |
| `patching` | list of maps | One map per patching stage: `stage` is the class name, the other keys are the params that change pixels. |

### `spec`

`name`, `embed_dim`, `mpp`, `tile_size`, `input_size`, `interpolation`, `center_crop`, `mean`, `std`, `autocast_dtype`, `nested_dims`, `hub_repo`, `hub_revision`, `preset_version`, `license`, `gated`, `sources`. Tuples are lists. `autocast_dtype` is a torch dtype name like `bfloat16`, or null for fp32. `sources` maps a field name to `card`, `official-code`, `trident` or `wsi-embed`.

## `<encoder>/manifest.<shard>.jsonl`

One JSON object per line, appended and fsynced per slide. A line is written after its h5 file is in place.

| Field | Type | Meaning |
|---|---|---|
| `wsi_id` | str | Slide id: the file stem, or the `slide_id` from a CSV. |
| `path` | str | Slide path as given to the run. |
| `n_patches` | int | Rows in the h5 file. 0 for a failed slide. |
| `status` | str | `success` or `failed`. |
| `seconds` | float | Wall time since the previous slide of this shard and encoder finished. |
| `error` | str or null | Error message for a failed slide, else null. |

Readers merge all shard files. A slide can have more than one line after a retry or a change in shard count. The latest line wins, and `success` beats `failed`. A partial last line from a killed writer is skipped. A slide is done when its h5 file exists.

## `<encoder>/h5/<wsi_id>.h5`

Datasets:

| Name | Shape | Dtype | Meaning |
|---|---|---|---|
| `features` | (N, D) | float16 or float32 | One row per patch. D is `embed_dim`. Nested dims are never cut on disk. |
| `coords` | (N, 2) | int32 | Level-0 pixel x, y of each patch's top-left corner, in wsi-patching order. |
| `meta/<column>` | (N, ...) | any | Only with `keep_meta`. Per-patch columns from the patching pipeline, as wsi-patching names them. Strings are stored as bytes. |

A slide with no patches after filtering has `features` of shape (0, D) and `coords` of shape (0, 2).

Attrs:

| Name | Type | Meaning |
|---|---|---|
| `wsi_id` | str | Slide id. |
| `encoder` | str | Encoder name. |
| `patch_size_level0` | int | Patch side in level-0 pixels. 0 for a slide with no patches. |
| `mpp` | float | The spec's mpp. |
| `spec` | JSON str | Same as `spec` in `config.yaml`. |
| `patching` | JSON str | Same as `patching` in `config.yaml`. |
| `versions` | JSON str | Same as `versions` in `run.yaml`, for the run that wrote this file. |
