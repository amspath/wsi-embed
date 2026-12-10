# Precision benchmark

Every preset defaults to fp16 autocast with fp32 weights. This page shows why. fp16 is 2.5 to 5.6 times faster than fp32, and the features stay the same: min cosine to fp32 is 0.9995 or more, and a downstream probe does not change. bf16 is no faster than fp16 and drifts more, so it warns.

## Setup

- `benchmarks/precision/bench_precision.py`, results in `benchmarks/results/precision-*.json`.
- One NVIDIA RTX 4000 Ada (20 GB), torch 2.15.0, timm 1.0.31, CUDA 13.2.
- Tiles: 3000 PanNuke tiles (1500 from fold 1, 1500 from fold 2), resized to each preset's tile size.
- Speed: patches per second through preprocessing and the forward pass, batch size 64, random tiles, after warmup. No slide reading, so it is the model alone.
- Drift: per-tile cosine between each precision's features and fp32 features.
- Probe: logistic regression on the 19 PanNuke tissue types. Trained on fold 1, tested on fold 2, balanced accuracy.
- Overflow: inf and NaN count in the features, and the largest absolute output of any module in an fp32 forward.

| `precision` | Weights | Forward |
|---|---|---|
| `fp32` | fp32 | fp32 |
| `tf32` | fp32 | fp32 with TF32 matmuls. Not a `precision=` option, measured for comparison. |
| `fp16` | fp32 | fp16 autocast |
| `fp16-weights` | fp16 | fp16 |
| `bf16` | fp32 | bf16 autocast |
| `bf16-weights` | bf16 | bf16 |

## Speed

Patches per second, and the speedup over fp32.

| preset | `fp32` | `tf32` | `fp16` | `fp16-weights` | `bf16` | `bf16-weights` |
|---|---:|---:|---:|---:|---:|---:|
| `resnet50-tv` | 206 (1.0x) | 278 (1.3x) | 522 (2.5x) | 521 (2.5x) | 517 (2.5x) | 519 (2.5x) |
| `pathryoshka-b` | 72 (1.0x) | 147 (2.0x) | 244 (3.4x) | 305 (4.2x) | 244 (3.4x) | 305 (4.2x) |
| `conch-v1.5` | 7.2 (1.0x) | 13.1 (1.8x) | 25.4 (3.5x) | 30.2 (4.2x) | 25.8 (3.6x) | 31.2 (4.3x) |
| `virchow2` | 10.9 (1.0x) | 24.1 (2.2x) | 39.8 (3.7x) | 47.2 (4.3x) | 39.2 (3.6x) | 47.0 (4.3x) |
| `uni2-h` | 7.1 (1.0x) | 23.6 (3.3x) | 40.1 (5.6x) | 46.7 (6.6x) | 41.0 (5.8x) | 49.2 (6.9x) |
| `h-optimus-1` | 6.3 (1.0x) | 15.0 (2.4x) | 30.2 (4.8x) | 28.3 (4.5x) | 30.3 (4.8x) | 29.0 (4.6x) |

Compare within a row. The absolute numbers are lower than the slide benchmarks in `benchmarks/results/preset-*.json`, which ran on another day. The ratios are the point.

## Drift

Min per-tile cosine to fp32 over 3000 tiles. The parity rule asks for 0.999 or more.

| preset | `fp32` | `tf32` | `fp16` | `fp16-weights` | `bf16` | `bf16-weights` |
|---|---:|---:|---:|---:|---:|---:|
| `resnet50-tv` | 1 | 1.0000 | 1.0000 | 1.0000 | 0.9987 | 0.9983 |
| `pathryoshka-b` | 1 | 0.9999 | 0.9998 | 0.9998 | 0.9121 | 0.7368 |
| `conch-v1.5` | 1 | 1.0000 | 1.0000 | 1.0000 | 0.9961 | 0.9943 |
| `virchow2` | 1 | 0.9999 | 0.9999 | 0.9999 | 0.9614 | 0.9569 |
| `uni2-h` | 1 | 0.9997 | 0.9998 | 0.9998 | 0.9902 | 0.9900 |
| `h-optimus-1` | 1 | 0.9995 | 0.9995 | 0.9995 | 0.9834 | 0.9842 |

The 1st percentile tells the same story. fp16 is 0.9999 or more for every preset. bf16 goes down to 0.988 and bf16 weights to 0.892, both on `pathryoshka-b`.

## Downstream probe

Balanced accuracy (%) of the tissue-type probe, trained and tested on features of the same precision.

| preset | `fp32` | `tf32` | `fp16` | `fp16-weights` | `bf16` | `bf16-weights` |
|---|---:|---:|---:|---:|---:|---:|
| `resnet50-tv` | 59.4 | 59.7 | 60.6 | 59.2 | 59.4 | 59.6 |
| `pathryoshka-b` | 83.9 | 83.8 | 83.8 | 83.9 | 84.4 | 83.7 |
| `conch-v1.5` | 58.9 | 58.8 | 58.7 | 58.9 | 59.1 | 58.4 |
| `virchow2` | 87.7 | 87.7 | 87.7 | 87.6 | 87.6 | 87.7 |
| `uni2-h` | 89.4 | 89.4 | 89.4 | 89.4 | 89.5 | 89.4 |
| `h-optimus-1` | 90.1 | 90.1 | 90.0 | 90.1 | 89.8 | 90.1 |

All differences are within the noise of the probe, which is about 1 point: `resnet50-tv` moves 1.2 points under fp16 with a min cosine of 0.99999. A tile-level probe on 19 classes does not see the bf16 drift. Agreement of the fp32 probe's predictions on fp32 and on other features is 99.9% or more for fp16, and down to 98.0% for `bf16-weights` on `pathryoshka-b`.

## Overflow

fp16 holds values up to 65504. No precision gave an inf or NaN feature on any preset. The largest absolute module output in an fp32 forward:

| preset | largest activation |
|---|---:|
| `resnet50-tv` | 18 |
| `pathryoshka-b` | 1175 |
| `conch-v1.5` | 132 |
| `virchow2` | 351 |
| `uni2-h` | 773 |
| `h-optimus-1` | 115 |

So bf16's wider range is not needed by any preset.

## Why bf16 is not faster

A100, H100 and Ada GPUs run fp16 and bf16 on tensor cores at the same rate. bf16 has 8 bits of exponent and 7 of mantissa, fp16 has 5 and 10. bf16 only helps when values pass 65504, which no preset does. So it costs 3 bits of precision for nothing here. `bf16` and `bf16-weights` warn.

## Conclusions

- `fp16` is the default for every preset. `uni2-h` and `resnet50-tv` ran in fp32 before; they are `preset_version` 2.
- `fp16-weights` is up to 25% faster than `fp16` on the smaller ViTs, with the same drift. On `h-optimus-1` it is a little slower. It is opt in.
- `fp32` stays available when exact features matter.

## Not covered

- Other GPUs. The H100 claim above comes from its spec sheet, not a measurement.
- A large cohort for rare fp16 overflow. 3000 tiles per preset gave none.
- Slide-level tasks such as MIL.
