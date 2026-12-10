# Presets

Each preset copies its model's reference setup 1-on-1. Sources, in order: the model card, then the official code, then [TRIDENT](https://github.com/mahmoodlab/TRIDENT). `wsi-embed list-encoders --verbose` shows the source of each field. Where no source gives an mpp, the default is 0.5 mpp.

Each preset is checked against its reference transform and forward on real tiles, with cosine similarity >= 0.999 (`tests/parity/`).

<!-- presets:start -->
| Preset | Read | Model input | Mean / std | Output | Autocast | License | Gated | Weights |
|---|---|---|---|---|---|---|---|---|
| `conch-v1.5` | 512 px @ 0.5 mpp | 448, bilinear | ImageNet | 768 | float16 | CC-BY-NC-ND-4.0 | yes | [`MahmoodLab/TITAN`](https://huggingface.co/MahmoodLab/TITAN/tree/dac6773d9961cfc75503440676ff157a2c6e8d2e) `dac6773` |
| `h-optimus-1` | 224 px @ 0.5 mpp | 224, none | (0.707223, 0.578729, 0.703617) / (0.211883, 0.230117, 0.177517) | 1536 | float16 | CC-BY-NC-ND-4.0 | yes | [`bioptimus/H-optimus-1`](https://huggingface.co/bioptimus/H-optimus-1/tree/73eae5560d9850d978f7289a1585a91a90dd7cf1) `73eae55` |
| `pathryoshka-b` | 224 px @ 0.5 mpp | 224, bicubic | ImageNet | 768, nested 384/192/96/48 | float16 | CC-BY-NC-ND-4.0 | yes | [`SchuefflerLab/Pathryoshka-B`](https://huggingface.co/SchuefflerLab/Pathryoshka-B/tree/418ea620879f7fddca7875fc38a196405d8ea5b4) `418ea62` |
| `resnet50-tv` | 256 px @ 0.5 mpp | 224, bilinear | ImageNet | 1024 | float16 | BSD-3-Clause | no | [`timm/resnet50.tv_in1k`](https://huggingface.co/timm/resnet50.tv_in1k/tree/78f3ecfdb38e06d9b8397f662e7ab8fee96026fa) `78f3ecf` |
| `uni2-h` | 256 px @ 0.5 mpp | 224, bilinear | ImageNet | 1536 | float16 | CC-BY-NC-ND-4.0 | yes | [`MahmoodLab/UNI2-h`](https://huggingface.co/MahmoodLab/UNI2-h/tree/d517a8dd47902dd7c308b3c36f63bce47e7b9a43) `d517a8d` |
| `virchow2` | 224 px @ 0.5 mpp | 224, bicubic | ImageNet | 2560 | float16 | CC-BY-NC-ND-4.0 | yes | [`paige-ai/Virchow2`](https://huggingface.co/paige-ai/Virchow2/tree/3158645804b69e3f3bc4439d4116edddf0840a72) `3158645` |
| `virchow2-cls` | 224 px @ 0.5 mpp | 224, bicubic | ImageNet | 1280 | float16 | CC-BY-NC-ND-4.0 | yes | [`paige-ai/Virchow2`](https://huggingface.co/paige-ai/Virchow2/tree/3158645804b69e3f3bc4439d4116edddf0840a72) `3158645` |
<!-- presets:end -->

`scripts/gen_docs.py` writes this table from the registry. CI fails when it is out of date.

Notes:

- The foundation models are gated on Hugging Face. Accept the license with the account of your `HF_TOKEN`, then run `wsi-embed download <name>`.
- `virchow2` concatenates the CLS token and the mean of the patch tokens. `virchow2-cls` is the CLS token alone.
- `conch-v1.5` resamples the positional embedding to 28x28 once at load time, exactly as TITAN's `return_conch()` does.
- `pathryoshka-b` features can be cut to any nested size: `features[:, :192]`, or `FeatureDataset(..., dim=192)`.
- Moving a hub pin or changing preprocessing bumps `preset_version` and changes the config hash.
