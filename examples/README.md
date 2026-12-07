# Examples

Each script runs on its own. By default it uses `vit-tiny-random` (random weights, no download) on synthetic slides, which needs `tifffile` from the `dev` extra. Pass `--encoder uni2-h --slides a.svs b.svs` for a real run, `--device cpu` to stay off the GPU, and `--workdir` to keep the outputs.

| Script | Shows |
|---|---|
| [mil_inference.py](mil_inference.py) | Embed slides in memory and feed them into a toy attention-MIL head. |
| [cohort_to_disk.py](cohort_to_disk.py) | `to_disk` on a cohort, and a rerun that skips finished slides. |
| [custom_encoder.py](custom_encoder.py) | Your own `nn.Module` as an encoder with `wrap()` and `register_encoder`. |
| [custom_patching_rois.py](custom_patching_rois.py) | A custom wsi-patching pipeline that keeps only patches in a rectangle ROI. |
| [train_on_features.py](train_on_features.py) | A training loop over `FeatureDataset`. |
| [slurm_array.sh](slurm_array.sh) | A SLURM job array, one GPU and shard per task, requeued on SIGTERM. |

```bash
cd examples
uv run python mil_inference.py
```
