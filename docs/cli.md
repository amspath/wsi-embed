# CLI reference

`wsi-embed <command> --help` prints the flags of each command.

## `run`

Embed slides to disk, resumable.

```bash
wsi-embed run --slides "data/*.svs" --encoders uni2-h virchow2 --out features/
wsi-embed run --config embed.yaml --shard 0/4
wsi-embed run --config embed.yaml --retry-failed
```

`--slides` takes paths, globs, or a CSV with `slide_id,path`. A slide's `wsi_id` is its file stem, unless the CSV gives one. Duplicate ids fail at startup.

Every flag is a field of `EmbedConfig`, so `--config embed.yaml` loads the same fields from YAML. Flags after `--config` override it.

`run` always uses each preset's default patching with the tissue segmenter. For ROIs or your own pipeline, write a Python script (see [Patching and tissue](patching.md)) and run it with `python` or `submit`.

| Flag | Default | Meaning |
|---|---|---|
| `--slides` | | Slide paths, globs, or one CSV with `slide_id,path`. |
| `--encoders` | | Encoder names. See [presets](presets.md). |
| `--out` | `features` | Output dir. |
| `--batch-size` | 256 | Model batch size. |
| `--batch-sizes` | | Per-encoder batch size, as `name size` pairs. Overrides `--batch-size`. |
| `--precision` | `auto` | `auto`, `fp32`, `fp16`, `bf16`, `fp16-weights` or `bf16-weights`. Changes the config hash. |
| `--compile` | off | Run each encoder under `torch.compile`. |
| `--cuda-graphs` | off | Replay each forward pass as a CUDA graph. Implies `--compile`. |
| `--dtype` | `float16` | `float16` or `float32` features on disk. Changes the config hash. |
| `--compression` | `none` | `none` or `lzf`. |
| `--keep-meta` | off | Store per-tile metadata columns. |
| `--preview` | off | Write a PNG per slide of what was patched to `<out>/previews/<group>/`. See [Patching and tissue](patching.md#previews). |
| `--shard` | from env | `i/n`. Without it, from `RANK` and `WORLD_SIZE` or the SLURM task, else `0/1`. See [Sharding](resume.md#sharding). |
| `--retry-failed` | off | Run slides the manifest lists as failed again. |
| `--num-workers` | 4 | Slides read at once. |
| `--progress` | on | Progress line: slides done, patches/s, ETA, failures. |
| `--profile` | off | Print a table of time per stage at the end. |
| `--verbosity-level` | `WARNING` | wsi-patching log level. |

An example `embed.yaml`:

```yaml
slides: [cohort.csv]
encoders: [uni2-h, virchow2]
out: /scratch/features
batch_sizes: {virchow2: 128}
num_workers: 8
```

With `HF_HUB_OFFLINE=1`, `run` fails before reading any slide if weights are missing, and prints the `download` command to run.

Exit codes: 0 when done, even with failed slides. 75 after SIGTERM or SIGINT, so SLURM can requeue. See [Resume and SLURM](resume.md).

## `submit`

```bash
wsi-embed submit embed.py --cluster helios --gpus 2g.24gb:6 --time 08:00:00 [-- script args]
wsi-embed submit embed.yaml --cluster helios --gpus 2g.24gb:6
wsi-embed submit embed.py --cluster helios --gpus 2g.24gb:6 --dry-run
```

Runs a Python script, or a run config, on SLURM as a job array with one GPU and one shard per task. Tasks that hit the time limit are requeued and resume. `--dry-run` prints the sbatch script. `--gpus` takes a count or `type:count`. `--cluster helios` fills in the partition and the CPUs and memory of each Helios GPU type. The flags and cluster configs are in [Resume and SLURM](resume.md#slurm).

## `status`

```bash
wsi-embed status features/ [--slides "data/*.svs"]
```

Done, failed and missing slides per encoder. Missing counts the `--slides` you give, or every slide seen in any manifest of the dir.

## `verify`

```bash
wsi-embed verify features/
```

Checks that every done slide's h5 file opens and has as many rows as its manifest says. Prints `ok`, or each mismatch and exits 1.

## `inspect`

```bash
wsi-embed inspect features/uni2-h/h5/slide_a.h5
```

Prints each dataset with shape and dtype, then the attrs.

## `list-encoders`

```bash
wsi-embed list-encoders --verbose
```

Every registered encoder. `--verbose` adds the license, whether the weights are gated, and the source of each spec field.

## `download`

```bash
wsi-embed download uni2-h virchow2
```

Fetches the pinned hub weights into the Hugging Face cache, for nodes without network access. Gated repos need an `HF_TOKEN` whose account accepted the model's license.
