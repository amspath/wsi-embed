# Helios guide

From zero to features on disk on Helios. Helios has 3 nodes with 4 H100s each, most of them split into MIG slices. Run every command on the login node, from your project dir.

## 1. Set up a project, once

Everything must sit on storage the compute nodes can see: the project with its `.venv`, the slides, the output dir and the Hugging Face cache (`~/.cache/huggingface`, or `HF_HOME` if you set it).

Install [uv](https://docs.astral.sh/uv/) if you do not have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Make a project and add wsi-embed. It is not on PyPI yet, so install it from GitHub:

```bash
mkdir my-embedding && cd my-embedding
```

```bash
uv init --bare
```

```bash
uv add "wsi-embed[gpu] @ git+https://github.com/amspath/wsi-embed"
```

`uv.lock` pins the exact commit, so the whole run uses one version. Commit `pyproject.toml` and `uv.lock` with your scripts. Run `uv lock --upgrade-package wsi-embed` to move to a newer commit, but not in the middle of a cohort: a new version can change the config hash, and then a run refuses to write into the old output dir.

Add to your shell profile, so `submit` knows the cluster:

```bash
export WSI_EMBED_CLUSTER=helios
```

## 2. Get the weights

The foundation models are gated on Hugging Face. For each model you need:

1. Open its hub page (the Weights column on [Presets](presets.md)), log in and accept the license.
2. Make a read token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and log in once:

```bash
uv run hf auth login
```

Then fetch the weights on the login node. Compute nodes have no network, and jobs run with `HF_HUB_OFFLINE=1`:

```bash
uv run wsi-embed download uni2-h virchow2
```

`uv run wsi-embed list-encoders --verbose` shows every encoder with its license.

## 3. Write a script

`embed.py`:

```python
from glob import glob

from wsi_embed import Embedder

slides = sorted(glob("/path/to/cohort/*.svs"))

emb = Embedder(["uni2-h", "virchow2"])
emb.to_disk(slides, "/path/to/features", num_workers=8)
```

This uses each preset's own patching with the tissue segmenter. See [Patching and tissue](patching.md) to check what it keeps, or to add ROIs. A slide's id is its file stem, so stems must be unique. If they are not, pass a dict of `wsi_id` to path instead of a list.

## 4. Try it on a few slides

Use a small slice and a short time limit first. Point the script at 3 slides and a test output dir, then:

```bash
uv run wsi-embed submit embed.py --gpus 1g.12gb:1 --time 00:30:00
```

`--dry-run` prints the sbatch script without submitting. Watch the job:

```bash
squeue --me
```

```bash
tail -f slurm-logs/wsi-embed-embed-*.log
```

Check the output, and look for tissue warnings in the log:

```bash
uv run wsi-embed status /path/to/features-test
```

```bash
uv run wsi-embed verify /path/to/features-test
```

## 5. Run the cohort

Point the script at the full cohort and submit it over several GPUs:

```bash
uv run wsi-embed submit embed.py --gpus 2g.24gb:6 --time 08:00:00
```

This is a job array of 6 tasks. Each task gets one GPU slice and every 6th slide, and all write into the same output dir. Each task runs your script with the project's Python, so there is no environment to set up in the job.

When a task nears its time limit, it writes what it has, exits and is requeued, and then resumes. If the job ends with slides missing, for example after `scancel`, submit it again: it only embeds what is missing. Failed slides are skipped on reruns. Pass `retry_failed=True` to `to_disk` to try them again.

## Pick a GPU type

`--gpus type:count` sets the GPU type and the number of tasks. Each type comes with a fixed share of CPUs and memory, and Helios bills it whether you use it or not, so `--cluster helios` asks for all of it:

| Type | GPU memory | CPUs | Memory |
|---|---|---|---|
| `1g.12gb` | 12 GB | 4 | 26G |
| `2g.24gb` | 24 GB | 8 | 52G |
| `4g.47gb` | 47 GB | 18 | 100G |
| `h100` | 94 GB | 32 | 188G |

All encoders of a group sit on the GPU together. If warmup runs out of memory, lower `batch_size` (an int, or a dict like `{"virchow2": 128}`), embed fewer encoders per run, or pick a bigger slice. `num_workers` is the number of slides read at once, and patching uses the task's CPUs.

## Use the features

One HDF5 file per slide and encoder, under `<out>/<encoder>/h5/<wsi_id>.h5`, with `features` (N, D) and `coords` (N, 2) in level-0 pixels. For training:

```python
from wsi_embed import FeatureDataset

ds = FeatureDataset("/path/to/features/uni2-h", labels=label_map)
```

See [Quickstart](quickstart.md#train-on-the-features) and the [On-disk format](format.md).

## When something goes wrong

| Message | What to do |
|---|---|
| `HF_HUB_OFFLINE is set and these weights are not cached` | Run the `download` command it prints, on the login node. Check that the HF cache is on shared storage. |
| `is gated and you are not logged in` or `has no access yet` | Follow the steps in the message: log in, request access on the model page it links, wait for approval, then run `download` again. |
| `ran out of GPU memory at batch_size=...` | Lower `batch_size`, use fewer encoders per run, or a bigger GPU type. |
| `has config hash ..., but the current config hashes to ...` | The settings or the version differ from the run that made this output dir. Use a new output dir. |
| `tissue segmenter covers ...; adding stained and dark areas` | The segmenter missed tissue, often on IHC. The slide still runs. Check a few such slides with `visualize_audit` ([Patching and tissue](patching.md#check-what-is-read)). |
| `slide ids must be unique` | Two slides share a file stem. Pass a dict of `wsi_id` to path. |
| `status` shows failed slides | The manifest has the error: `grep failed /path/to/features/*/manifest.*.jsonl`. |

[Resume and SLURM](resume.md) has the details on requeue, sharding and other clusters.
