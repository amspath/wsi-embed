# Resume and SLURM

## Resume

The unit of work is one `(slide, encoder)` pair. Each is written to a temp file, then renamed. A file that exists is done.

To resume, rerun the same command. Each slide is read once and runs only the encoders still missing it. Slides done for every encoder are skipped. Each start removes stale temp files of its own slides. Nothing is checkpointed within a slide.

Each encoder dir records a config hash: the spec, the patching pipeline, the precision and the dtype. A run with another hash refuses to write into that dir. Batch size, workers and paths do not count. A wsi-patching upgrade can change the hash, since the patching params are part of it.

Failed slides are recorded in the manifest and skipped on the next run. `--retry-failed` (or `retry_failed=True`) runs them again. A slide with no tissue tiles is a success with an empty file and a warning.

`wsi-embed status` counts done, failed and missing slides. `wsi-embed verify` checks that every done file opens and matches its manifest.

## Signals

On the first SIGTERM or SIGINT, a run stops reading new slides, writes the slides already embedded, drops partial ones, and exits with code 75. A second signal exits at once with 75. Hard kills are safe too: temp files never count as done.

## SLURM

Write one Python script that embeds your cohort, then submit it. Each GPU runs the same script on its own share of the slides.

```python
# embed.py
from glob import glob

from wsi_patching import AttachROIs, PatchExtractor, RectROIfromXMLProvider, WSIGrid
from wsi_embed import Embedder

slides = sorted(glob("/data/cohort/*.svs"))


def patching(paths):
    return (
        WSIGrid(paths, resolution=0.5, unit="mpp", use_gpu=True)
        .then(AttachROIs([RectROIfromXMLProvider("/data/cohort/rois")]))
        .then(PatchExtractor(tile_size=224, stride=224))
    )


emb = Embedder(["virchow2", "h-optimus-1"], patching=patching, batch_size={"virchow2": 128})
emb.to_disk(slides, "/scratch/features", num_workers=8)
```

```bash
wsi-embed download virchow2 h-optimus-1
wsi-embed submit embed.py --cluster helios --gpus 2g.24gb:6 --time 08:00:00
wsi-embed status /scratch/features
```

`submit` writes an sbatch script to `slurm-logs/` and submits it as a job array of 6 tasks, one GPU each. Each task runs `embed.py` with the Python you ran `submit` with, so the job needs no environment setup. Keep that environment on storage the compute nodes can see. Inside a task, `to_disk` reads its task number from SLURM and embeds only every 6th slide. Every task writes into the same output dir, each into its own manifest.

Run `download` on the login node first: tasks set `HF_HUB_OFFLINE=1`, since compute nodes often have no network. A missing weight fails at once with the `download` command to run.

When a task nears its time limit, SLURM sends it SIGTERM. It writes the slides it has, exits with 75 and is requeued. The requeued task resumes where it stopped. A finished job with some slides missing, for example after `scancel`, resumes the same way: submit it again.

`submit` options, see `wsi-embed submit --help`:

| Flag | Default | Meaning |
|---|---|---|
| `--gpus` | 1 | `[type:]count`, like `4` or `2g.24gb:4`: `count` array tasks, each with one GPU of that type and its own shard. With a cluster config that has `types`, the type is required. Without one, `4` asks for any GPU. |
| `--time` | the partition's | Time limit per task, like `12:00:00`. |
| `--partition`, `--account` | | Passed to sbatch. |
| `--gres` | `gpu:<type>:1` | GRES per task, overrides the type in `--gpus`. |
| `--cpus` | from the cluster config, else 8 | CPUs per task. Patching uses them. |
| `--mem` | from the cluster config, else `32G` | Memory per task. |
| `--job-name` | `wsi-embed-<script>` | |
| `--log-dir` | `slurm-logs` | Where the sbatch script and one log per task go. |
| `--sbatch` | | Extra sbatch options, for example `--sbatch qos=high constraint=h100`. |
| `--cluster` | `WSI_EMBED_CLUSTER` | A cluster config: a built-in name like `helios`, or a YAML file. See below. |
| `--dry-run` | off | Print the sbatch script and submit nothing. |

### Cluster configs

A cluster config holds a cluster's partition and the CPUs and memory each GPU type comes with, so `submit` needs only `--gpus type:count`. wsi-embed ships one for Helios:

```bash
wsi-embed submit embed.py --cluster helios --gpus 2g.24gb:6 --time 08:00:00  # 6 MIG slices, 8 CPUs and 52G each
wsi-embed submit embed.py --cluster helios --gpus h100:4 --time 24:00:00     # 4 full H100s, 32 CPUs and 188G each
```

To skip `--cluster`, set it once in your shell profile: `export WSI_EMBED_CLUSTER=helios`.

| Helios GPU type | CPUs | Memory |
|---|---|---|
| `1g.12gb` | 4 | 26G |
| `2g.24gb` | 8 | 52G |
| `4g.47gb` | 18 | 100G |
| `h100` | 32 | 188G |

Helios bills a GPU type's CPUs and memory whether you use them or not, so the config asks for all of them. A missing type, or one the config does not list, fails before anything is submitted. Without `--time`, the partition's time limit applies. A small slice like `1g.12gb` may not fit large models at batch 256: lower `batch_size` in your script if warmup runs out of memory.

For another cluster, write a YAML file with any of the flags above, plus `types`. This is the Helios one, [`src/wsi_embed/clusters/helios.yaml`](https://github.com/amspath/wsi-embed/blob/main/src/wsi_embed/clusters/helios.yaml):

```yaml
partition: gpu
types:
  1g.12gb: {cpus: 4, mem: 26G}
  2g.24gb: {cpus: 8, mem: 52G}
  4g.47gb: {cpus: 18, mem: 100G}
  h100: {cpus: 32, mem: 188G}
```

Pass it with `--cluster my-cluster.yaml`, point `WSI_EMBED_CLUSTER` at it, or save it as `~/.config/wsi-embed/slurm.yaml`. `submit` looks in that order: `--cluster`, then `WSI_EMBED_CLUSTER`, then that file. Flags override the config. To add a cluster for everyone, put its YAML in `src/wsi_embed/clusters/`.

Arguments after `--` go to your script: `wsi-embed submit embed.py --cluster helios --gpus 2g.24gb:6 -- --cohort lung`. A YAML run config works in place of a script: `wsi-embed submit embed.yaml --cluster helios --gpus 2g.24gb:6` runs `wsi-embed run --config embed.yaml` in each task.

To change the job beyond these flags, take the script from `--dry-run`, edit it and `sbatch` it yourself.

## Sharding

Each process takes the slides `sorted(wsi_ids)[i::n]` and writes its own `manifest.<i>.jsonl`, so there is no locking. `to_disk` finds `i/n` in this order:

1. `shard="i/n"` in Python, or `--shard i/n` on the command line.
2. `RANK` and `WORLD_SIZE` from the environment.
3. The SLURM array task and the `srun` task. Array task `a` of `na`, with `srun` task `t` of `nt`, is shard `a * nt + t` of `na * nt`. The array must be 0-based and contiguous.
4. Else `0/1`: every slide.

So your own sbatch script works too, as an array or with several `srun` tasks. Give each task its own GPU, for example with `--gpus-per-task=1`.

Without SLURM, start one process per GPU yourself:

```bash
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i RANK=$i WORLD_SIZE=4 python embed.py & done; wait
```
