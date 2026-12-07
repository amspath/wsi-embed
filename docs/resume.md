# Resume and SLURM

## Resume

The unit of work is one `(slide, encoder)` pair. Each is written to a temp file, then renamed. A file that exists is done.

To resume, rerun the same command. Each slide is read once and runs only the encoders still missing it. Slides done for every encoder are skipped. Each start removes stale temp files of its own slides. Nothing is checkpointed within a slide.

Each encoder dir records a config hash: the spec, the patching pipeline, the precision and the dtype. A run with another hash refuses to write into that dir. Batch size, workers and paths do not count. A wsi-patching upgrade can change the hash, since the patching params are part of it.

Failed slides are recorded in the manifest and skipped on the next run. `--retry-failed` (or `retry_failed=True`) runs them again. A slide with no tissue tiles is a success with an empty file and a warning.

`wsi-embed status` counts done, failed and missing slides. `wsi-embed verify` checks that every done file opens and matches its manifest.

## Signals

On the first SIGTERM or SIGINT, a run stops reading new slides, writes the slides already embedded, drops partial ones, and exits with code 75. A second signal exits at once with 75. Hard kills are safe too: temp files never count as done.

## Sharding

Run one process per GPU. Each process takes the slides `sorted(wsi_ids)[i::n]` and writes its own `manifest.<i>.jsonl`, so there is no locking. Give the shard with `--shard i/n`, or set `RANK` and `WORLD_SIZE`.

```bash
wsi-embed run --config embed.yaml --shard 0/4
```

## SLURM

A job array with one task per GPU and shard, requeued when it exits with 75. The full script is [`examples/slurm_array.sh`](https://github.com/amspath/wsi-embed/blob/main/examples/slurm_array.sh):

```bash
#!/bin/bash
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=TERM@120

export RANK=$SLURM_ARRAY_TASK_ID WORLD_SIZE=$SLURM_ARRAY_TASK_COUNT
srun wsi-embed run --config embed.yaml
code=$?
[ "$code" -eq 75 ] && scontrol requeue "$SLURM_JOB_ID"
exit "$code"
```

Submit it with `sbatch --array=0-<n-1> examples/slurm_array.sh embed.yaml`. The array must be 0-based and contiguous. `--signal=TERM@120` sends SIGTERM to the `srun` step 120 s before the time limit. The run writes what it has and exits with 75, and the requeued task resumes where it stopped. `--open-mode=append` keeps the log of each start.
