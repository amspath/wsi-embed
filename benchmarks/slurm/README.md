# Multi-GPU check on SLURM (M4.4)

Three steps. Run all of them from the repo root on the cluster. Send back the files named under "What to send back".

## 0. Before you start

- Full GPUs only, no MIG slices. Two MIG slices of one card share its memory bandwidth and its CPU, so they say nothing about scaling.
- The repo checkout must sit on storage the compute nodes can see (home or project dir).
- You need `uv` on the login node. Jobs use `.venv` directly and need no network.
- If your cluster needs a partition, account or GPU type, set them once in your shell. They override the `#SBATCH` lines:

```bash
export SBATCH_PARTITION=gpu SBATCH_ACCOUNT=myaccount
```

If the cluster wants a GPU type, set `export SBATCH_GRES=gpu:2g.24gb:1` (or `gpu:h100:1`) before `array_check.sh`, and pass `--gres=gpu:h100:4` to `sbatch` for the scaling job.

## 1. Prepare (login node, a few minutes)

```bash
git fetch origin claude/multi-gpu-scripts-2a49ae
git switch claude/multi-gpu-scripts-2a49ae
bash benchmarks/slurm/prepare.sh
```

It installs the env, downloads two OpenSlide test slides (about 180 MB) to `tests/.cache`, prints the env, and runs the CPU tests for sharding and the array script.

## 2. Array job with a forced requeue (a few minutes)

```bash
bash benchmarks/slurm/array_check.sh /shared/scratch/$USER/wsi-embed-check 2>&1 | tee array_check.log
```

It submits `embed.yaml` with `wsi-embed submit` as a 2-task array on 12 slides, sends task 0 SIGTERM after its first slide, and waits for the requeue and resume. Then it prints `sacct`, both task logs, `status` and `verify`. It polls `squeue` in the foreground.

Good result: task 0's log shows `restart 0`, `got SIGTERM`, then `restart 1`. `status` shows 12 done, and `verify` prints `ok`.

## 3. Scaling benchmark (one node, 2 or 4 GPUs, about 10 minutes)

```bash
sbatch benchmarks/slurm/scaling.sbatch
```

It runs a ViT-L at batch 512 on 1, 2 and 4 GPUs, 2 slides per GPU, from local disk. Each run prints patches/s and efficiency. For a 2-GPU node, pass `--gres=gpu:2 --cpus-per-task=20`. To also test network storage, add `NETWORK_DIR=/shared/scratch/$USER/wsi-embed-bench` in front of `sbatch`.

## What to send back

- `array_check.log`
- `wsi-embed-scaling-<jobid>.log`

If a step fails, send its log as is. Do not rerun with other settings first.
