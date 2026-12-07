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

For a GPU type (for example `gpu:h100:4`), edit the `--gres` line in `scaling.sbatch`, or pass `--gres=gpu:h100:4` to `sbatch`.

## 1. Prepare (login node, about 5 minutes)

```bash
git fetch origin claude/multi-gpu-scripts-2a49ae
git switch claude/multi-gpu-scripts-2a49ae
bash benchmarks/slurm/prepare.sh
```

It installs the env, downloads four OpenSlide test slides (about 800 MB) to `tests/.cache`, prints the env, and runs the CPU tests for sharding and the array script.

## 2. Array job with a forced requeue (about 10 to 20 minutes)

```bash
bash benchmarks/slurm/array_check.sh /shared/scratch/$USER/wsi-embed-check 2>&1 | tee array_check.log
```

Use any dir on shared storage. The script:

1. Links 12 slides into the dir and writes `embed.yaml` (`vit-tiny-random`, no weights needed).
2. Submits `examples/slurm_array.sh` as a 2-task array, 1 GPU each.
3. Waits until task 0 has finished one slide, then sends it SIGTERM with `scancel --signal=TERM`.
4. Task 0 should exit with 75, run `scontrol requeue`, start again and resume.
5. When both tasks are gone it prints `sacct -D`, both task logs, the manifests, `status` and `verify`.

It stays in the foreground and polls `squeue`. Run it inside `tmux` or `screen` if your login session may drop.

Good result: task 0's log shows two starts (`restart 0`, then `restart 1`), a `got SIGTERM` line in between, `status` shows 12 done, 0 failed, 0 missing, and `verify` prints `ok`.

## 3. Scaling benchmark (one node with 4 GPUs, about 1 to 2 hours)

```bash
NETWORK_DIR=/shared/scratch/$USER/wsi-embed-bench sbatch benchmarks/slurm/scaling.sbatch
```

`NETWORK_DIR` is a dir on network storage (Lustre, GPFS, NFS, BeeGFS). Local disk defaults to `$TMPDIR` on the node; set `LOCAL_DIR=/path` if your cluster has another local NVMe path. Each storage gets 24 slide copies, about 7 GB.

Resources asked: 4 GPUs, 40 CPUs, 200 GB RAM, 3 hours. Lower `--cpus-per-task` if the node has fewer cores, but keep at least 9 per GPU (8 reader workers plus the main thread). With only 2 GPUs, use `--gres=gpu:2 --cpus-per-task=20`.

What it does, per storage, for 1, 2 and 4 GPUs: drop the page cache of the slides, start one process per GPU on its shard, wait for all to warm up, then time `to_disk`. Each GPU gets the same 6 slides worth of work (weak scaling), so perfect scaling keeps the wall time flat. The model is a ViT-L/16 with random weights at batch 512. It also checks that every copy of a slide gives the same coords and features (cosine >= 0.999) as on 1 GPU.

Watch it with:

```bash
tail -f wsi-embed-scaling-<jobid>.log
```

## What to send back

- `array_check.log`
- `wsi-embed-scaling-<jobid>.log`
- `benchmarks/results/scaling-local-*.json` and `benchmarks/results/scaling-network-*.json` (also printed at the end of the log)

If a step fails, send its log as is. Do not rerun with other settings first.
