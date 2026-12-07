#!/bin/bash
# Multi-GPU scaling on 1, 2, 4 GPUs of one node, about 10 minutes. From the repo root, after prepare.sh:
#   sbatch benchmarks/slurm/scaling.sbatch
# Optional: LOCAL_DIR (default $TMPDIR or /tmp), NETWORK_DIR to also read from network storage.
#SBATCH --job-name=wsi-embed-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=wsi-embed-scaling-%j.log

set -euo pipefail
LOCAL_DIR=${LOCAL_DIR:-${TMPDIR:-/tmp}/wsi-embed-scaling-$SLURM_JOB_ID}
mkdir -p "$LOCAL_DIR" ${NETWORK_DIR:+"$NETWORK_DIR"}
start=$(mktemp)
trap 'rm -rf "$LOCAL_DIR" "$start"' EXIT
source .venv/bin/activate

echo "== node"
hostname
nvidia-smi -L
nvidia-smi topo -m || true
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES cpus=$(nproc)"
lscpu | grep -E "Model name|^CPU\(s\)|NUMA node"
free -g
echo "== storage"
df -hT "$LOCAL_DIR" ${NETWORK_DIR:+"$NETWORK_DIR"}
echo "== env"
python scripts/env_check.py

export WSI_EMBED_BENCH_STORAGE="local=$LOCAL_DIR${NETWORK_DIR:+,network=$NETWORK_DIR}"
export HF_HUB_OFFLINE=1
python -m pytest tests/benchmarks/test_scaling.py -m "benchmark and multigpu" -s -p no:cacheprovider
echo "== results"
find benchmarks/results -name "scaling-*.json" -newer "$start" -exec cat {} +
