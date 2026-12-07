#!/bin/bash
# One wsi-embed process per GPU as a SLURM job array: task i of n embeds the shard sorted(wsi_ids)[i::n].
# The array must be 0-based and contiguous. A task that gets SIGTERM writes what it has, exits 75 and is requeued.
#
#   sbatch --array=0-3 examples/slurm_array.sh embed.yaml [extra wsi-embed run flags]
#
# Activate the environment with wsi-embed before sbatch: the job inherits it.
#SBATCH --job-name=wsi-embed
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=TERM@120
#SBATCH --output=wsi-embed-%A_%a.log

set -u
config=${1:?usage: sbatch --array=0-<n-1> slurm_array.sh embed.yaml [flags]}
export RANK=$SLURM_ARRAY_TASK_ID WORLD_SIZE=${SLURM_ARRAY_TASK_COUNT:-$((SLURM_ARRAY_TASK_MAX + 1))}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
echo "wsi-embed shard $RANK/$WORLD_SIZE on $(hostname), job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}"

srun wsi-embed run --config "$config" "${@:2}"
code=$?
if [ "$code" -eq 75 ]; then
    scontrol requeue "$SLURM_JOB_ID"
fi
exit "$code"
