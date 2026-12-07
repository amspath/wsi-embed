#!/bin/bash
# End-to-end check of `wsi-embed submit`: a 2-task array on 12 slides, SIGTERM to task 0 mid-run, its requeue
# and resume, then status and verify on the merged output. Login node, from the repo root, after prepare.sh:
#   bash benchmarks/slurm/array_check.sh /shared/scratch/$USER/wsi-embed-check
# Pass partition or account with SBATCH_PARTITION / SBATCH_ACCOUNT. ENCODER defaults to vit-tiny-random.
# On Helios: WSI_EMBED_CLUSTER=helios GPUS=2g.24gb:2 bash benchmarks/slurm/array_check.sh <dir>
set -euo pipefail
work=${1:?usage: array_check.sh <dir on shared storage>}/array-check
encoder=${ENCODER:-vit-tiny-random}
rm -rf "$work"
mkdir -p "$work/slides" "$work/logs"
for i in $(seq -w 1 12); do ln -s "$PWD/tests/.cache/CMU-1.svs" "$work/slides/$i.svs"; done
cat > "$work/embed.yaml" <<EOF
slides: ["$work/slides/*.svs"]
encoders: [$encoder]
out: $work/features
num_workers: 2
progress: false
EOF
source .venv/bin/activate

job=$(wsi-embed submit "$work/embed.yaml" --gpus "${GPUS:-2}" --log-dir "$work/logs" | sed -E 's/^submitted array job ([0-9]+).*/\1/')
echo "submitted array $job, waiting for the first slide of task 0"
rows="$work/features/$encoder/manifest.0.jsonl"
until [ -s "$rows" ]; do
    if [ -z "$(squeue -h -j "$job" 2>/dev/null)" ]; then
        echo "array ended before task 0 wrote a slide, so no SIGTERM was sent"
        tail -n 50 "$work"/logs/*.log
        exit 1
    fi
    sleep 2
done
echo "task 0 has $(wc -l < "$rows") slide(s) done, sending SIGTERM"
scancel --signal=TERM "${job}_0"

while [ -n "$(squeue -h -j "$job" 2>/dev/null)" ]; do
    squeue -h -j "$job" -o "%i %T %r" 2>/dev/null || true
    sleep 15
done

echo "== sacct (with requeued records)"
sacct -D -X -j "$job" --format=JobID%16,State,ExitCode,Start,End,Elapsed,NodeList
echo "== task logs"
for f in "$work"/logs/*.log; do
    echo "--- $f"
    cat "$f"
done
echo "== manifests"
wc -l "$work/features/$encoder"/manifest.*.jsonl
echo "== status"
wsi-embed status "$work/features" --slides "$work/slides/*.svs"
echo "== verify"
wsi-embed verify "$work/features"
