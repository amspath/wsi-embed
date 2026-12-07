#!/bin/bash
# End-to-end check of examples/slurm_array.sh: a 2-task array on 12 slides, SIGTERM to task 0 mid-run, its requeue
# and resume, then status and verify on the merged output. Login node, from the repo root, after prepare.sh:
#   bash benchmarks/slurm/array_check.sh /shared/scratch/$USER/wsi-embed-check
# Pass partition or account with SBATCH_PARTITION / SBATCH_ACCOUNT. ENCODER defaults to vit-tiny-random.
set -euo pipefail
work=${1:?usage: array_check.sh <dir on shared storage>}/array-check
encoder=${ENCODER:-vit-tiny-random}
rm -rf "$work"
mkdir -p "$work/slides" "$work/logs"
for i in 1 2 3 4; do
    for s in CMU-1 CMU-2 CMU-3; do ln -s "$PWD/tests/.cache/$s.svs" "$work/slides/$i-$s.svs"; done
done
cat > "$work/embed.yaml" <<EOF
slides: ["$work/slides/*.svs"]
encoders: [$encoder]
out: $work/features
num_workers: 8
progress: false
EOF
source .venv/bin/activate

job=$(sbatch --parsable --array=0-1 --output="$work/logs/%A_%a.log" examples/slurm_array.sh "$work/embed.yaml")
job=${job%%;*}
echo "submitted array $job, waiting for the first slide of task 0"
rows="$work/features/$encoder/manifest.0.jsonl"
until [ -s "$rows" ]; do
    if ! squeue -h -j "$job" 2>/dev/null | grep -q .; then
        echo "array ended before task 0 wrote a slide"
        tail -n 50 "$work"/logs/*.log
        exit 1
    fi
    sleep 5
done
echo "task 0 has $(wc -l < "$rows") slide(s) done, sending SIGTERM"
scancel --signal=TERM "${job}_0"

while squeue -h -j "$job" 2>/dev/null | grep -q .; do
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
