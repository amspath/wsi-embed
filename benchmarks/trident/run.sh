#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
BS=${BS:-256}; export BS
OUT=${OUT:-benchmarks/trident/out}
SLIDES=("$PWD/tests/.cache/CMU-1.svs" "$PWD/tests/.cache/CMU-2.svs")
TRI=${TRI:-$OUT/tri-venv}
[ -x "$TRI/bin/python" ] || { uv venv -q -p 3.12 "$TRI"; VIRTUAL_ENV="$TRI" uv pip install -q "trident @ git+https://github.com/mahmoodlab/TRIDENT@27f724762550092f4812fb788d0d671f979ac481"; }
uv sync -q --extra gpu --extra dev
for pair in "resnet50-tv auto resnet50" "uni2-h bf16 uni_v2"; do
  read -r we prec tri <<<"$pair"
  [[ " ${ONLY:-$we} " == *" $we "* ]] || continue
  uv run python benchmarks/trident/bench_wsi_embed.py "$we" "$prec" 15 "$OUT/we-coords/$we" "${SLIDES[@]}" | tail -1 > "$OUT/wsi-embed-$we-bs$BS.json"
  "$TRI/bin/python" benchmarks/trident/bench_trident.py "$tri" "$OUT/tri-bs$BS" "$OUT/we-coords/$we" "${SLIDES[@]}" | tail -1 > "$OUT/trident-$tri-bs$BS.json"
done
tail -n +1 "$OUT"/*-bs$BS.json
