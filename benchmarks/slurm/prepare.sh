#!/bin/bash
# Login node, from the repo root: install the env and download the benchmark slides, so jobs need no network.
#   bash benchmarks/slurm/prepare.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
uv sync --frozen --extra gpu --extra dev
mkdir -p tests/.cache
for s in CMU-1.svs CMU-2.svs CMU-3.svs CMU-1-Small-Region.svs; do
    if [ ! -f "tests/.cache/$s" ]; then
        curl -fL -o "tests/.cache/$s.part" "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/$s"
        mv "tests/.cache/$s.part" "tests/.cache/$s"
    fi
done
ls -lh tests/.cache
.venv/bin/python scripts/env_check.py
.venv/bin/python -m pytest tests/integration/test_slurm_example.py tests/integration/test_sharding.py -q
