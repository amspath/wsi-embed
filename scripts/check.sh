#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run python scripts/gen_docs.py --check
uv run python scripts/check_traceability.py
NO_MKDOCS_2_WARNING=1 uv run mkdocs build --strict --quiet
uv run pytest tests/unit
uv run pytest tests/integration
