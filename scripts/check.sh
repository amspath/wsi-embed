#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest tests/unit
uv run pytest tests/integration
