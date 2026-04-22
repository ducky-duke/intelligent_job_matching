#!/usr/bin/env bash
# Wrapper for `docker compose up --build`. Runs from the repo root, verifies
# `.env` exists, and forwards any extra args to compose (e.g. `./up.sh -d`).

set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f .env ]; then
    echo "Error: .env not found. Create one with at least:" >&2
    echo "  OPENROUTER_API_KEY=sk-or-..." >&2
    exit 1
fi

echo "→ Streamlit: http://localhost:8501"
echo "→ Phoenix:   http://localhost:6006"
echo

exec docker compose up --build "$@"
