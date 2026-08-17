#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
APP="$PROJECT_ROOT/.venv/bin/origami-pdf"
PORT="${ORIGAMI_PDF_PORT:-8000}"
RUN_ROOT="${ORIGAMI_PDF_RUN_ROOT:-$PROJECT_ROOT/runs}"

if [[ ! -x "$APP" ]]; then
    printf 'Origami PDF is not installed in this folder. Run ./install.sh first.\n' >&2
    exit 1
fi

if [[ ! -f "$PROJECT_ROOT/.env" && -z "${OPENROUTER_API_KEY:-}" ]]; then
    printf 'Note: no OpenRouter key is configured. The browser can open, but translation will remain blocked.\n' >&2
    printf 'Add OPENROUTER_API_KEY=... to %s/.env when needed.\n' "$PROJECT_ROOT" >&2
fi

mkdir -p "$RUN_ROOT"
cd "$PROJECT_ROOT"
exec "$APP" serve --run-root "$RUN_ROOT" --port "$PORT" --open
