#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/config.env" ]]; then
    set -a
    source "${ROOT_DIR}/config.env"
    set +a
fi

mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/run"
exec "${ROOT_DIR}/.venv/bin/python" -m uvicorn app.main:app \
    --app-dir "${ROOT_DIR}" \
    --host "${APP_HOST:-127.0.0.1}" \
    --port "${APP_PORT:-8765}" \
    --log-level info

