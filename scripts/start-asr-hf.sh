#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "${ROOT_DIR}/config.env"
set +a
exec "${ROOT_DIR}/.venv-asr-hf/bin/python" -m uvicorn workers.asr_hf:app \
  --app-dir "${ROOT_DIR}" --host 127.0.0.1 --port "${ASR_SERVICE_PORT:-8766}" --log-level info
