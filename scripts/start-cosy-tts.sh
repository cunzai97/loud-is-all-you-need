#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/config.env" ]]; then
    set -a
    source "${ROOT_DIR}/config.env"
    set +a
fi

COSYVOICE_REPO="${COSYVOICE_REPO:-/home/pan/work/CosyVoice}"
export COSYVOICE_REPO
export PYTHONPATH="${COSYVOICE_REPO}:${COSYVOICE_REPO}/third_party/Matcha-TTS:${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${ROOT_DIR}/.venv-cosyvoice/bin/python" -m uvicorn workers.cosy_tts:app \
    --app-dir "${ROOT_DIR}" \
    --host 127.0.0.1 \
    --port "${COSY_TTS_SERVICE_PORT:-8768}" \
    --log-level info
