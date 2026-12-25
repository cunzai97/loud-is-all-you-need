#!/usr/bin/env bash
# 启动 Pipecat 版语音会话服务（开发期与旧主进程并存，默认 8769）。
# 需要 config.env 里的 ASR_SERVICE_URL / INDEX_TTS_SERVICE_URL / COSY_TTS_SERVICE_URL。
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/config.env" ]]; then
    set -a
    source "${ROOT_DIR}/config.env"
    set +a
fi

if [[ ! -x "${ROOT_DIR}/.venv-pipecat/bin/python" ]]; then
    echo "缺少 .venv-pipecat（见 bot/README.md 的安装步骤）" >&2
    exit 1
fi

mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/run"
exec "${ROOT_DIR}/.venv-pipecat/bin/python" -m uvicorn bot.app:app \
    --app-dir "${ROOT_DIR}" \
    --host "${BOT_HOST:-127.0.0.1}" \
    --port "${BOT_PORT:-8769}" \
    --log-level info
