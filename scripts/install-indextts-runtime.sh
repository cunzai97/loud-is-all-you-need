#!/usr/bin/env bash
set -euo pipefail

INDEX_ROOT="${INDEX_TTS_REPO:-/home/pan/work/index-tts}"

if [[ ! -f "${INDEX_ROOT}/pyproject.toml" ]]; then
    env GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none \
        https://github.com/index-tts/index-tts.git "${INDEX_ROOT}"
fi

cd "${INDEX_ROOT}"
uv sync
uv pip install --python "${INDEX_ROOT}/.venv/bin/python" fastapi uvicorn

echo "IndexTTS-2.5 独立运行环境已安装：${INDEX_ROOT}/.venv"
