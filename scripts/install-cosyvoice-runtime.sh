#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COSYVOICE_REPO="${COSYVOICE_REPO:-/home/pan/work/CosyVoice}"
COSYVOICE_URL="https://github.com/FunAudioLLM/CosyVoice.git"

if [[ ! -d "${COSYVOICE_REPO}/.git" ]]; then
    git clone --depth 1 --recurse-submodules --shallow-submodules \
        "${COSYVOICE_URL}" "${COSYVOICE_REPO}"
else
    git -C "${COSYVOICE_REPO}" submodule update --init --recursive
fi

if [[ ! -x "${ROOT_DIR}/.venv-cosyvoice/bin/python" ]]; then
    uv venv --python 3.11 --seed "${ROOT_DIR}/.venv-cosyvoice"
fi

uv pip install --python "${ROOT_DIR}/.venv-cosyvoice/bin/python" "setuptools<81"
uv pip install --python "${ROOT_DIR}/.venv-cosyvoice/bin/python" \
    --no-build-isolation \
    -r "${ROOT_DIR}/requirements-cosyvoice.txt"

echo "Fun-CosyVoice3 独立运行环境已安装：${ROOT_DIR}/.venv-cosyvoice"
