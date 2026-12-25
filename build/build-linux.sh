#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
uv venv --python /usr/bin/python3.12 --system-site-packages .venv-build --clear
uv pip install --python .venv-build/bin/python '.[desktop,speech]'
.venv-build/bin/pyinstaller --noconfirm --windowed --name LocalVoiceAI \
  --add-data "static:static" --collect-all PySide6 --collect-all qwen_tts desktop.py
uv pip install --python .venv-asr-hf/bin/python pyinstaller -r requirements-asr-hf.txt
.venv-asr-hf/bin/pyinstaller --noconfirm --onefile --name LocalVoiceASR workers/asr_hf.py
mv dist/LocalVoiceASR dist/LocalVoiceAI/LocalVoiceASR
echo "Linux bundle: ${ROOT_DIR}/dist/LocalVoiceAI/"
