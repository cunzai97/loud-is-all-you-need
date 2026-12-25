$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root
uv venv --python python --system-site-packages .venv-build
uv pip install --python .venv-build\Scripts\python.exe ".[desktop,speech]"
.venv-build\Scripts\pyinstaller.exe --noconfirm --windowed --name LocalVoiceAI `
  --add-data "static;static" --collect-all PySide6 --collect-all qwen_tts desktop.py
uv venv --python python --system-site-packages .venv-asr-hf
uv pip install --python .venv-asr-hf\Scripts\python.exe pyinstaller -r requirements-asr-hf.txt
.venv-asr-hf\Scripts\pyinstaller.exe --noconfirm --onefile --name LocalVoiceASR workers\asr_hf.py
Move-Item -Force dist\LocalVoiceASR.exe dist\LocalVoiceAI\LocalVoiceASR.exe
Write-Host "Windows bundle: $Root\dist\LocalVoiceAI\"
