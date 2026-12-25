#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
AUTOSTART_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/autostart"
DESKTOP_FILE="${AUTOSTART_DIR}/local-voice-dictation.desktop"
mkdir -p "${AUTOSTART_DIR}"

cat >"${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=Local Voice Dictation
Comment=Qwen3-ASR GPU local speech-to-text bubble
Exec=${ROOT_DIR}/dictation.sh
Terminal=false
X-GNOME-Autostart-enabled=true
StartupNotify=false
EOF

chmod 0644 "${DESKTOP_FILE}"
echo "Installed login autostart: ${DESKTOP_FILE}"
