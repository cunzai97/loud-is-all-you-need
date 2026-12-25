#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${RUNTIME_DIR}/bus}"

mkdir -p "${UNIT_DIR}"
install -m 0644 "${ROOT_DIR}/systemd/local-voice-asr.service" "${UNIT_DIR}/local-voice-asr.service"
install -m 0644 "${ROOT_DIR}/systemd/local-voice-index-tts.service" "${UNIT_DIR}/local-voice-index-tts.service"
install -m 0644 "${ROOT_DIR}/systemd/local-voice-cosy-tts.service" "${UNIT_DIR}/local-voice-cosy-tts.service"
install -m 0644 "${ROOT_DIR}/systemd/local-voice-ai.service" "${UNIT_DIR}/local-voice-ai.service"

if [[ ! -S "${RUNTIME_DIR}/bus" ]]; then
    echo "未找到用户级 systemd 总线：${RUNTIME_DIR}/bus" >&2
    echo "请登录桌面会话后重新运行此脚本。" >&2
    exit 1
fi

XDG_RUNTIME_DIR="${RUNTIME_DIR}" DBUS_SESSION_BUS_ADDRESS="${BUS_ADDRESS}" \
    systemctl --user daemon-reload
XDG_RUNTIME_DIR="${RUNTIME_DIR}" DBUS_SESSION_BUS_ADDRESS="${BUS_ADDRESS}" \
    systemctl --user disable local-voice-asr.service local-voice-index-tts.service local-voice-cosy-tts.service local-voice-ai.service 2>/dev/null || true
XDG_RUNTIME_DIR="${RUNTIME_DIR}" DBUS_SESSION_BUS_ADDRESS="${BUS_ADDRESS}" \
    systemctl --user restart local-voice-asr.service
XDG_RUNTIME_DIR="${RUNTIME_DIR}" DBUS_SESSION_BUS_ADDRESS="${BUS_ADDRESS}" \
    systemctl --user restart local-voice-index-tts.service
XDG_RUNTIME_DIR="${RUNTIME_DIR}" DBUS_SESSION_BUS_ADDRESS="${BUS_ADDRESS}" \
    systemctl --user restart local-voice-cosy-tts.service
XDG_RUNTIME_DIR="${RUNTIME_DIR}" DBUS_SESSION_BUS_ADDRESS="${BUS_ADDRESS}" \
    systemctl --user restart local-voice-ai.service

echo "Local Voice AI 已安装并启动：http://127.0.0.1:8765（不会开机自启）"
