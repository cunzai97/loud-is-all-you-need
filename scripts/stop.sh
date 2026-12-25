#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

stop_systemd_services() {
    local runtime_dir="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
    local bus_address="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${runtime_dir}/bus}"
    if [[ ! -S "${runtime_dir}/bus" ]] || ! command -v systemctl >/dev/null 2>&1; then
        return
    fi
    echo "Stopping user services..."
    XDG_RUNTIME_DIR="${runtime_dir}" DBUS_SESSION_BUS_ADDRESS="${bus_address}" \
        systemctl --user stop \
        local-voice-ai.service \
        local-voice-asr.service \
        local-voice-index-tts.service \
        local-voice-cosy-tts.service 2>/dev/null || true
}

stop_systemd_services

for name in app asr cosy-tts; do
    pid_file="${ROOT_DIR}/run/${name}.pid"
    if [[ ! -f "${pid_file}" ]]; then
        continue
    fi
    pid="$(<"${pid_file}")"
    if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null; then
        echo "Stopping ${name} (PID ${pid})..."
        kill "${pid}"
    fi
    rm -f "${pid_file}"
done

echo "Local Voice AI stopped."
