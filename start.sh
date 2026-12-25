#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/run"

start_systemd_services() {
    local runtime_dir="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
    local bus_address="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${runtime_dir}/bus}"
    if [[ ! -S "${runtime_dir}/bus" ]] || ! command -v systemctl >/dev/null 2>&1; then
        return 1
    fi
    if ! XDG_RUNTIME_DIR="${runtime_dir}" DBUS_SESSION_BUS_ADDRESS="${bus_address}" \
        systemctl --user cat local-voice-ai.service >/dev/null 2>&1; then
        return 1
    fi
    XDG_RUNTIME_DIR="${runtime_dir}" DBUS_SESSION_BUS_ADDRESS="${bus_address}" \
        systemctl --user start local-voice-ai.service
    echo "Local Voice AI: http://127.0.0.1:8765"
    echo "Logs: journalctl --user -u local-voice-ai -u local-voice-asr"
    return 0
}

if start_systemd_services; then
    exit 0
fi

start_service() {
    local name="$1"
    local command="$2"
    local health_url="$3"
    local ready_pattern="$4"
    local pid_file="${ROOT_DIR}/run/${name}.pid"

    if [[ -f "${pid_file}" ]]; then
        local old_pid
        old_pid="$(<"${pid_file}")"
        if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
            echo "${name} already running (PID ${old_pid})"
            return
        fi
        rm -f "${pid_file}"
    fi

    nohup "${command}" >"${ROOT_DIR}/logs/${name}.log" 2>&1 &
    local new_pid=$!
    echo "${new_pid}" >"${pid_file}"
    echo "Started ${name} (PID ${new_pid})"

    for _ in $(seq 1 180); do
        local health
        health="$(curl -fsS "${health_url}" 2>/dev/null || true)"
        if [[ "${health}" == *"${ready_pattern}"* ]]; then
            echo "${name} is ready"
            return
        fi
        if ! kill -0 "${new_pid}" 2>/dev/null; then
            echo "${name} stopped during startup. See logs/${name}.log" >&2
            exit 1
        fi
        sleep 1
    done
    echo "Timed out waiting for ${name}. See logs/${name}.log" >&2
    exit 1
}

start_service asr "${ROOT_DIR}/scripts/start-asr-hf.sh" "http://127.0.0.1:8766/health" '"ok":true'
start_service cosy-tts "${ROOT_DIR}/scripts/start-cosy-tts.sh" "http://127.0.0.1:8768/health" '"ok":true'
start_service app "${ROOT_DIR}/scripts/start-app.sh" "http://127.0.0.1:8765/api/health" '"ok":true'

echo
echo "Local Voice AI: http://127.0.0.1:8765"
echo "Logs: ${ROOT_DIR}/logs"
