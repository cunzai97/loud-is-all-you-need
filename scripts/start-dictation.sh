#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/config.env" ]]; then
    set -a
    source "${ROOT_DIR}/config.env"
    set +a
fi

GUI_PYTHON="${SLASH_GUI_PYTHON:-${ROOT_DIR}/.venv/bin/python}"
if [[ "${1:-}" == "--doctor" ]]; then
    shift
    exec "${GUI_PYTHON}" -B "${ROOT_DIR}/scripts/doctor.py" "$@"
fi
if [[ "${XDG_SESSION_TYPE:-x11}" != "x11" ]]; then
    echo "Local Voice Dictation currently requires an X11 desktop session." >&2
    exit 2
fi
if ! command -v parec >/dev/null 2>&1; then
    echo "Missing parec. Install the Ubuntu package: pulseaudio-utils" >&2
    exit 2
fi
if ! "${GUI_PYTHON}" -c 'import gi, numpy, webrtcvad' >/dev/null 2>&1; then
    echo "Missing GTK/ASR client dependencies in .venv." >&2
    exit 2
fi

exec "${GUI_PYTHON}" "${ROOT_DIR}/src/loud_dictation/dictation.py" "$@"
