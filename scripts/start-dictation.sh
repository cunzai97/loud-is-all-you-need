#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/config.env" ]]; then
    set -a
    source "${ROOT_DIR}/config.env"
    set +a
fi

if [[ "${XDG_SESSION_TYPE:-x11}" != "x11" ]]; then
    echo "Local Voice Dictation currently requires an X11 desktop session." >&2
    exit 2
fi
if ! command -v parec >/dev/null 2>&1; then
    echo "Missing parec. Install the Ubuntu package: pulseaudio-utils" >&2
    exit 2
fi
if ! "${ROOT_DIR}/.venv/bin/python" -c 'import gi, numpy, webrtcvad' >/dev/null 2>&1; then
    echo "Missing GTK/ASR client dependencies in .venv." >&2
    exit 2
fi

exec "${ROOT_DIR}/.venv/bin/python" "${ROOT_DIR}/dictation.py" "$@"
