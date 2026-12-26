#!/usr/bin/env bash
set -eu
umask 077
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${SLASH_GUI_PYTHON:-$ROOT/.venv/bin/python}"
if [[ "${1:-}" == "--doctor" ]]; then
  shift
  [[ -x "$PY" ]] || PY="$(command -v python3)"
  exec "$PY" "$ROOT/scripts/doctor.py" "$@"
fi
if ! [[ -x "$PY" ]]; then
  printf '%s\n' "缺少界面 Python 环境。先运行 ./dictation.sh --doctor，按 docs/INSTALL.md 安装依赖。" >&2
  exit 2
fi
# --help must work even on a headless build/CI machine.
if [[ "${1:-}" != "--help" && "${1:-}" != "-h" ]]; then
  if [[ "${XDG_SESSION_TYPE:-x11}" != x11 || -z "${DISPLAY:-}" ]]; then
    printf '%s\n' "需要 Linux/X11 图形会话。Wayland/SSH 无桌面时请用 --doctor 诊断，不会启动录音。" >&2; exit 2
  fi
  if ! command -v parec >/dev/null || ! command -v xprop >/dev/null; then
    printf '%s\n' "缺少 parec 或 xprop，见 docs/INSTALL.md。" >&2; exit 2
  fi
fi
exec "$PY" "$ROOT/dictation.py" "$@"
