#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"
./bin/core-test
./bin/files-test
./bin/extensions-test
./bin/reliability-test
./bin/session-test
if command -v python3 >/dev/null 2>&1; then
  python3 tests/architecture_check.py
  python3 tests/cli_smoke.py --binary ./bin/ai-base
  python3 tests/model_smoke.py --bin-dir ./bin
  if command -v openssl >/dev/null 2>&1; then
    python3 tests/https_smoke.py --bin-dir ./bin
  else
    printf 'OpenSSL CLI not present: development-only local HTTPS certificate tests skipped. Runtime TLS is statically built in.\n'
  fi
else
  printf 'Python3 not present: development-only HTTP/CLI/architecture smoke tests skipped. Runtime does not need Python.\n'
fi
