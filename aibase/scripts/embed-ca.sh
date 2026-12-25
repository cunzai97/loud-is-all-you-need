#!/bin/sh
# Embed the frozen, audited CA data; no runtime file lookup or network update.
set -eu
INPUT=${1:?usage: embed-ca.sh INPUT_PEM OUTPUT_HEADER}
OUTPUT=${2:?usage: embed-ca.sh INPUT_PEM OUTPUT_HEADER}
CA_DIR=$(CDPATH= cd -- "$(dirname -- "$INPUT")" && pwd)
if [ -f "$CA_DIR/SHA256SUMS" ]; then (cd "$CA_DIR" && sha256sum -c SHA256SUMS >/dev/null); fi
mkdir -p "$(dirname -- "$OUTPUT")"
awk '
BEGIN { print "#pragma once\n#include <cstddef>\nnamespace ai_base::tls_data {\ninline constexpr char public_roots[] = R\"AIBASE_CA(" }
index($0, ")AIBASE_CA\"") { print "invalid CA raw-string delimiter" > "/dev/stderr"; exit 2 }
{ print }
END { print ")AIBASE_CA\";\ninline constexpr std::size_t public_roots_size = sizeof(public_roots) - 1;\n}" }
' "$INPUT" > "$OUTPUT.tmp"
if [ -f "$OUTPUT" ] && cmp -s "$OUTPUT" "$OUTPUT.tmp"; then rm "$OUTPUT.tmp"; else mv "$OUTPUT.tmp" "$OUTPUT"; fi
