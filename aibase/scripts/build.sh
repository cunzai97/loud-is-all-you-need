#!/bin/sh
# Fully offline build using the bundled musl toolchain. No package manager/CMake.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
CXX=${CXX:-"$ROOT/toolchain/bin/x86_64-linux-musl-g++"}
AR=${AR:-"$ROOT/toolchain/bin/x86_64-linux-musl-ar"}
STRIP=${STRIP:-"$ROOT/toolchain/bin/x86_64-linux-musl-strip"}
BUILD=${BUILD_DIR:-"$ROOT/build-static"}
mkdir -p "$BUILD" "$ROOT/bin" "$ROOT/lib"
CC=${CC:-"$ROOT/toolchain/bin/x86_64-linux-musl-gcc"}
RANLIB=${RANLIB:-"$ROOT/toolchain/bin/x86_64-linux-musl-ranlib"}
CC="$CC" AR="$AR" RANLIB="$RANLIB" "$ROOT/scripts/build-tls.sh" "$BUILD/tls"
"$ROOT/scripts/embed-ca.sh" "$ROOT/vendor/ca/cacert.pem" "$BUILD/generated/bundled_ca.hpp"
# A CA/TLS change must also invalidate the adapter objects, not just relink.
TLS_SIGNATURE=$(cat "$BUILD/tls/.signature")
CA_SIGNATURE=$(sha256sum "$ROOT/vendor/ca/cacert.pem" | cut -d' ' -f1)
if [ ! -f "$BUILD/.tls-inputs" ] || [ "$(cat "$BUILD/.tls-inputs")" != "$TLS_SIGNATURE $CA_SIGNATURE" ]; then
  rm -f "$BUILD/openai.o" "$BUILD/httplib.o"
  printf '%s\n' "$TLS_SIGNATURE $CA_SIGNATURE" > "$BUILD/.tls-inputs"
fi
compile() {
  input=$1; output=$2; shift 2
  rebuild=false
  if [ ! -e "$output" ] || [ "$ROOT/$input" -nt "$output" ] || [ "$ROOT/scripts/build.sh" -nt "$output" ]; then rebuild=true; fi
  for header in "$ROOT"/include/ai_base/*.hpp "$ROOT"/extensions/*.hpp \
      "$ROOT"/examples/ic-agent/*.hpp "$ROOT"/vendor/nlohmann/*.hpp "$ROOT"/vendor/cpp-httplib/*.h \
      "$BUILD"/generated/*.hpp; do
    if [ "$header" -nt "$output" ]; then rebuild=true; fi
  done
  if [ "$rebuild" = true ]; then
    printf 'CXX %s\n' "$input"
    "$CXX" -O2 -Wall -Wextra -Wpedantic -std=c++17 -pthread -ffunction-sections -fdata-sections \
      -I"$ROOT/include" -I"$ROOT/vendor/nlohmann" -I"$ROOT/vendor/cpp-httplib" \
      -I"$BUILD/tls/include" -I"$BUILD/generated" -DCPPHTTPLIB_OPENSSL_SUPPORT \
      "$@" -c "$ROOT/$input" -o "$output.tmp"
    mv "$output.tmp" "$output"
  fi
}
# Modest parallelism avoids template-heavy compiles exhausting RAM.
compile src/core/runtime.cpp "$BUILD/runtime.o" & p1=$!
compile src/adapters/files.cpp "$BUILD/files.o" & p2=$!
compile src/adapters/openai.cpp "$BUILD/openai.o" & p3=$!
compile vendor/cpp-httplib/httplib.cpp "$BUILD/httplib.o" & p4=$!
wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"
compile extensions/workspace.cpp "$BUILD/workspace.o" & p1=$!
compile extensions/process.cpp "$BUILD/process.o" & p2=$!
compile extensions/packages.cpp "$BUILD/packages.o" & p3=$!
compile src/cli/main.cpp "$BUILD/cli.o" & p4=$!
wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"
compile src/core/session.cpp "$BUILD/session.o"
compile src/adapters/artifacts.cpp "$BUILD/artifacts.o"
"$AR" rcs "$ROOT/lib/libai_base_core.a" "$BUILD/runtime.o" "$BUILD/session.o"
"$AR" rcs "$ROOT/lib/libai_base_adapters.a" "$BUILD/files.o" "$BUILD/artifacts.o" "$BUILD/openai.o"
"$AR" rcs "$ROOT/lib/libai_base_http.a" "$BUILD/httplib.o"
"$AR" rcs "$ROOT/lib/libai_base_extensions.a" "$BUILD/workspace.o" "$BUILD/process.o" "$BUILD/packages.o"
cp "$BUILD/tls/lib/libssl.a" "$BUILD/tls/lib/libcrypto.a" "$ROOT/lib/"
link() {
  name=$1; shift
  "$CXX" -static -pthread -Wl,--gc-sections "$@" \
    "$ROOT/lib/libai_base_extensions.a" "$ROOT/lib/libai_base_adapters.a" \
    "$ROOT/lib/libai_base_http.a" "$ROOT/lib/libai_base_core.a" \
    "$BUILD/tls/lib/libssl.a" "$BUILD/tls/lib/libcrypto.a" -ldl -o "$ROOT/bin/$name.tmp"
  "$STRIP" "$ROOT/bin/$name.tmp"
  mv "$ROOT/bin/$name.tmp" "$ROOT/bin/$name"
}
link ai-base "$BUILD/cli.o"
for pair in 'minimal minimal-chat' 'custom-tool custom-tool'; do
  set -- $pair
  compile "examples/$1/main.cpp" "$BUILD/$2.o"
  link "$2" "$BUILD/$2.o"
done
compile examples/ic-agent/main.cpp "$BUILD/ic-main.o"
compile examples/ic-agent/ic_tools.cpp "$BUILD/ic-tools.o"
link ic-agent "$BUILD/ic-main.o" "$BUILD/ic-tools.o"
compile tests/core-test.cpp "$BUILD/core-test.o"
link core-test "$BUILD/core-test.o"
compile tests/extensions-test.cpp "$BUILD/extensions-test.o"
link extensions-test "$BUILD/extensions-test.o" "$BUILD/ic-tools.o"
compile tests/files-test.cpp "$BUILD/files-test.o" -DAI_BASE_TEST_WRAP_OPENAT
link files-test "$BUILD/files-test.o" -Wl,--wrap=openat
compile tests/reliability-test.cpp "$BUILD/reliability-test.o"
link reliability-test "$BUILD/reliability-test.o"
compile tests/session-test.cpp "$BUILD/session-test.o"
link session-test "$BUILD/session-test.o"
compile tests/tls-transport-test.cpp "$BUILD/tls-transport-test.o"
link tls-transport-test "$BUILD/tls-transport-test.o"
printf 'Built static CLI, examples, tests and libraries in %s\n' "$ROOT"
