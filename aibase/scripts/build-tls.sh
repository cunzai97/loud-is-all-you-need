#!/bin/sh
# Offline project-local TLS build. Does NOT install software into the system.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OUT=${1:?usage: build-tls.sh ABSOLUTE_OUTPUT_DIRECTORY}
case "$OUT" in /*) ;; *) printf 'TLS output must be an absolute path\n' >&2; exit 2;; esac
[ "$OUT" != / ] || exit 2
VERSION=3.5.9
ARCHIVE="$ROOT/vendor/openssl/openssl-$VERSION.tar.gz"
EXPECTED=603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a
CC=${CC:-"$ROOT/toolchain/bin/x86_64-linux-musl-gcc"}
AR=${AR:-"$ROOT/toolchain/bin/x86_64-linux-musl-ar"}
RANLIB=${RANLIB:-"$ROOT/toolchain/bin/x86_64-linux-musl-ranlib"}
MAKE=${MAKE:-make}
JOBS=${TLS_JOBS:-4}
printf '%s  %s\n' "$EXPECTED" "$ARCHIVE" | sha256sum -c - >/dev/null
command -v perl >/dev/null
command -v "$MAKE" >/dev/null
mkdir -p "$OUT/include" "$OUT/lib"
SIGNATURE=$( { printf '%s\n' "$EXPECTED" "$CC" "$AR" "$RANLIB"; "$CC" --version; sha256sum "$ROOT/scripts/build-tls.sh"; } | sha256sum | cut -d' ' -f1)
if [ -f "$OUT/.signature" ] && [ "$(cat "$OUT/.signature")" = "$SIGNATURE" ] &&
   [ -s "$OUT/lib/libssl.a" ] && [ -s "$OUT/lib/libcrypto.a" ] && [ -s "$OUT/include/openssl/ssl.h" ]; then
  exit 0
fi
SOURCE="$OUT/source/openssl-$VERSION"
if [ ! -f "$SOURCE/Configure" ]; then
  mkdir -p "$OUT/source"
  tar -xzf "$ARCHIVE" -C "$OUT/source"
fi
printf 'Building OpenSSL %s (offline, static, no modules/config autoload)\n' "$VERSION"
(
  cd "$SOURCE"
  if [ -f Makefile ]; then "$MAKE" clean >/dev/null; fi
  CC="$CC" AR="$AR" RANLIB="$RANLIB" perl ./Configure linux-x86_64 \
    no-shared no-module no-engine no-legacy no-dso no-autoload-config \
    no-tests no-apps no-docs no-dtls no-quic no-comp no-tls1 no-tls1_1 \
    --prefix="$OUT/unused-install" --openssldir="$OUT/unused-install/ssl" \
    -Os -ffunction-sections -fdata-sections
  "$MAKE" -j"$JOBS" build_libs
)
# Stage only headers and static archives for this project. No make install.
cp -R "$SOURCE/include/openssl" "$OUT/include/"
cp "$SOURCE/libssl.a" "$SOURCE/libcrypto.a" "$OUT/lib/"
printf '%s\n' "$SIGNATURE" > "$OUT/.signature.tmp"
mv "$OUT/.signature.tmp" "$OUT/.signature"
