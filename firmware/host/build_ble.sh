#!/usr/bin/env bash
# Host build of the DashPal Bluetooth link's cryptography (docs/BLE_PROTOCOL.md section 9), for tests/test_ble_*.py.
# Run from anywhere; everything lands in firmware/host/build/:
#
#   mbedtls/libmbedcrypto.a  mbedTLS from the ESP-IDF tree (${IDF_PATH:-$HOME/esp/esp-idf}/components/mbedtls/mbedtls),
#                            its upstream default configuration, compiled once (about 30 s) without -Werror
#   libble_crypto.so         ble_crypto_mbedtls.c + mbedTLS: tests/test_ble_crypto.py
#
# A target is rebuilt when it is missing or older than one of its sources (or with --force).  Prints BUILT when it
# built anything.  Exit 3: a source or the mbedTLS tree is missing; exit 4: a compiler error.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
MAIN="$ROOT/firmware/xiao_esp32s3_sense/main"
OUT="$HERE/build"
MBED="${IDF_PATH:-$HOME/esp/esp-idf}/components/mbedtls/mbedtls"
CC="${CC:-cc}"
FLAGS=(-O2 -std=c99 -Wall -Wextra -Werror -Wshadow -Wconversion -Wno-sign-conversion)
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

CRYPTO_SRC=("$MAIN/ble_crypto_mbedtls.c")
CRYPTO_HDR=("$MAIN/ble_crypto.h")

for f in "${CRYPTO_SRC[@]}" "${CRYPTO_HDR[@]}" "$HERE/build_ble.sh"; do
    [ -f "$f" ] || { echo "missing $f"; exit 3; }
done
{ [ -d "$MBED/library" ] && [ -d "$MBED/include" ]; } || { echo "no mbedTLS tree at $MBED (set IDF_PATH)"; exit 3; }

built=0
stale() {   # stale <target> <deps...>: missing, forced, or older than a dependency
    local t="$1"; shift
    [ $FORCE = 1 ] && return 0
    [ -e "$t" ] || return 0
    for d in "$@"; do [ "$d" -nt "$t" ] && return 0; done
    return 1
}

mkdir -p "$OUT/mbedtls/obj" || exit 4
LIB_MBED="$OUT/mbedtls/libmbedcrypto.a"
if [ ! -f "$LIB_MBED" ] || [ $FORCE = 1 ]; then
    rm -f "$OUT"/mbedtls/obj/*.o
    ( cd "$MBED/library" && ls -- *.c ) | xargs -P "$(nproc 2>/dev/null || echo 4)" -I{} \
        "$CC" -O2 -fPIC -w -I"$MBED/include" -I"$MBED/library" -c "$MBED/library/{}" -o "$OUT/mbedtls/obj/{}.o" || exit 4
    rm -f "$LIB_MBED"
    ar rcs "$LIB_MBED" "$OUT"/mbedtls/obj/*.o || exit 4
    built=1
fi

if stale "$OUT/libble_crypto.so" "${CRYPTO_SRC[@]}" "${CRYPTO_HDR[@]}" "$LIB_MBED" "$HERE/build_ble.sh"; then
    "$CC" "${FLAGS[@]}" -fPIC -shared -I"$MAIN" -isystem "$MBED/include" "${CRYPTO_SRC[@]}" "$LIB_MBED" -o "$OUT/libble_crypto.so" || exit 4
    built=1
fi
[ $built = 1 ] && echo BUILT
exit 0
