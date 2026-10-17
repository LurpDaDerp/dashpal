#!/usr/bin/env bash
# Host build of the DashPal Bluetooth link (link v3, docs/BLE_PROTOCOL.md section 9), for tests/test_ble_*.py.
# Run from anywhere; everything lands in firmware/host/build/:
#
#   mbedtls/libmbedcrypto.a  mbedTLS from the ESP-IDF tree (${IDF_PATH:-$HOME/esp/esp-idf}/components/mbedtls/mbedtls),
#                            its upstream default configuration, compiled once (about 30 s) without -Werror
#   libble_crypto.so         ble_crypto_mbedtls.c + mbedTLS: tests/test_ble_crypto.py
#   libble_auth.so           ble_proto.c + ble_link.c + ble_view.c + ble_auth.c + ble_selftest.c + ble_crypto_mbedtls.c + mbedTLS:
#                            tests/test_ble_auth.py
#   ble_sim                  the line-protocol simulator (firmware/host/ble_sim.c) over the same sources: tests/test_ble_sim.py
#                            and RoadWise's src/dashcam/__e2e__/sim.ts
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
AUTH_SRC=("$MAIN/ble_proto.c" "$MAIN/ble_link.c" "$MAIN/ble_view.c" "$MAIN/ble_auth.c" "$MAIN/ble_selftest.c" "${CRYPTO_SRC[@]}")
AUTH_HDR=("$MAIN/ble_proto.h" "$MAIN/ble_link.h" "$MAIN/ble_view.h" "$MAIN/ble_auth.h" "$MAIN/ble_selftest.h" "${CRYPTO_HDR[@]}")

SIM_DEPS=("$HERE/ble_sim.c" "$MAIN/ble_gatt.h" "${AUTH_SRC[@]}" "${AUTH_HDR[@]}")

for f in "${SIM_DEPS[@]}" "$HERE/build_ble.sh"; do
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
if stale "$OUT/libble_auth.so" "${AUTH_SRC[@]}" "${AUTH_HDR[@]}" "$LIB_MBED" "$HERE/build_ble.sh"; then
    "$CC" "${FLAGS[@]}" -fPIC -shared -I"$MAIN" -isystem "$MBED/include" "${AUTH_SRC[@]}" "$LIB_MBED" -lm -o "$OUT/libble_auth.so" || exit 4
    built=1
fi
if stale "$OUT/ble_sim" "${SIM_DEPS[@]}" "$LIB_MBED" "$HERE/build_ble.sh"; then
    "$CC" "${FLAGS[@]}" -I"$MAIN" -isystem "$MBED/include" "$HERE/ble_sim.c" "${AUTH_SRC[@]}" "$LIB_MBED" -lm -o "$OUT/ble_sim" || exit 4
    built=1
fi
[ $built = 1 ] && echo BUILT
exit 0
