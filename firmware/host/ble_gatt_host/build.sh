#!/usr/bin/env bash
# Host build of the NimBLE glue (firmware/xiao_esp32s3_sense/main/ble_gatt.c) over a fake NimBLE / FreeRTOS / NVS
# (ble_gatt_host.c, shim/), for tests/test_ble_gatt_host.py.  Output: firmware/host/build/ble_gatt_host.
# mbedTLS comes from firmware/host/build_ble.sh (run first).  Rebuilds only when a source is newer, or with --force.
# Exit 3: a source or mbedTLS is missing; exit 4: a compiler error.  Prints BUILT when it built.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="$(cd "$HERE/.." && pwd)"
FW="$(cd "$HOST/.." && pwd)"
MAIN="$FW/xiao_esp32s3_sense/main"
OUT="$HOST/build"
MBED="${IDF_PATH:-$HOME/esp/esp-idf}/components/mbedtls/mbedtls"
CC="${CC:-cc}"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

bash "$HOST/build_ble.sh" >/dev/null || exit $?
LIB_MBED="$OUT/mbedtls/libmbedcrypto.a"
[ -f "$LIB_MBED" ] || { echo "no $LIB_MBED"; exit 3; }

CORE_SRC=("$MAIN/ble_proto.c" "$MAIN/ble_link.c" "$MAIN/ble_view.c" "$MAIN/ble_auth.c" "$MAIN/ble_selftest.c" "$MAIN/ble_crypto_mbedtls.c")
DEPS=("$HERE/ble_gatt_host.c" "$HERE/shim/ble_gatt_fake.h" "$HERE/build.sh" "$MAIN/ble_gatt.c" "$MAIN/ble_gatt.h" "${CORE_SRC[@]}"
      "$MAIN"/ble_*.h "$MAIN/alerts.h" "$MAIN/alert_sounds.h" "$MAIN/app_config.h" "$MAIN/serial_io.h" "$MAIN/view_relay.h")
for f in "${DEPS[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 3; }; done

T="$OUT/ble_gatt_host"
stale=$FORCE
[ -e "$T" ] || stale=1
if [ $stale = 0 ]; then for d in "${DEPS[@]}" "$LIB_MBED"; do [ "$d" -nt "$T" ] && { stale=1; break; }; done; fi
[ $stale = 1 ] || exit 0
"$CC" -O1 -g -std=gnu99 -Wall -Wextra -Werror -Wshadow -Wno-unused-function \
    -I"$HERE/shim" -I"$MAIN" -I"$FW/components/dms_core/include" -I"$FW/common/dp_link" -isystem "$MBED/include" \
    "$HERE/ble_gatt_host.c" "${CORE_SRC[@]}" "$LIB_MBED" -lm -o "$T" || exit 4
echo BUILT
