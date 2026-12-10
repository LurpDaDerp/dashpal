#!/usr/bin/env bash
# Host build of the XIAO app (firmware/host/xiao_sim/README.md): main.cpp, the engine wrapper and dms_engine, the
# vision-board link core, the sound selection, the settings, the trip log and the Bluetooth link cores, around ble_sim.c's
# line protocol. Everything lands in firmware/host/build/:
#
#   xiao_sim        the engine in its parity arithmetic (DMS_ENGINE_NP_ROUNDING=1): its events match dms4 frame by frame
#   xiao_sim_fast   the engine in the device's arithmetic (DMS_ENGINE_FAST_GEOMETRY=1, as the ESP-IDF build)
#
# The mbedTLS library comes from firmware/host/build_ble.sh (run first). A target is rebuilt when it is missing or older
# than a source (or with --force). Prints BUILT when it built anything. Exit 3: a source is missing; exit 4: a compiler error.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$HOST/../.." && pwd)"
MAIN="$ROOT/firmware/xiao_esp32s3_sense/main"
ENG="$ROOT/firmware/components/dms_engine"
CORE="$ROOT/firmware/components/dms_core"
DPL="$ROOT/firmware/common/dp_link"
OUT="$HOST/build"
IDF="${IDF_PATH:-$HOME/esp/esp-idf}"
MBED="$IDF/components/mbedtls/mbedtls"
CJSON="$IDF/components/json/cJSON"
CC="${CC:-cc}"
CXX="${CXX:-c++}"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

"$HOST/build_ble.sh" >/dev/null || exit $?
LIB_MBED="$OUT/mbedtls/libmbedcrypto.a"

C_SRC=("$HERE/xiao_sim_ble.c" "$HERE/xiao_sim_app.c" "$MAIN/app_engine.c" "$MAIN/app_engine_dms.c" "$MAIN/we2_link.c"
       "$MAIN/link_clock.c" "$MAIN/engine_clock.c" "$MAIN/alert_sounds.c" "$MAIN/app_settings.c" "$MAIN/buzzer_pattern.c" "$MAIN/buzzer_tones.c" "$MAIN/sound_log.c" "$MAIN/pair_tick.c" "$MAIN/track_gate.c" "$MAIN/trip_log.c"
       "$HOST/trip_log_host.c" "$MAIN/aim_flag.c" "$MAIN/ble_proto.c" "$MAIN/ble_link.c" "$MAIN/ble_view.c" "$MAIN/ble_auth.c"
       "$MAIN/ble_crypto_mbedtls.c" "$DPL/dp_link.c" "$CORE/src/dms_config_gen.c" "$CJSON/cJSON.c")
ENG_SRC=("$ENG"/src/*.c)
CXX_SRC=("$MAIN/main.cpp")
DEPS=("${C_SRC[@]}" "${ENG_SRC[@]}" "${CXX_SRC[@]}" "$HOST/ble_sim.c" "$HERE"/*.h "$HERE"/shim/*.h "$HERE"/shim/freertos/*.h "$MAIN"/*.h
      "$ENG"/include/*.h "$ENG"/src/*.h "$CORE"/include/*.h "$DPL/dp_link.h" "$HERE/build.sh")
for f in "${DEPS[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 3; }; done

INC=(-I"$HERE/shim" -I"$HERE" -I"$MAIN" -I"$CORE/include" -I"$ENG/include" -I"$ENG/src" -I"$DPL" -I"$CJSON" -isystem "$MBED/include")
WRAP="-Wl,--wrap=app_engine_frame,--wrap=app_engine_tick,--wrap=app_engine_recalibrate,--wrap=app_engine_tag_last_alert,--wrap=app_engine_new_trip"

stale() {
    local t="$1"; shift
    [ $FORCE = 1 ] && return 0
    [ -e "$t" ] || return 0
    for d in "$@"; do [ "$d" -nt "$t" ] && return 0; done
    return 1
}

built=0
build_variant() {   # build_variant <output> <engine defines...>
    local bin="$1"; shift
    stale "$OUT/$bin" "${DEPS[@]}" "$LIB_MBED" || return 0
    local obj="$OUT/xiao_sim_obj/$bin"
    rm -rf "$obj" && mkdir -p "$obj" || exit 4
    local objs=()
    for s in "${C_SRC[@]}"; do
        local o="$obj/$(basename "$s").o"
        "$CC" -O2 -g -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers "${INC[@]}" -c "$s" -o "$o" || exit 4
        objs+=("$o")
    done
    for s in "${ENG_SRC[@]}"; do   # the engine with its own flags (ESP-IDF CMakeLists: no FMA contraction)
        local o="$obj/eng_$(basename "$s").o"
        "$CC" -O2 -g -std=c99 -ffp-contract=off -Wall -Wextra -Wno-unused-parameter "$@" -I"$ENG/include" -I"$ENG/src" -c "$s" -o "$o" || exit 4
        objs+=("$o")
    done
    "$CXX" -O2 -g -std=gnu++17 -Wall -Wextra -Wno-missing-field-initializers "${INC[@]}" -c "$MAIN/main.cpp" -o "$obj/main.cpp.o" || exit 4
    objs+=("$obj/main.cpp.o")
    "$CXX" "${objs[@]}" "$LIB_MBED" $WRAP -lpthread -lm -o "$OUT/$bin" || exit 4
    built=1
}

build_variant xiao_sim -DDMS_ENGINE_NP_ROUNDING=1
build_variant xiao_sim_fast -DDMS_ENGINE_FAST_GEOMETRY=1
[ $built = 1 ] && echo BUILT
exit 0
