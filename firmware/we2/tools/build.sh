#!/usr/bin/env bash
# Build the dashpal_vision WE2 app with the Himax SDK's make, copy the ELF (and, if the image tool runs, output.img) to
# firmware/we2/build/, and leave the SDK tree as it was.
#
#   firmware/we2/tools/build.sh             build + image
#   firmware/we2/tools/build.sh --no-image  build only
#   firmware/we2/tools/build.sh --keep      keep the SDK's object folder and the app symlink (for debugging)
#
# Environment:
#   DPV_EXTRA_COPT   extra compiler flags for the whole build (C and C++), e.g. "-DDPV_UART1_RX_INT=1" (UART interrupt receive) or
#                    "-DDPV_ORIENT_ROLL_CORRECT=1 -DDPV_ORIENT_SEARCH_LOCKED=1" (orientation behaviours outside the contract)
#   DPV_LMK_VARIANT  landmark model variant and memory plan: a16w8 (default) or qat8 (tools/we2/gen_models_info.py,
#                    dpv_config.h). Each build also leaves dashpal_vision_<variant>.elf/.map and size_<variant>.txt.
#   DPV_ALLOW_FAILED_LMK=1  needed to build a landmark variant that models_manifest.json marks as failing its gates (T9's
#                    qat8): memory-plan builds only; the generator then writes DPV_LMK_FAILS_GATES 1 into dpv_build_cfg.h.
#   DPV_SDK_DIR      build against another copy of the SDK (for example a pristine export of the pinned commit, see
#                    firmware/we2/README.md); without a .git folder the before/after check compares a file listing.
#
# Note: the SDK's object folder obj_epii_evb_icv30_bdv10/ is shared by every SDK app; this script deletes it before and
# after the build (it holds only build output).
#
# What it touches in the SDK tree, and removes again at the end:
#   EPII_CM55M_APP_S/app/scenario_app/dashpal_vision        symlink to firmware/we2/app/dashpal_vision
#   EPII_CM55M_APP_S/obj_epii_evb_icv30_bdv10/              the SDK's object folder (build output)
#   we2_image_gen_local/input_case1_secboot/*.elf, we2_image_gen_local/output_case1_sec_wlcsp/   (image tool in/out)
# Every SDK library is taken prebuilt (*_FORCE_PREBUILT=y): building a library from source makes the SDK copy it over its
# tracked prebuilt_libs/ files, which this script must not do. The script compares `git status` of the SDK before and
# after and fails if anything else changed.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WE2="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$WE2/../.." && pwd)"
SDK="${DPV_SDK_DIR:-$WE2/third_party/Seeed_Grove_Vision_AI_Module_V2}"
EPII="$SDK/EPII_CM55M_APP_S"
APP="$WE2/app/dashpal_vision"
OUT="$WE2/build"
LINK="$EPII/app/scenario_app/dashpal_vision"
OBJ="$EPII/obj_epii_evb_icv30_bdv10"
ELF="$OBJ/gnu_epii_evb_WLCSP65/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf"
IMG="$SDK/we2_image_gen_local"
PY="$ROOT/.venv/bin/python"

DO_IMAGE=1
KEEP=0
for a in "$@"; do
  case "$a" in
    --no-image) DO_IMAGE=0 ;;
    --keep) KEEP=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

[ -n "${DPV_SDK_DIR:-}" ] || "$HERE/fetch_sdk.sh"
mkdir -p "$OUT"
if [ -d "$SDK/.git" ] || [ -f "$SDK/.git" ]; then
  sdk_state() { git -C "$SDK" status --porcelain --untracked-files=all --ignored | grep -v "obj_epii_evb_icv30_bdv10" | sort; }
else
  sdk_state() { (cd "$SDK" && find . \( -path ./EPII_CM55M_APP_S/obj_epii_evb_icv30_bdv10 -prune \) -o \( -type f -o -type l \) -printf '%P %s %T@\n' | sort); }
fi
BEFORE="$(sdk_state)"

cleanup() {
  if [ "$KEEP" = 0 ]; then
    [ -L "$LINK" ] && rm -f "$LINK"
    rm -rf "$OBJ"
  fi
  rm -f "$EPII/objs.in"   # make's link list; make deletes it only after a successful link
  rm -f "$IMG/input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf"
  rm -rf "$IMG/output_case1_sec_wlcsp"
}
trap cleanup EXIT

# model sizes, hashes and flash offsets from the manifests -> dpv_models_info.h, build/flash_plan.json
"$PY" -B "$ROOT/tools/we2/gen_models_info.py"

if [ -e "$LINK" ] && [ ! -L "$LINK" ]; then
  echo "$LINK exists and is not a symlink: refusing to touch it" >&2
  exit 1
fi
ln -sfn "$APP" "$LINK"
rm -rf "$OBJ"   # a fresh object folder (older builds of other apps may have left one)

FORCE="EXTDEV_LIB_FORCE_PREBUILT=y DRIVER_LIB_FORCE_PREBUILT=y AUD_LIB_FORCE_PREBUILT=y C_LIB_FORCE_PREBUILT=y"
FORCE="$FORCE CMSIS_DSP_LIB_FORCE_PREBUILT=y CMSIS_NN_LIB_FORCE_PREBUILT=y COMMON_LIB_FORCE_PREBUILT=y"
FORCE="$FORCE HXEVENT_LIB_FORCE_PREBUILT=y HXMB_LIB_FORCE_PREBUILT=y I2CCOMM_LIB_FORCE_PREBUILT=y"
FORCE="$FORCE IMGPROC_LIB_FORCE_PREBUILT=y PWRMGMT_LIB_FORCE_PREBUILT=y SENSORDP_LIB_FORCE_PREBUILT=y"
FORCE="$FORCE SPIEEPROM_LIB_FORCE_PREBUILT=y SPIPSRAM_LIB_FORCE_PREBUILT=y SPIPTL_LIB_FORCE_PREBUILT=y"
FORCE="$FORCE TPGDP_LIB_FORCE_PREBUILT=y MWCLI_LIB_FORCE_PREBUILT=y TZ_CFG_FORCE_PREBUILT=y INFERENCE_FORCE_PREBUILT=y"
FORCE="$FORCE CUSTOMER_FORCE_PREBUILT=y CCONTROL_FORCE_PREBUILT=y"

set +e
# shellcheck disable=SC2086
make -C "$EPII" APP_TYPE=dashpal_vision GNU_TOOLPATH=/usr/bin ADT_COPT="-D__int64_t_defined=1 ${DPV_EXTRA_COPT:-}" ADT_CXXOPT="${DPV_EXTRA_COPT:-}" $FORCE -j"$(nproc)" \
  > "$OUT/build.log" 2>&1
RC=$?
set -e
grep -E "(error|warning):" "$OUT/build.log" | grep -E "dashpal_vision|/mpgraph/|/dp_link/" | sort -u > "$OUT/warnings_ours.txt" || true
grep -cE "error:" "$OUT/build.log" > "$OUT/error_count.txt" || true
if [ "$RC" != 0 ] || [ ! -f "$ELF" ]; then
  echo "build FAILED (make exit $RC); see $OUT/build.log" >&2
  grep -E "error" "$OUT/build.log" | head -40 >&2 || true
  exit 1
fi
cp "$ELF" "$OUT/dashpal_vision.elf"
cp "${ELF%.elf}.map" "$OUT/dashpal_vision.map" 2>/dev/null || true
/usr/bin/arm-none-eabi-size -A "$OUT/dashpal_vision.elf" > "$OUT/size.txt"
/usr/bin/arm-none-eabi-size "$OUT/dashpal_vision.elf"
VAR="${DPV_LMK_VARIANT:-a16w8}"
cp "$OUT/dashpal_vision.elf" "$OUT/dashpal_vision_$VAR.elf"
cp "$OUT/size.txt" "$OUT/size_$VAR.txt"
[ -f "$OUT/dashpal_vision.map" ] && cp "$OUT/dashpal_vision.map" "$OUT/dashpal_vision_$VAR.map"
echo "landmark variant: $VAR"
echo "warnings in our code: $(wc -l < "$OUT/warnings_ours.txt") (list: $OUT/warnings_ours.txt)"

if [ "$DO_IMAGE" = 1 ]; then
  cp "$OUT/dashpal_vision.elf" "$IMG/input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf"
  set +e
  (cd "$IMG" && ./we2_local_image_gen project_case1_blp_wlcsp.json) > "$OUT/image_gen.log" 2>&1
  IRC=$?
  set -e
  if [ "$IRC" = 0 ] && [ -f "$IMG/output_case1_sec_wlcsp/output.img" ]; then
    cp "$IMG/output_case1_sec_wlcsp/output.img" "$OUT/output.img"
    echo "image: $OUT/output.img ($(stat -c %s "$OUT/output.img") bytes)"
  else
    echo "image generation failed (exit $IRC, see $OUT/image_gen.log). Make it by hand:" >&2
    echo "  cp $OUT/dashpal_vision.elf $IMG/input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf" >&2
    echo "  cd $IMG && ./we2_local_image_gen project_case1_blp_wlcsp.json" >&2
    echo "  cp $IMG/output_case1_sec_wlcsp/output.img $OUT/output.img" >&2
  fi
fi

cleanup
trap - EXIT
AFTER="$(sdk_state)"
if [ "$BEFORE" != "$AFTER" ]; then
  echo "the SDK tree changed during the build:" >&2
  diff <(echo "$BEFORE") <(echo "$AFTER") >&2 || true
  exit 1
fi
echo "SDK tree unchanged; ELF: $OUT/dashpal_vision.elf"
