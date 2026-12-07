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
#   DPV_L0_PROBE=1   the L0 probe build (app/dashpal_vision/dpv_l0_probe.c, firmware/we2/README.md "L0 probe"): adds
#                    -DDPV_L0_PROBE=1 and names the products dashpal_vision_l0.elf / output_l0.img (DPV_OUT_TAG=_l0), so the
#                    shipped build/output.img is never overwritten.
#   DPV_L0_CAND=1    the L0 probe build plus the landmark student candidate timing (dpv_l0_cand.h from
#                    tools/we2/l2_candidates.py plan): implies DPV_L0_PROBE=1, products dashpal_vision_l0c.elf / output_l0c.img.
#   DPV_L0_CAND_HDR=<path>  with DPV_L0_CAND=1: another candidate table (dpv_l0_cand.h format), copied for this build only to
#                    app/dashpal_vision/dpv_l0_cand_ext.h (-DDPV_L0_CAND_EXT=1, removed when the build ends); the tree's
#                    dpv_l0_cand.h is not touched. DPV_L0_CAND_PLAN=<flash plan json> checks the table against the plan and
#                    the part files first (tools/we2/check_l0_cand.py) and stops on a mismatch.
#   DPV_CROP_PROF=1  crop profile (track L, item 3): -DDPV_CROP_PROF=1 -DMPG_WARP_STATS=1, a "crp boot" line (cache and MPU
#                    state) and two "crp" lines after each "tim" line; products tagged _cp.
#   DPV_GAZE_RIDGE=1 the ridge gaze head in C (dpv_gaze_ridge.c, weights app/dashpal_vision/dpv_gaze_ridge_w.h from
#                    tools/we2/ridge_weights.py <arm>) instead of the int8 gaze graphs; products tagged _rg.
#   DPV_FAST_CROP=1  the fast crop (-DMPG_WARP_FILL=1): the letterbox fill, and the landmark crop with no scalar pixel (inside
#                    span on Helium without a test, exact vector edge groups), byte-identical to the host twin; mpgraph is
#                    compiled without FP contraction (as the twin); tag _fc.
#   DPV_FAST_FRAME=1 track L item 5: Y plane in SRAM2 and U/V in their own buffer (frame out of the arena, next capture
#                    during the landmark Invoke), sensor at 32 fps (VTS 0x3D8, AEC max VTS - 4, no night extension), gaze on
#                    every frame (DPV_GAZE_FULL_RATE_US 200000), tim adds age= and sk=; tag _ff.
#   DPV_TIM_AGE=1    only the tim fields age= and sk= (for a baseline of the shipped pipeline); tag _ta.
#   DPV_FP_STRICT=1  -ffp-contract=off for the whole build: no fused multiply-add, as the host twin (host/Makefile FPC);
#                    the board-vs-twin check of the C stages (crop, decode, measure, gaze features); tag _fp.
#   DPV_F4=1         the F4 two-stage landmark stage beside configuration C (app/dashpal_vision/dpv_f4.h, console 'x lm 192|256',
#                    boots as C); implies DPV_CONSOLE=1; checks dpv_f4_parts.h against the part files (tools/we2/f4_plan.py).
#   DPV_F4_BOOT=1    production F4: boots in the F4 stage (192, frame released early; C if a part fails its hash, copy or load),
#                    no console unless DPV_CONSOLE=1; tag _f4b. Sensor and pipeline defaults through DPV_EXTRA_COPT
#                    (e.g. -DDPV_SENSOR_VTS=1312 -DDPV_TRACK_ONLY=1 -DDPV_GAZE_CHEAD=1 -DDPV_GAZE_HEAD_BOOT=1 -DDPV_GAZE_RATE_BOOT=1).
#   DPV_OUT_DIR      folder for the products (default firmware/we2/build): a fresh folder keeps a build away from the files
#                    of record there (build_orch/agents/COMMON.md)
#   DPV_OUT_TAG      suffix of the products (dashpal_vision<TAG>.elf, size<TAG>.txt, output<TAG>.img); empty by default.
#   DPV_JOBS         make jobs (default 8).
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

# Build/flash exclusion (2026-12-06 00:53 incident: a rebuild rewrote an image while it was being sent to the Grove). Every
# build holds build_orch/we2_build.lock for its whole run; tools/hw/grove_flash.sh holds the same lock for a whole flash.
if [ -z "${DPV_WE2_LOCK_HELD:-}" ]; then
  _lock_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
  mkdir -p "$_lock_root/build_orch"
  exec env DPV_WE2_LOCK_HELD=1 flock "$_lock_root/build_orch/we2_build.lock" "${BASH_SOURCE[0]}" "$@"
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WE2="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$WE2/../.." && pwd)"
SDK="${DPV_SDK_DIR:-$WE2/third_party/Seeed_Grove_Vision_AI_Module_V2}"
EPII="$SDK/EPII_CM55M_APP_S"
APP="$WE2/app/dashpal_vision"
OUT="${DPV_OUT_DIR:-$WE2/build}"
LINK="$EPII/app/scenario_app/dashpal_vision"
OBJ="$EPII/obj_epii_evb_icv30_bdv10"
ELF="$OBJ/gnu_epii_evb_WLCSP65/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf"
IMG="$SDK/we2_image_gen_local"
PY="$ROOT/.venv/bin/python"

DO_IMAGE=1
KEEP=0
TAG="${DPV_OUT_TAG:-}"
OPT_TAG=""
if [ "${DPV_FAST_CROP:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DMPG_WARP_FILL=1"
  OPT_TAG="${OPT_TAG}_fc"
fi
if [ "${DPV_GAZE_RIDGE:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_GAZE_RIDGE=1"
  OPT_TAG="${OPT_TAG}_rg"
fi
if [ "${DPV_FAST_FRAME:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_FAST_FRAME=1 -DDPV_FRAME_SPLIT=1 -DDPV_SENSOR_32FPS=1 -DDPV_TIM_AGE=1 -DDPV_AIM_LEAN=1"
  OPT_TAG="${OPT_TAG}_ff"
elif [ "${DPV_TIM_AGE:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_TIM_AGE=1"
  OPT_TAG="${OPT_TAG}_ta"
fi
if [ "${DPV_AIM_LEAN:-0}" = 1 ] && [ "${DPV_FAST_FRAME:-0}" != 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_AIM_LEAN=1"
  OPT_TAG="${OPT_TAG}_al"
fi
if [ "${DPV_F4_BOOT:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_F4=1 -DDPV_F4_BOOT=1"
  OPT_TAG="${OPT_TAG}_f4b"
  "$ROOT/.venv/bin/python" -B "$ROOT/tools/we2/f4_plan.py" --check || exit 1
elif [ "${DPV_F4:-0}" = 1 ]; then
  DPV_CONSOLE=1   # F4 switches at run time through the console
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_F4=1"
  OPT_TAG="${OPT_TAG}_f4"
  "$ROOT/.venv/bin/python" -B "$ROOT/tools/we2/f4_plan.py" --check || exit 1
fi
if [ "${DPV_CONSOLE:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_CONSOLE=1"
  OPT_TAG="${OPT_TAG}_co"
fi
if [ "${DPV_FP_STRICT:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -ffp-contract=off"
  OPT_TAG="${OPT_TAG}_fp"
fi
if [ "${DPV_CROP_PROF:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_CROP_PROF=1 -DMPG_WARP_STATS=1"
  OPT_TAG="${OPT_TAG}_cp"
fi
[ -n "$TAG" ] || TAG="$OPT_TAG"
if [ "${DPV_L0_CAND:-0}" = 1 ]; then
  DPV_L0_PROBE=1
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_L0_CAND=1"
  TAG="${DPV_OUT_TAG:-_l0c}"
  if [ -n "${DPV_L0_CAND_HDR:-}" ]; then
    if [ -n "${DPV_L0_CAND_PLAN:-}" ]; then
      "$ROOT/.venv/bin/python" -B "$ROOT/tools/we2/check_l0_cand.py" "$DPV_L0_CAND_HDR" "$DPV_L0_CAND_PLAN" || exit 1
    fi
    cp "$DPV_L0_CAND_HDR" "$ROOT/firmware/we2/app/dashpal_vision/dpv_l0_cand_ext.h"
    DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_L0_CAND_EXT=1"
  fi
fi
if [ "${DPV_L0_PROBE:-0}" = 1 ]; then
  DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_L0_PROBE=1"
  [ -n "$TAG" ] || TAG=_l0
fi
[ -n "$TAG" ] || [ "${DPV_L0_PROBE:-0}" = 0 ] || { echo "the L0 probe build needs an output tag" >&2; exit 2; }
export DPV_EXTRA_COPT   # gen_models_info.py reads it (DPV_FRAME_SPLIT memory plan)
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

# the image tool rewrites its content certificate files (tracked in the SDK) and leaves listing files: kept and put back
IMG_TOUCHED="secureboot_tool/cert/ICVSBContent.crt secureboot_tool/cert/ICVSBContent_Cert.txt secureboot_tool/cert/Images.txt secureboot_tool/sb_content_cert.log"
IMG_SNAP="$(mktemp -d)"
for f in $IMG_TOUCHED; do [ -f "$IMG/$f" ] && mkdir -p "$IMG_SNAP/$(dirname "$f")" && cp -p "$IMG/$f" "$IMG_SNAP/$f"; done
img_restore() {
  for f in $IMG_TOUCHED; do [ -f "$IMG_SNAP/$f" ] && cp -p "$IMG_SNAP/$f" "$IMG/$f"; done
  rm -f "$IMG/Images.txt" "$IMG/Images_ForSendData.txt" "$IMG/input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.map"
}

cleanup() {
  img_restore
  rm -f "$ROOT/firmware/we2/app/dashpal_vision/dpv_l0_cand_ext.h"   # DPV_L0_CAND_HDR's build-time copy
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
make -C "$EPII" APP_TYPE=dashpal_vision GNU_TOOLPATH=/usr/bin ADT_COPT="-D__int64_t_defined=1 ${DPV_EXTRA_COPT:-}" ADT_CXXOPT="${DPV_EXTRA_COPT:-}" $FORCE -j"${DPV_JOBS:-8}" \
  > "$OUT/build$TAG.log" 2>&1
RC=$?
set -e
grep -E "(error|warning):" "$OUT/build$TAG.log" | grep -E "dashpal_vision|/mpgraph/|/dp_link/" | sort -u > "$OUT/warnings_ours$TAG.txt" || true
grep -cE "error:" "$OUT/build$TAG.log" > "$OUT/error_count$TAG.txt" || true
if [ "$RC" != 0 ] || [ ! -f "$ELF" ]; then
  echo "build FAILED (make exit $RC); see $OUT/build$TAG.log" >&2
  grep -E "error" "$OUT/build$TAG.log" | head -40 >&2 || true
  exit 1
fi
cp "$ELF" "$OUT/dashpal_vision$TAG.elf"
cp "${ELF%.elf}.map" "$OUT/dashpal_vision$TAG.map" 2>/dev/null || true
/usr/bin/arm-none-eabi-size -A "$OUT/dashpal_vision$TAG.elf" > "$OUT/size$TAG.txt"
/usr/bin/arm-none-eabi-size "$OUT/dashpal_vision$TAG.elf"
VAR="${DPV_LMK_VARIANT:-a16w8}"
if [ -z "$TAG" ]; then
  cp "$OUT/dashpal_vision.elf" "$OUT/dashpal_vision_$VAR.elf"
  cp "$OUT/size.txt" "$OUT/size_$VAR.txt"
  [ -f "$OUT/dashpal_vision.map" ] && cp "$OUT/dashpal_vision.map" "$OUT/dashpal_vision_$VAR.map"
fi
echo "landmark variant: $VAR${TAG:+, products tagged $TAG}"
echo "warnings in our code: $(wc -l < "$OUT/warnings_ours$TAG.txt") (list: $OUT/warnings_ours$TAG.txt)"

if [ "$DO_IMAGE" = 1 ]; then
  cp "$OUT/dashpal_vision$TAG.elf" "$IMG/input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf"
  set +e
  (cd "$IMG" && ./we2_local_image_gen project_case1_blp_wlcsp.json) > "$OUT/image_gen$TAG.log" 2>&1
  IRC=$?
  set -e
  if [ "$IRC" = 0 ] && [ -f "$IMG/output_case1_sec_wlcsp/output.img" ]; then
    cp "$IMG/output_case1_sec_wlcsp/output.img" "$OUT/output$TAG.img"
    echo "image: $OUT/output$TAG.img ($(stat -c %s "$OUT/output$TAG.img") bytes)"
  else
    echo "image generation failed (exit $IRC, see $OUT/image_gen$TAG.log). Make it by hand:" >&2
    echo "  cp $OUT/dashpal_vision$TAG.elf $IMG/input_case1_secboot/EPII_CM55M_gnu_epii_evb_WLCSP65_s.elf" >&2
    echo "  cd $IMG && ./we2_local_image_gen project_case1_blp_wlcsp.json" >&2
    echo "  cp $IMG/output_case1_sec_wlcsp/output.img $OUT/output$TAG.img" >&2
  fi
fi

cleanup
rm -rf "$IMG_SNAP"
trap - EXIT
AFTER="$(sdk_state)"
if [ "$BEFORE" != "$AFTER" ]; then
  echo "the SDK tree changed during the build:" >&2
  diff <(echo "$BEFORE") <(echo "$AFTER") >&2 || true
  exit 1
fi
echo "SDK tree unchanged; ELF: $OUT/dashpal_vision$TAG.elf"
