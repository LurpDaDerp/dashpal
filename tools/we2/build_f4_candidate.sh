#!/usr/bin/env bash
# Build both F4 images for one per-eye binned gaze head line and check them, in one command:
#
#   tools/we2/build_f4_candidate.sh <line>        e.g. bins_both, bins_gate
#   tools/we2/build_f4_candidate.sh --ridge <name> <W_ridge npz> [<fold>, default all]
#                                                 e.g. --ridge V9_R192 build_models/gaze/rt3/W_ridge_v9r192.npz all
#
# Ridge mode (the C head, console 'x gz 1'): ridge_weights.py --fold writes the tracked dpv_gaze_ridge_w.h for the builds only
# (its original bytes are put back when the script ends, so the tree's installed header never changes; the generated one is
# kept as build_models/f4/dpv_gaze_ridge_w_<name>_<sha8>.h); production = DPV_F4_BOOT=1 with the C head at boot
# (-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_HEAD_BOOT=1, rate, tracker-only, VTS / AEC as the eye-head production), console twin =
# DPV_F4=1 -DDPV_GAZE_CHEAD=1 (boots as C; no eye head compiled, relief 1.0 as the F4 twin the ridge was fitted on);
# check_eye_elf.py --ridge <fold>; parity tests/test_we2_ridge_f4.py (C head vs the fit's numpy formula on DPV_RIDGE_ROWS F4 twin
# rows, default 3000, and the header vs the weight file bit for bit).
#
# 1. header: tools/we2/ridge_weights.py <line> --eye writes firmware/we2/app/dashpal_vision/dpv_gaze_eye_w.h from
#    build_models/gaze/rt3/chead_<line>.npz (the tree's header is replaced: it is never committed by this script);
#    a copy goes to build_models/f4/dpv_gaze_eye_w_<line>_<sha8>.h.
# 2. production image (no console; boots lm 192 + overlap, VTS 1312 / AEC 1308, eye head 2) and the console twin
#    (DPV_F4=1, C head + eye head, boots as C), with firmware/we2/tools/build.sh, one after the other (one SDK tree).
# 3. tools/we2/check_eye_elf.py on both ELFs (weights bit for bit vs the npz, header sha / inputs / gate; ITCM / DTCM use).
# 4. tests/test_we2_gze.py with DPV_CHEAD_NPZ = this npz on DPV_GZE_ROWS R192 rows (default 2000): C vs
#    rt3_chead.reference, gate < 0.05 deg (the test's own assert).
# 5. kept copies under a new name per build, named by their own sha256 prefix:
#    firmware/we2/build/output_f4_prod_<line>_<sha8>.img, output_c_x_f4_co_<line>_<sha8>.img (and the ELFs), and the list
#    build_models/f4/sha256_<line>_<stamp>.txt (npz, header, both images, both ELFs).
# Never writes a file that already exists: an image may be on its way to a board, and images are not byte-reproducible (the
# image tool signs every part with a new content certificate on each run; the ELF is identical). build.sh runs with a tag
# unique to this run (_f4_prod_<line>_<stamp>, _c_x_f4_co_<line>_<stamp>), and its products are renamed to the kept names.
# Every python run and both builds run in their own systemd scope inside dashpal-jobs.slice, no swap
# (build_orch/agents/COMMON.md "## Memory"; measured peaks: test 0.86 GB at 2000 rows, header / check under 50 MB).
# Environment: DPV_JOBS (make jobs, default 4), DPV_GZE_ROWS (default 2000). Exit non-zero at the first failure.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# builds and board flashes exclude each other: hold build_orch/we2_build.lock for the whole run (header, both builds,
# copies); DPV_WE2_LOCK_HELD=1 stops the inner build.sh from taking it again
if [ -z "${DPV_WE2_LOCK_HELD:-}" ]; then exec env DPV_WE2_LOCK_HELD=1 flock "$ROOT/build_orch/we2_build.lock" "$0" "$@"; fi
cd "$ROOT"
MODE=eye
if [ "${1:-}" = --ridge ]; then
  MODE=ridge
  LINE="${2:?usage: tools/we2/build_f4_candidate.sh --ridge <name> <npz> [fold]}"
  NPZ="$(realpath "${3:?usage: tools/we2/build_f4_candidate.sh --ridge <name> <npz> [fold]}")"
  FOLD="${4:-all}"
  HDR="$ROOT/firmware/we2/app/dashpal_vision/dpv_gaze_ridge_w.h"
else
  LINE="${1:?usage: tools/we2/build_f4_candidate.sh <line> | --ridge <name> <npz> [fold]}"
  NPZ="$ROOT/build_models/gaze/rt3/chead_$LINE.npz"
  HDR="$ROOT/firmware/we2/app/dashpal_vision/dpv_gaze_eye_w.h"
fi
OUT="$ROOT/firmware/we2/build"
KEEP="$ROOT/build_models/f4"
PY="$ROOT/.venv/bin/python"
STAMP="$(date +%Y%m%d_%H%M%S)"
[ -f "$NPZ" ] || { echo "no $NPZ" >&2; exit 2; }
mkdir -p "$KEEP"

scope() {   # scope <MemoryMax> <command...>
  local mem="$1"; shift
  systemd-run --user --scope -q --slice dashpal-jobs.slice -p MemoryMax="$mem" -p MemorySwapMax=0 "$@"
}
fresh() {   # fresh <path>: fail if it exists
  [ ! -e "$1" ] || { echo "$1 exists: refusing to overwrite it" >&2; exit 3; }
}
keep_as() {   # keep_as <src> <dst>: rename src to a name that must not exist yet
  fresh "$2"
  mv -n "$1" "$2"
  [ ! -e "$1" ] || { echo "rename $1 -> $2 failed" >&2; exit 3; }
}
sha8() { sha256sum "$1" | cut -c1-8; }

echo "== $(date '+%F %T') candidate $MODE $LINE from $NPZ${FOLD:+ fold $FOLD} (sha256 $(sha256sum "$NPZ" | cut -c1-16)), run $STAMP"
if [ "$MODE" = ridge ]; then
  ORIG="$(mktemp)"
  cp -p "$HDR" "$ORIG"
  trap 'cp -p "$ORIG" "$HDR"; rm -f "$ORIG"' EXIT   # the installed ridge header back, whatever happens
  scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/ridge_weights.py "$LINE" --npz "$NPZ" --fold "$FOLD"
  HKEEP="$KEEP/dpv_gaze_ridge_w_${LINE}_$(sha8 "$HDR").h"
else
  scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/ridge_weights.py "$LINE" --eye --npz "$NPZ"
  HKEEP="$KEEP/dpv_gaze_eye_w_${LINE}_$(sha8 "$HDR").h"
fi
[ -e "$HKEEP" ] && cmp -s "$HDR" "$HKEEP" || { fresh "$HKEEP"; cp "$HDR" "$HKEEP"; }

KEPT=()
build() {   # build <kind> <env assignments...>
  local kind="$1"; shift
  local tag="_${kind}_${LINE}_$STAMP"
  for f in "$OUT/output$tag.img" "$OUT/dashpal_vision$tag.elf"; do fresh "$f"; done
  echo "== $(date '+%F %T') build $kind (tag $tag)"
  scope 4G env DPV_JOBS="${DPV_JOBS:-4}" DPV_OUT_TAG="$tag" "$@" firmware/we2/tools/build.sh
  if [ "$MODE" = ridge ]; then
    scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/check_eye_elf.py "$OUT/dashpal_vision$tag.elf" "$NPZ" --ridge "$FOLD" --header "$HDR"
  else
    scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/check_eye_elf.py "$OUT/dashpal_vision$tag.elf" "$NPZ" --header "$HDR"
  fi
  local img="$OUT/output_${kind}_${LINE}_$(sha8 "$OUT/output$tag.img").img"
  local elf="$OUT/dashpal_vision_${kind}_${LINE}_$(sha8 "$OUT/dashpal_vision$tag.elf").elf"
  keep_as "$OUT/output$tag.img" "$img"
  if [ -e "$elf" ] && cmp -s "$OUT/dashpal_vision$tag.elf" "$elf"; then   # same ELF as an earlier run (builds are deterministic)
    rm -f "$OUT/dashpal_vision$tag.elf"
  else
    keep_as "$OUT/dashpal_vision$tag.elf" "$elf"
  fi
  echo "kept $img"
  KEPT+=("$img" "$elf")
}

if [ "$MODE" = ridge ]; then
  build f4_prod DPV_F4_BOOT=1 DPV_FAST_CROP=1 \
    DPV_EXTRA_COPT="-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_HEAD_BOOT=1 -DDPV_GAZE_RATE_BOOT=1 -DDPV_TRACK_ONLY=1 -DDPV_SENSOR_VTS=1312 -DDPV_SENSOR_AEC=1308"
  build c_x_f4_co DPV_F4=1 DPV_FAST_CROP=1 DPV_EXTRA_COPT="-DDPV_GAZE_CHEAD=1"
  echo "== $(date '+%F %T') parity (tests/test_we2_ridge_f4.py, DPV_RIDGE_ROWS=${DPV_RIDGE_ROWS:-3000})"
  scope 4G env PYTHONPATH="$ROOT" DPV_RIDGE_NPZ="$NPZ" DPV_RIDGE_FOLD="$FOLD" DPV_RIDGE_ROWS="${DPV_RIDGE_ROWS:-3000}" \
    DPV_RIDGE_HEADER="$HKEEP" "$PY" -B -m pytest tests/test_we2_ridge_f4.py -q -s -p no:cacheprovider
else
  build f4_prod DPV_F4_BOOT=1 DPV_FAST_CROP=1 \
    DPV_EXTRA_COPT="-DDPV_GAZE_EYE=1 -DDPV_GAZE_HEAD_BOOT=2 -DDPV_GAZE_RATE_BOOT=1 -DDPV_TRACK_ONLY=1 -DDPV_SENSOR_VTS=1312 -DDPV_SENSOR_AEC=1308"
  build c_x_f4_co DPV_F4=1 DPV_FAST_CROP=1 DPV_EXTRA_COPT="-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1"
  echo "== $(date '+%F %T') parity (tests/test_we2_gze.py, DPV_GZE_ROWS=${DPV_GZE_ROWS:-2000})"
  scope 4G env PYTHONPATH="$ROOT" DPV_CHEAD_NPZ="$NPZ" DPV_GZE_ROWS="${DPV_GZE_ROWS:-2000}" \
    "$PY" -B -m pytest tests/test_we2_gze.py -q -s -p no:cacheprovider
fi

LIST="$KEEP/sha256_${LINE}_$STAMP.txt"
fresh "$LIST"
(cd "$ROOT" && sha256sum "${NPZ#"$ROOT"/}" "${HKEEP#"$ROOT"/}" "${KEPT[@]#"$ROOT"/}") > "$LIST.tmp"
mv -n "$LIST.tmp" "$LIST"
echo "== $(date '+%F %T') done: $LIST"
cat "$LIST"
