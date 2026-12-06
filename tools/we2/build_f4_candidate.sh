#!/usr/bin/env bash
# Build both F4 images for one per-eye binned gaze head line and check them, in one command:
#
#   tools/we2/build_f4_candidate.sh <line>        e.g. bins_both, bins_gate
#
# 1. header: tools/we2/ridge_weights.py <line> --eye writes firmware/we2/app/dashpal_vision/dpv_gaze_eye_w.h from
#    build_models/gaze/rt3/chead_<line>.npz (the tree's header is replaced: it is never committed by this script);
#    a copy goes to build_models/f4/dpv_gaze_eye_w_<line>.h.
# 2. production image (no console; boots lm 192 + overlap, VTS 1312 / AEC 1308, eye head 2) and the console twin
#    (DPV_F4=1, C head + eye head, boots as C), with firmware/we2/tools/build.sh, one after the other (one SDK tree).
# 3. tools/we2/check_eye_elf.py on both ELFs (weights bit for bit vs the npz, header sha / inputs / gate; ITCM / DTCM use).
# 4. tests/test_we2_gze.py with DPV_CHEAD_NPZ = this npz on DPV_GZE_ROWS R192 rows (default 2000): C vs
#    rt3_chead.reference, gate < 0.05 deg (the test's own assert).
# 5. copies firmware/we2/build/output_f4_prod_<line>.img, output_c_x_f4_co_<line>.img (and their ELFs) and a sha256 list
#    build_models/f4/sha256_<line>.txt (npz, header, both images, both ELFs). Refuses to start if those copies exist.
# Every python run and both builds run in their own systemd scope inside dashpal-jobs.slice, no swap
# (build_orch/agents/COMMON.md "## Memory"; measured peaks: test 0.86 GB at 2000 rows, header / check under 50 MB).
# Environment: DPV_JOBS (make jobs, default 4), DPV_GZE_ROWS (default 2000). Exit non-zero at the first failure.
set -euo pipefail

LINE="${1:?usage: tools/we2/build_f4_candidate.sh <line>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
NPZ="$ROOT/build_models/gaze/rt3/chead_$LINE.npz"
HDR="$ROOT/firmware/we2/app/dashpal_vision/dpv_gaze_eye_w.h"
OUT="$ROOT/firmware/we2/build"
KEEP="$ROOT/build_models/f4"
PY="$ROOT/.venv/bin/python"
[ -f "$NPZ" ] || { echo "no $NPZ" >&2; exit 2; }
mkdir -p "$KEEP"
# Kept copies may be on a board already, and images are not byte-reproducible (the image tool's signatures differ on every
# run; the ELF is identical): never overwrite them. Move them away first to rebuild a line.
for f in "$OUT/output_f4_prod_$LINE.img" "$OUT/output_c_x_f4_co_$LINE.img" "$KEEP/sha256_$LINE.txt"; do
  [ -e "$f" ] && { echo "$f exists: refusing to overwrite a kept candidate (move it away to rebuild $LINE)" >&2; exit 3; }
done

scope() {   # scope <MemoryMax> <command...>
  local mem="$1"; shift
  systemd-run --user --scope -q --slice dashpal-jobs.slice -p MemoryMax="$mem" -p MemorySwapMax=0 "$@"
}

echo "== $(date '+%F %T') candidate $LINE from $NPZ (sha256 $(sha256sum "$NPZ" | cut -c1-16))"
scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/ridge_weights.py "$LINE" --eye --npz "$NPZ"
cp "$HDR" "$KEEP/dpv_gaze_eye_w_$LINE.h"

build() {   # build <tag> <env assignments...>
  local tag="$1"; shift
  echo "== $(date '+%F %T') build $tag"
  scope 4G env DPV_JOBS="${DPV_JOBS:-4}" DPV_OUT_TAG="$tag" "$@" firmware/we2/tools/build.sh
  scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/check_eye_elf.py "$OUT/dashpal_vision$tag.elf" "$NPZ" --header "$HDR"
  cp "$OUT/output$tag.img" "$OUT/output${tag}_$LINE.img"
  cp "$OUT/dashpal_vision$tag.elf" "$OUT/dashpal_vision${tag}_$LINE.elf"
}

build _f4_prod DPV_F4_BOOT=1 DPV_FAST_CROP=1 \
  DPV_EXTRA_COPT="-DDPV_GAZE_EYE=1 -DDPV_GAZE_HEAD_BOOT=2 -DDPV_GAZE_RATE_BOOT=1 -DDPV_TRACK_ONLY=1 -DDPV_SENSOR_VTS=1312 -DDPV_SENSOR_AEC=1308"
build _c_x_f4_co DPV_F4=1 DPV_FAST_CROP=1 DPV_EXTRA_COPT="-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1"

echo "== $(date '+%F %T') parity (tests/test_we2_gze.py, DPV_GZE_ROWS=${DPV_GZE_ROWS:-2000})"
scope 4G env PYTHONPATH="$ROOT" DPV_CHEAD_NPZ="$NPZ" DPV_GZE_ROWS="${DPV_GZE_ROWS:-2000}" \
  "$PY" -B -m pytest tests/test_we2_gze.py -q -s -p no:cacheprovider

(cd "$ROOT" && sha256sum "build_models/gaze/rt3/chead_$LINE.npz" "build_models/f4/dpv_gaze_eye_w_$LINE.h" \
  "firmware/we2/build/output_f4_prod_$LINE.img" "firmware/we2/build/output_c_x_f4_co_$LINE.img" \
  "firmware/we2/build/dashpal_vision_f4_prod_$LINE.elf" "firmware/we2/build/dashpal_vision_c_x_f4_co_$LINE.elf") \
  > "$KEEP/sha256_$LINE.txt.tmp"
mv "$KEEP/sha256_$LINE.txt.tmp" "$KEEP/sha256_$LINE.txt"
echo "== $(date '+%F %T') done: $KEEP/sha256_$LINE.txt"
cat "$KEEP/sha256_$LINE.txt"
