#!/usr/bin/env bash
# Build the camera console twin (DPV_TWIN_CAM: snap, cam lock, cam mode 1|2, cam reg, lrun; dpv_console.h "Camera twin") of the
# shipped E1 configuration, and a production rebuild that proves the twin's #if blocks leave production unchanged.
#
#   tools/we2/build_twin_cam.sh
#
# 1. Both E1 weight headers are written as the production build wrote them (ridge V9_R192 fold all, eye head bins_gate),
#    checked byte for byte against the kept headers of the production image b49a93e0 (build_models/f4/
#    dpv_gaze_ridge_w_V9_R192_18ec2fb4.h, dpv_gaze_eye_w_bins_gate_e8aecc9b.h); the tree's headers are put back at the end.
# 2. Into a NEW folder firmware/we2/build_twincam_<stamp>/ (no file of record there):
#    twin  = the E1 console twin's flags (DPV_F4=1 DPV_FAST_CROP=1 -DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1 -DDPV_F4_EAR_SRC=2)
#            plus -DDPV_TWIN_CAM=1, tag _twincam;
#    prod  = the production flags of b49a93e0, tag _prodcheck: its loadable content (objcopy -O binary) must equal the
#            production ELF of record (dashpal_vision_f4_prod_E1_V9_R192_bins_gate_ear2_4fc07c97.elf), else the script fails.
# 3. tools/we2/check_eye_elf.py on the twin ELF (weights bit for bit); section sizes of the twin against the E1 twin of record
#    from copies of the maps (sizes_vs_record.txt); sha256 list of everything in the folder.
# Nothing is flashed. Each build and python run is a systemd scope in dashpal-jobs.slice without swap.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -z "${DPV_WE2_LOCK_HELD:-}" ]; then exec env DPV_WE2_LOCK_HELD=1 flock "$ROOT/build_orch/we2_build.lock" "$0" "$@"; fi
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/firmware/we2/build_twincam_$STAMP"
REC="$ROOT/firmware/we2/build"
NPZ="$ROOT/build_models/gaze/rt3/W_ridge_v9r192.npz"
ENPZ="$ROOT/build_models/gaze/rt3/chead_bins_gate.npz"
HDR="$ROOT/firmware/we2/app/dashpal_vision/dpv_gaze_ridge_w.h"
EHDR="$ROOT/firmware/we2/app/dashpal_vision/dpv_gaze_eye_w.h"
HREC="$ROOT/build_models/f4/dpv_gaze_ridge_w_V9_R192_18ec2fb4.h"
EREC="$ROOT/build_models/f4/dpv_gaze_eye_w_bins_gate_e8aecc9b.h"
PROD_ELF="$REC/dashpal_vision_f4_prod_E1_V9_R192_bins_gate_ear2_4fc07c97.elf"
TWIN_REC_MAP="$REC/dashpal_vision_c_x_f4_co_E1_V9_R192_bins_gate_ear2_20261206_042335.map"
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 3; }
mkdir -p "$OUT"
scope() { local mem="$1"; shift; systemd-run --user --scope -q --slice dashpal-jobs.slice -p MemoryMax="$mem" -p MemorySwapMax=0 "$@"; }

echo "== $(date '+%F %T') camera twin build into $OUT"
ORIG="$(mktemp)"; EORIG="$(mktemp)"
cp -p "$HDR" "$ORIG"; cp -p "$EHDR" "$EORIG"
trap 'cp -p "$ORIG" "$HDR"; cp -p "$EORIG" "$EHDR"; rm -f "$ORIG" "$EORIG"' EXIT
scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/ridge_weights.py V9_R192 --npz "$NPZ" --fold all
scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/ridge_weights.py bins_gate --eye --npz "$ENPZ"
cmp "$HDR" "$HREC" || { echo "ridge header differs from the production one" >&2; exit 4; }
cmp "$EHDR" "$EREC" || { echo "eye header differs from the production one" >&2; exit 4; }
echo "headers equal to the production image's (18ec2fb4, e8aecc9b)"

EAR=" -DDPV_F4_EAR_SRC=2"
scope 4G env DPV_JOBS="${DPV_JOBS:-4}" DPV_OUT_DIR="$OUT" DPV_OUT_TAG=_twincam DPV_F4=1 DPV_FAST_CROP=1 \
  DPV_EXTRA_COPT="-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1$EAR -DDPV_TWIN_CAM=1" firmware/we2/tools/build.sh
scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/check_eye_elf.py "$OUT/dashpal_vision_twincam.elf" "$NPZ" --ridge all --header "$HDR"
scope 1G env PYTHONPATH="$ROOT" "$PY" -B tools/we2/check_eye_elf.py "$OUT/dashpal_vision_twincam.elf" "$ENPZ" --header "$EHDR"

scope 4G env DPV_JOBS="${DPV_JOBS:-4}" DPV_OUT_DIR="$OUT" DPV_OUT_TAG=_prodcheck DPV_F4_BOOT=1 DPV_FAST_CROP=1 \
  DPV_EXTRA_COPT="-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1 -DDPV_GAZE_HEAD_BOOT=3 -DDPV_GAZE_RATE_BOOT=1 -DDPV_TRACK_ONLY=1 -DDPV_SENSOR_VTS=1312 -DDPV_SENSOR_AEC=1308$EAR" \
  firmware/we2/tools/build.sh --no-image
arm-none-eabi-objcopy -O binary "$OUT/dashpal_vision_prodcheck.elf" "$OUT/prodcheck.bin"
arm-none-eabi-objcopy -O binary "$PROD_ELF" "$OUT/prod_record.bin"
if cmp -s "$OUT/prodcheck.bin" "$OUT/prod_record.bin"; then
  echo "production check: loadable content equals the production ELF of record (4fc07c97)" | tee "$OUT/prodcheck.txt"
else
  echo "production check FAILED: the rebuilt production differs from 4fc07c97" | tee "$OUT/prodcheck.txt" >&2
  exit 5
fi
rm -f "$OUT/prodcheck.bin" "$OUT/prod_record.bin"

# sizes from copies of the maps (never from a folder of record in place)
cp "$TWIN_REC_MAP" "$OUT/record_twin.map"
scope 1G "$PY" -B - "$OUT/dashpal_vision_twincam.map" "$OUT/record_twin.map" > "$OUT/sizes_vs_record.txt" <<'PYEOF'
import re, sys
def regions(path):
    sec = {}
    txt = open(path, errors="replace").read()
    for m in re.finditer(r"^(\.[A-Za-z0-9_.]+)\s*\n?\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)", txt, re.M):
        name, addr, size = m.group(1), int(m.group(2), 16), int(m.group(3), 16)
        if size and name.count(".") == 1:
            sec[name] = (addr, size)
    return sec
a, b = regions(sys.argv[1]), regions(sys.argv[2])
print(f"{'section':24s} {'addr':>10s} {'twincam':>9s} {'record':>9s} {'diff':>7s}")
for k in sorted(set(a) | set(b), key=lambda k: (a.get(k, b.get(k))[0])):
    sa, sb = a.get(k, (0, 0))[1], b.get(k, (0, 0))[1]
    print(f"{k:24s} 0x{a.get(k, b.get(k))[0]:08x} {sa:9d} {sb:9d} {sa - sb:+7d}")
PYEOF
cat "$OUT/sizes_vs_record.txt"
(cd "$OUT" && sha256sum ./*.elf ./*.img ./*.map ./sizes_vs_record.txt ./prodcheck.txt 2>/dev/null) > "$OUT/sha256.txt"
echo "== $(date '+%F %T') done: $OUT"
cat "$OUT/sha256.txt"
