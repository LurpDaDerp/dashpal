#!/usr/bin/env bash
# Flash the Grove Vision AI V2 (WE2) over its USB-C port with the SDK's xmodem tool: the firmware image and the models at
# the flash offsets of the flash plan (firmware/we2/build/flash_plan.json, written by tools/we2/gen_models_info.py from
# app/dashpal_vision/common_config.h, the one source of the offsets; the model manifests carry the same values and the
# script fails if they differ).
#
#   firmware/we2/tools/flash.sh --port /dev/ttyACM0                 image + every model that has a file
#   firmware/we2/tools/flash.sh --port /dev/ttyACM0 --no-models     image only
#   firmware/we2/tools/flash.sh --port /dev/ttyACM0 --models-only   models only
#   firmware/we2/tools/flash.sh --dry-run                           print the command, send nothing
#
# Needs: the board on a serial port (WSL: attach the CH343 bridge, USB ID 1a86:55d3, with usbipd), and a Python with
# pyserial 3.5 and xmodem 0.4.7 (pip install -r firmware/we2/third_party/Seeed_Grove_Vision_AI_Module_V2/xmodem/requirements.txt
# into a venv of your choice; set FLASH_PY to its python). The tool asks you to press the board's reset button.
# Not run by the build: the device is not assembled.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WE2="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$WE2/../.." && pwd)"
SDK="$WE2/third_party/Seeed_Grove_Vision_AI_Module_V2"
OUT="$WE2/build"
PLAN="$OUT/flash_plan.json"
FLASH_PY="${FLASH_PY:-$ROOT/.venv/bin/python}"

PORT=""
IMAGE="$OUT/output.img"
DO_IMAGE=1
DO_MODELS=1
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift ;;
    --image) IMAGE="$2"; shift ;;
    --no-models) DO_MODELS=0 ;;
    --models-only) DO_IMAGE=0 ;;
    --dry-run) DRY=1 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

[ -f "$PLAN" ] || "$ROOT/.venv/bin/python" -B "$ROOT/tools/we2/gen_models_info.py" > /dev/null

ARGS=(--port="${PORT:-/dev/ttyACM0}" --baudrate=921600 --protocol=xmodem)
if [ "$DO_IMAGE" = 1 ]; then
  if [ ! -f "$IMAGE" ] && [ "$DRY" = 0 ]; then
    echo "no firmware image at $IMAGE: run firmware/we2/tools/build.sh (or make it by hand, see firmware/we2/README.md)" >&2
    exit 1
  fi
  ARGS+=(--file="$IMAGE")
fi

if [ "$DO_MODELS" = 1 ]; then
  # xmodem_send.py writes a preamble file next to each model: send copies from build/flash_tmp, not the originals
  TMP="$OUT/flash_tmp"
  [ "$DRY" = 1 ] || mkdir -p "$TMP"
  while IFS=$'\t' read -r role file off; do
    [ "$file" != "-" ] || { echo "skip $role: no model file yet" >&2; continue; }
    [ "$DRY" = 1 ] || cp "$ROOT/$file" "$TMP/"
    ARGS+=("--model=$TMP/$(basename "$file") $off 0x00000")
  done < <("$ROOT/.venv/bin/python" -c '
import json, sys
plan = json.load(open(sys.argv[1]))
for role in ("detector", "landmarks", "gaze_a", "gaze_b"):
    e = plan[role]
    print("%s\t%s\t0x%x" % (role, e["file"] or "-", e["flash_off"]))
' "$PLAN")
fi

CMD=("$FLASH_PY" "$SDK/xmodem/xmodem_send.py" "${ARGS[@]}")
printf '%q ' "${CMD[@]}"
echo
if [ "$DRY" = 1 ]; then
  exit 0
fi
[ -n "$PORT" ] || { echo "give --port" >&2; exit 2; }
"${CMD[@]}"
rm -rf "$OUT/flash_tmp"
