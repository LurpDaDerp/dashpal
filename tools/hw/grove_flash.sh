#!/usr/bin/env bash
# Flash the Grove Vision AI V2 (WE2) from WSL: holds build_orch/we2_build.lock for the whole transfer, so no build
# (firmware/we2/tools/build.sh takes the same lock) can write into firmware/we2/build while an image is being sent
# (2026-12-06 00:53 incident). grove_flash.py also sends a private, hash-checked copy of the image (second barrier).
# The caller still holds build_orch/hardware.lock (serial and flash exclusion), as before:
#
#   flock build_orch/hardware.lock tools/hw/grove_flash.sh --mode image --image firmware/we2/build/output_c.img --go
#
# Paths may be given relative to the repo or absolute (WSL); they are turned into \\wsl$ paths for the Windows venv.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=/mnt/c/Users/lurpd/.venvs/dashpal-win/Scripts/python.exe
winpath() { local p; p="$(cd "$ROOT" && realpath -m "$1")"; printf '\\\\wsl$\\Ubuntu%s' "${p//\//\\}"; }
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --image|--plan) args+=("$1" "$(winpath "$2")"); shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
export PYTHONIOENCODING=utf-8 WSLENV=PYTHONIOENCODING
exec flock "$ROOT/build_orch/we2_build.lock" "$PY" "$(winpath tools/hw/grove_flash.py)" "${args[@]}"
