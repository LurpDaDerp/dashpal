#!/bin/bash
# Launch a detached QAT tools job (track T9) under the memory cap and, with --gpu, the shared GPU lock, and record how it was
# launched. Writes build_models/qat/jobs/<name>.cmd (command line, PID, start time, nvidia-smi before the start), .log and
# .rc (exit code). Wait for the .rc file with an until-loop.
#
#   tools/models/qat/launch.sh --gpu <name> <python> <script> [args...]
#   tools/models/qat/launch.sh       <name> <python> <script> [args...]
#
# GPU jobs run as: memcap.sh flock gpu.lock <python> <script> ...; train_qat.py itself refuses a training run without a
# passing --probe of the same settings and caps its allocator at the 8 GB budget.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
. "$HERE/env.sh"
GPU=0
if [ "${1:-}" = "--gpu" ]; then GPU=1; shift; fi
NAME="$1"; shift
JOBS="$QAT_BUILD/jobs"
mkdir -p "$JOBS"
CMD=("$MEMCAP")
if [ "$GPU" = 1 ]; then CMD+=(flock "$GPU_LOCK"); fi
CMD+=("$@")
QCMD="$(printf '%q ' "${CMD[@]}")"
rm -f "$JOBS/$NAME.rc"
NVS="$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null || echo unavailable)"
cd "$QAT_BUILD"
nohup bash -c "$QCMD > '$JOBS/$NAME.log' 2>&1; echo \$? > '$JOBS/$NAME.rc'" >/dev/null 2>&1 &
PID=$!
{
  echo "name: $NAME"
  echo "start: $(date '+%Y-%m-%dT%H:%M:%S%z')"
  echo "pid: $PID (nohup bash wrapper)"
  echo "cwd: $QAT_BUILD"
  echo "gpu_lock: $([ "$GPU" = 1 ] && echo "$GPU_LOCK" || echo none)"
  echo "command: $QCMD"
  if [ "$GPU" = 1 ]; then
    echo "nvidia-smi before start (used, total): $NVS"
  fi
} > "$JOBS/$NAME.cmd"
cat "$JOBS/$NAME.cmd"
