#!/usr/bin/env bash
# Vela 5.2 for the WE2 (Himax settings: ethos-u55-64, 400 MHz, weights in QSPI flash, arena in SRAM).
# usage: run_vela.sh <model.tflite> <out_dir> [memory mode, default My_Mem_Mode_Parent] [extra vela args]
# we2.ini = Himax's himax_vela.ini unchanged plus the memory mode WE2_Sram_Only (weights in SRAM too; a lower bound only).
set -u
M=$1; OUT=$2; MEM=${3:-My_Mem_Mode_Parent}; shift 3 2>/dev/null || shift $#
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
/home/lurpd/dev/dashpal/.venv-models/bin/vela "$M" --accelerator-config ethos-u55-64 --config "$HERE/we2.ini" \
  --system-config My_Sys_Cfg --memory-mode "$MEM" --optimise Performance --show-cpu-operations --verbose-performance \
  --output-dir "$OUT" "$@" > "$OUT/vela_stdout.txt" 2>&1
rc=$?
echo "rc=$rc" >> "$OUT/vela_stdout.txt"
exit $rc
