"""Summarises Vela output folders: estimated time, cycles, SRAM, flash, CPU ops, and per-op-type NPU cycles.
Usage: $PY_TF gz_vela_summary.py DIR [DIR ...]"""
import csv
import glob
import json
import re
import sys
from collections import defaultdict


def summary(d):
    s = list(csv.DictReader(open(glob.glob(f"{d}/*_summary_*.csv")[0])))[0]
    txt = open(f"{d}/vela_stdout.txt").read()
    cpu = re.findall(r"CPU: (\S+) = (.*) \(outputs", txt)
    per = defaultdict(float)
    for r in csv.DictReader(open(glob.glob(f"{d}/*_per-layer.csv")[0])):
        per[r["Original Operator"]] += float(r["Op Cycles"])
    tot = sum(per.values())
    return dict(dir=d, time_ms=1e3 * float(s["inference_time"]), cycles_total=int(float(s["cycles_total"])), cycles_npu=int(float(s["cycles_npu"])),
                sram_kib=float(s["sram_memory_used"]), flash_kib=float(s["off_chip_flash_memory_used"]),
                cpu_ops=[f"{a} {b}" for a, b in cpu], n_cpu_ops=len(cpu), npu_ops=int(re.search(r"NPU operators = (\d+)", txt).group(1)),
                cycles_by_op={k: round(100 * v / tot, 1) for k, v in sorted(per.items(), key=lambda kv: -kv[1])})


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(summary(d)))
