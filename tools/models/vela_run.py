#!/usr/bin/env python3
"""Compile a .tflite with Vela 5.2 for the WE2 (Himax himax_vela.ini, ethos-u55-64, My_Sys_Cfg,
My_Mem_Mode_Parent, --optimise Performance, --verbose-performance) and summarise the result.

    vela_run.py model.tflite [--tag name] [--extra "--arena-cache-size 900000"]

Writes build_models_probe/t1/vela/<tag>/ (Vela outputs + summary.json) and prints the summary:
estimated time, NPU / flash cycles, SRAM (arena) and flash use, CPU ops, number of NPU subgraphs
(hand-overs), cycles per original operator type."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ACCEL, SYSCFG, MEMMODE = "ethos-u55-64", "My_Sys_Cfg", "My_Mem_Mode_Parent"


def vela(model: Path, tag: str, extra: str = "", outroot: Path | None = None) -> dict:
    out = (outroot or C.WORK / "vela") / tag
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(C.VELA), str(model), "--accelerator-config", ACCEL, "--config", str(C.VELA_INI),
           "--system-config", SYSCFG, "--memory-mode", MEMMODE, "--optimise", "Performance",
           "--verbose-performance", "--show-cpu-operations", "--output-dir", str(out)] + shlex.split(extra)
    r = subprocess.run(cmd, capture_output=True, text=True)
    (out / "vela_stdout.txt").write_text(r.stdout + r.stderr + f"\nrc={r.returncode}\n")
    s = summarise(out, model.stem, r.stdout)
    s["rc"] = r.returncode
    s["command"] = " ".join(shlex.quote(c) for c in cmd)
    C.write_json(out / "summary.json", s)
    return s


def summarise(out: Path, stem: str, stdout: str) -> dict:
    s = {}
    f = next(out.glob(f"{stem}_summary_*.csv"), None)
    if f:
        row = list(csv.DictReader(open(f)))[0]
        s["time_ms"] = float(row["inference_time"]) * 1000
        s["cycles_total"] = int(float(row["cycles_total"]))
        s["cycles_npu"] = int(float(row["cycles_npu"]))
        s["cycles_flash"] = int(float(row.get("cycles_off_chip_flash_access", 0) or 0))
        s["sram_kib"] = float(row["sram_memory_used"])
        s["flash_kib"] = float(row.get("off_chip_flash_memory_used", 0) or 0)
        s["npu_ops"] = int(float(row.get("nn_ops_npu", row.get("npu_operators", 0)) or 0))
        s["cpu_ops"] = int(float(row.get("nn_ops_cpu", row.get("cpu_operators", 0)) or 0))
        s["summary_csv"] = str(f)
    for ln in stdout.splitlines():
        if ln.startswith("CPU operators"):
            s["cpu_ops"] = int(ln.split("=")[1].split()[0])
        if ln.startswith("NPU operators"):
            s["npu_ops"] = int(ln.split("=")[1].split()[0])
        if ln.strip().startswith("Total SRAM used"):
            s["sram_kib"] = float(ln.split()[-2])
        if ln.strip().startswith("Total Off-chip Flash used"):
            s["flash_kib"] = float(ln.split()[-2])
    # per-layer table(s): one per NPU subgraph
    agg = collections.defaultdict(lambda: [0, 0])
    n_graphs = 0
    for pl in sorted(out.glob("*per-layer*.csv")):
        n_graphs += 1
        for row in csv.DictReader(open(pl)):
            k = row.get("Original Operator") or row.get("original_operator") or "?"
            cyc = row.get("Op Cycles") or row.get("op_cycles") or "0"
            try:
                agg[k.strip()][0] += int(float(cyc))
                agg[k.strip()][1] += 1
            except ValueError:
                pass
    s["npu_subgraph_tables"] = n_graphs
    s["cycles_by_op"] = {k: v[0] for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0])}
    # NPU subgraphs and CPU ops from the compiled model
    vt = next(out.glob(f"{stem}_vela.tflite"), None)
    if vt:
        m = C.load(vt)
        g = m.subgraphs[0]
        names = [C.opname(m, op) for op in g.operators]
        s["compiled_ops"] = dict(collections.Counter(names))
        s["ethosu_custom_ops"] = sum(1 for n in names if n == "CUSTOM:ethos-u")
        s["cpu_op_list"] = [n for n in names if n != "CUSTOM:ethos-u"]
        s["compiled_bytes"] = vt.stat().st_size
        s["compiled_tflite"] = str(vt)
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--tag")
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    s = vela(a.model, a.tag or a.model.stem, a.extra)
    print(json.dumps({k: v for k, v in s.items() if k not in ("command",)}, indent=1))
    return 0 if s.get("rc") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
