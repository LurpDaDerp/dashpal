"""CPU cost estimate of the C engine on the XIAO ESP32-S3 (240 MHz Xtensa LX7, single-precision FPU, double precision in
software), from operation counts. ESTIMATE ONLY: the device is not assembled and nothing ran on it.

The host build with DMS_ENGINE_COUNT_OPS=1 counts the iterations of every loop whose size grows with the buffers (spherical
median, centre refinement, sorts, histogram blur, histogram adds and re-centring, rest-rotation mean). Each count is priced
with a per-iteration cycle cost written out below (from the operation mix of the loop body and assumed software-double
costs); everything else in a step is priced as a flat per-frame cost. Two synthetic 15 fps drives give the counts:
  normal      a driver with readable eyes for 12 minutes (glances, blinks, a head turn): every buffer reaches its full size
  sunglasses  45 s with no readable eye (head-only fallback), then readable eyes (both calibrators run until the hand-over)
The worst step is the step with the highest estimate (a once-a-second centre update with full buffers). A second set of
figures adds a PSRAM term: the bytes each counted loop touches, at an assumed 40 MB/s effective PSRAM bandwidth.

  .venv/bin/python tools/engine_c_cost.py          # prints the table; build_engine/replay/c_cost.json
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import dms_engine_c as DC  # noqa: E402
from engine4_synth import Driver, Seg  # noqa: E402

MHZ = 240.0
# assumed cycle costs on the ESP32-S3 (estimates): software double add / mul 60, divide 200, square root 400, a libm double
# transcendental (atan2, exp, sin, cos, asin) 3000; float op 2, divide 12, square root 30, float transcendental 250
D_AM, D_DIV, D_SQRT, D_TR = 60, 200, 400, 3000
F_OP, F_DIV, F_SQRT, F_TR = 2, 12, 30, 250
OPS = ("smedian", "refine_w", "refine_sel", "sort", "blur_f", "blur_exact", "hist_add", "hist_map", "qsort", "meanrot")
COST = {
    # per iteration: (double build, float centre-loop build)
    "smedian": (20 * D_AM + 3 * D_DIV + D_SQRT + D_TR, 20 * F_OP + 3 * F_DIV + F_SQRT + F_TR),        # one sample, one Weiszfeld pass
    "refine_w": (3 * D_AM + D_DIV + D_TR, 3 * F_OP + F_DIV + F_TR),                                   # sample weight exp(-age / tau)
    "refine_sel": (17 * D_AM + 25 * D_AM + D_SQRT + 4 * D_TR, 15 * F_OP + F_SQRT + 2 * F_DIV + F_TR),  # projection onto the peak's plane
    "sort": (40, 40),                    # per n log2 n unit of a merge sort / heap sort of doubles
    "blur_f": (4, 4),                    # float multiply, float add (no fused multiply-add: -ffp-contract=off), the load
    "blur_exact": (2 * D_AM + 10, 2 * D_AM + 10),
    "hist_add": (15 * D_AM + 25 * D_AM + D_SQRT + 4 * D_TR + D_DIV, 15 * D_AM + 25 * D_AM + D_SQRT + 4 * D_TR + D_DIV),
    "hist_map": (2 * (15 * D_AM + 25 * D_AM + D_SQRT + 4 * D_TR), 2 * (15 * D_AM + 25 * D_AM + D_SQRT + 4 * D_TR)),
    "qsort": (30, 30),
    "meanrot": (9 * D_AM, 9 * D_AM),
}
# everything else in one step: 20 double transcendentals (measured on the host: 19.4 calls to sin, cos, asin, acos, atan, exp,
# log, tan, atan2, pow, hypot per step on average, by wrapping libm; build_review/T7/fix/count) and about 600 double operations
BASE_FRAME = 20 * D_TR + 600 * D_AM

# PSRAM term (estimate). The 1.5 MB state lives in PSRAM behind the 32 KB (configurable to 64 KB) data cache; the once-a-second
# loops stream far more than the cache holds, so each byte they touch is assumed to come from (or go back to) PSRAM. Assumed
# effective PSRAM bandwidth for cache-line fills and write-backs: 40 MB/s (octal PSRAM at 80 MHz peaks well above this; the
# figure is deliberately low), so 6 cycles per byte at 240 MHz. Bytes per iteration of each counted loop:
PSRAM_CYC_PER_BYTE = MHZ / 40.0
MEM_BYTES = {
    "smedian": 24,         # one double 3-vector sample
    "refine_w": 16,        # sample time and weight
    "refine_sel": 25,      # sample vector and admission flag
    "sort": 16,            # read and write of one double per n log2 n unit
    "blur_f": 1.5,         # per tap: 12 bytes per output cell (read 8, write 4) spread over 2 * ceil(2.5 sigma / bin) + 1 = 21
                           # taps is 0.6; raised to 1.5 for the column pass, whose neighbours are not in the same cache line
    "blur_exact": 8,
    "hist_add": 64,
    "hist_map": 128,
    "qsort": 16,
    "meanrot": 72,         # one 3x3 double rotation
}
BASE_FRAME_BYTES = 2048    # the rings and states one ordinary step touches


def drives():
    n = Driver(seed=3)
    segs = [Seg(60)]
    for k in range(24):
        segs += [Seg(20), Seg(2.5, yaw=35 if k % 2 else -30, blinks=False), Seg(4), Seg(1.5, head_yaw=25, yaw=25)]
    n.segs = segs + [Seg(30)]
    s = Driver(seed=4)
    s.segs = [Seg(45, eyes_ok=(False, False)), Seg(60), Seg(300)]
    return {"normal": n.frames(), "sunglasses": s.frames()}


def main():
    subprocess_make = __import__("subprocess").run(["make", "-C", str(DC.COMP), "-s", "count"], capture_output=True, text=True)
    if subprocess_make.returncode != 0:
        raise SystemExit(subprocess_make.stdout + subprocess_make.stderr)
    res = {}
    for variant, libname, col in (("double", "libdms_engine_count.so", 0), ("float_centre", "libdms_engine_fast_count.so", 1)):
        L = ctypes.CDLL(str(DC.BUILD / libname))
        L.dms_engine_size.restype = ctypes.c_size_t
        L.dms_engine_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.dms_engine_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(DC.CFrame), ctypes.POINTER(DC.CCtx), ctypes.POINTER(DC.COutS)]
        L.dms_test_ops.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        ops = (ctypes.c_double * len(OPS))()
        for name, st in drives().items():
            buf = ctypes.create_string_buffer(L.dms_engine_size())
            cfg = DC.GEN.encode(DC.C.load())
            assert L.dms_engine_init(buf, ctypes.byref(cfg)) == 0
            L.dms_test_ops(ops, 1)
            out, cf, cc = DC.COutS(), DC.CFrame(), DC.CCtx()
            worst, worst_t, worst_ops, tot, host_worst, host_tot = 0.0, 0.0, None, 0.0, 0.0, 0.0
            worst_mem, tot_mem, worst_all, tot_all = 0.0, 0.0, 0.0, 0.0
            sec_cost = {}
            for fr, ctx in st:
                DC.to_cframe(fr, cf)
                DC.to_cctx(ctx, cc)
                h0 = time.perf_counter()
                L.dms_engine_step(buf, ctypes.byref(cf), ctypes.byref(cc), ctypes.byref(out))
                h1 = time.perf_counter() - h0
                L.dms_test_ops(ops, 1)
                cyc = BASE_FRAME + sum(ops[k] * COST[o][col] for k, o in enumerate(OPS))
                mem = PSRAM_CYC_PER_BYTE * (BASE_FRAME_BYTES + sum(ops[k] * MEM_BYTES[o] for k, o in enumerate(OPS)))
                worst_mem = max(worst_mem, mem)
                tot_mem += mem
                cyc_all = cyc + mem
                tot_all += cyc_all
                if cyc_all > worst_all:
                    worst_all = cyc_all
                tot += cyc
                host_tot += h1
                host_worst = max(host_worst, h1)
                sec = int(fr.t)
                sec_cost[sec] = sec_cost.get(sec, 0.0) + cyc
                if cyc > worst:
                    worst, worst_t, worst_ops = cyc, fr.t, {o: ops[k] for k, o in enumerate(OPS)}
            n = len(st)
            dur = st[-1][0].t - st[0][0].t
            res[f"{variant}/{name}"] = dict(
                frames=n, seconds=dur, worst_step_ms=worst / MHZ / 1000, worst_step_t=worst_t, worst_step_ops=worst_ops,
                mean_step_ms=tot / n / MHZ / 1000, cpu_share_mean=tot / dur / (MHZ * 1e6), worst_second_ms=max(sec_cost.values()) / MHZ / 1000,
                host_mean_us=1e6 * host_tot / n, host_worst_us=1e6 * host_worst,
                with_psram=dict(mean_step_ms=tot_all / n / MHZ / 1000, worst_step_ms=worst_all / MHZ / 1000,
                                cpu_share_mean=tot_all / dur / (MHZ * 1e6), psram_worst_step_ms=worst_mem / MHZ / 1000))
    res["model"] = dict(cost_per_iteration=COST, base_frame_cycles=BASE_FRAME, mhz=MHZ, mem_bytes_per_iteration=MEM_BYTES,
                        psram_cycles_per_byte=PSRAM_CYC_PER_BYTE, base_frame_bytes=BASE_FRAME_BYTES,
                        note="estimate; nothing ran on the device")
    (ROOT / "build_engine" / "replay" / "c_cost.json").write_text(json.dumps(res, indent=1))
    print(f"{'build / drive':28s} {'mean step ms':>12s} {'worst step ms':>13s} {'worst 1 s ms':>12s} {'CPU share':>9s} {'host mean us':>12s} {'host worst us':>13s}")
    for k, v in res.items():
        if k == "model":
            continue
        print(f"{k:28s} {v['mean_step_ms']:12.2f} {v['worst_step_ms']:13.1f} {v['worst_second_ms']:12.1f} {100 * v['cpu_share_mean']:8.1f}% "
              f"{v['host_mean_us']:12.1f} {v['host_worst_us']:13.1f}")
    print("with the PSRAM term (40 MB/s assumed):")
    for k, v in res.items():
        if k != "model":
            w = v["with_psram"]
            print(f"{k:28s} {w['mean_step_ms']:12.2f} {w['worst_step_ms']:13.1f} {'':12s} {100 * w['cpu_share_mean']:8.1f}%   "
                  f"(PSRAM part of the worst step {w['psram_worst_step_ms']:.1f} ms)")
    for k, v in res.items():
        if k != "model":
            print(k, "worst step ops:", {o: round(x) for o, x in v["worst_step_ops"].items() if x})
    return 0


if __name__ == "__main__":
    sys.exit(main())
