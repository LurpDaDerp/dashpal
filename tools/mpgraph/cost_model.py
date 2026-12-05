#!/usr/bin/env python3
"""Per-frame CPU cost of the mpgraph library: operation counts per stage (from the code's loops) turned into a Cortex-M55
time ESTIMATE, plus measured host timings as a cross-check of the relative weights. Nothing here ran on the WE2.

  .venv/bin/python -B tools/mpgraph/cost_model.py        (writes build_mpgraph/cost.json and prints a table)

Scalar counting rule: one count per scalar add, subtract, multiply, compare, shift, select or table read in the hot loop; a
division or square root counts 10, a transcendental (exp, sin, cos, atan2, tan) 20. Loads and stores of image data are
counted as taps inside each formula. M55 time = counts x cycles-per-count / 400 MHz, with cycles-per-count 1.5 (good
scalar code, data in DTCM / cache) to 3 (cache misses on the frame in SRAM).

Helium (MVE) YUV crop: the instructions of the compiled 4-pixel step are counted, not estimated from the source. mpg_warp.c
is built with arm-none-eabi-gcc -mcpu=cortex-m55 -O2 -DMPG_MVE_COUNT (mve_yuv_group4 kept out of line and fixed to the
device case, int8 output and full range), disassembled, and its instructions sorted into vector gathers / scatters, other
vector (Q-register) instructions and scalar instructions; the per-step row stepping adds 12 vector instructions. Cycle
model per instruction: gather or scatter of 4 lanes 4 cycles (one element per cycle) to 8 (frame in SRAM, cache misses);
other vector 1 cycle (beats of neighbouring instructions overlap) to 2 (no overlap, the M55's 2-beat-per-cycle datapath
does a 128-bit operation in 2 cycles); scalar 1 to 1.5. The out-of-line function's prologue, epilogue and spills are
counted, which the inlined firmware loop partly avoids, so the count leans high. Still an ESTIMATE: no M55 or simulator ran.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
OUT = ROOT / "build_mpgraph"
CLOCK_HZ = 400e6
CPC = (1.5, 3.0)


def prepare_inputs(path: Path):
    import mpgraph_lib as M
    import mpgraph_pipe as P
    import mpgraph_ref as R
    rgb = R.load_rgb()
    Y, U, V = R.rgb_to_i420_full(rgb)
    c = P.c_image_mode(M.image_rgb(rgb))
    with open(path, "wb") as f:
        f.write(np.ascontiguousarray(rgb, np.uint8).tobytes())
        f.write(np.concatenate([Y.ravel(), U.ravel(), V.ravel()]).astype(np.uint8).tobytes())
        f.write(np.asarray(c["rb"], np.float32).tobytes())
        f.write(np.asarray(c["rs"], np.float32).tobytes())
        f.write(np.asarray(c["raw"], np.float32).tobytes())
        f.write(np.array([c["logit"]], np.float32).tobytes())
        f.write(np.array(c["roi"], np.float32).tobytes())
        f.write(np.asarray(c["lm"], np.float32).tobytes())
        f.write(np.asarray(c["matrix"], np.float32).tobytes())


def host_bench(inp: Path):
    exe = OUT / "bench_host"
    mpg = ROOT / "firmware" / "we2" / "mpgraph"
    srcs = sorted(str(p) for p in (mpg / "src").glob("*.c"))
    subprocess.run(["gcc", "-std=c99", "-O2", "-DMPG_STATS", f"-I{mpg / 'include'}", f"-I{mpg / 'src'}", "-o", str(exe),
                    str(ROOT / "tools" / "mpgraph" / "bench_host.c"), *srcs, "-lm"], check=True)
    txt = subprocess.run([str(exe), str(inp)], check=True, capture_output=True, text=True).stdout
    res, extra = {}, ""
    for ln in txt.splitlines():
        if ln.endswith(" ns"):
            name, v = ln[:28].strip(), float(ln[28:-3])
            res[name] = v
        else:
            extra = ln
    return res, extra


ARMCC = "/usr/bin/arm-none-eabi-gcc"
ARMDUMP = "/usr/bin/arm-none-eabi-objdump"
STEP_VEC = 12          # row stepping per 4-pixel step: 2 x (low add, carry compare, high add, predicated add), output index, loop


def helium_group():
    """Instruction mix of the compiled 4-pixel Helium step (see the module docstring)."""
    import re
    mpg = ROOT / "firmware" / "we2" / "mpgraph"
    obj = OUT / "cost_mve" / "mpg_warp.o"
    obj.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ARMCC, "-std=c99", "-Wall", "-Wextra", "-Werror", "-mcpu=cortex-m55", "-mfloat-abi=hard", "-mthumb", "-O2",
                    "-DMPG_MVE_COUNT", f"-I{mpg / 'include'}", f"-I{mpg / 'src'}", "-c", str(mpg / "src" / "mpg_warp.c"), "-o", str(obj)],
                   check=True)
    dis = subprocess.run([ARMDUMP, "-d", "-m", "armv8.1-m.main", str(obj)], check=True, capture_output=True, text=True).stdout
    body, on = [], False
    for ln in dis.splitlines():
        if re.match(r"^[0-9a-f]+ <mve_yuv_group4[^>]*>:", ln):
            on = True
            continue
        if on and re.match(r"^[0-9a-f]+ <", ln):
            break
        if on and re.match(r"^\s+[0-9a-f]+:\t", ln):
            body.append(ln.split("\t", 2)[-1])
    gath = re.compile(r"^v(ldr|str)[bhw]\.[a-z0-9]+\s+q[0-7], \[[a-z0-9]+, q[0-7]")
    n_g = sum(1 for b in body if gath.match(b))
    n_v = sum(1 for b in body if not gath.match(b) and re.search(r"\bq[0-7]\b", b))
    n_s = len(body) - n_g - n_v
    return dict(instructions=len(body), gathers_scatters=n_g, vector=n_v + STEP_VEC, scalar=n_s)


def helium_ms(px: int, hg: dict, border_px: int = 0, border_ops: int = 40):
    """ESTIMATED M55 ms for px tensor pixels on the Helium path (plus border_px pixels on the scalar border path)."""
    steps = px / 4.0
    lo = steps * (hg["gathers_scatters"] * 4 + hg["vector"] * 1 + hg["scalar"] * 1.0) + border_px * border_ops * CPC[0]
    hi = steps * (hg["gathers_scatters"] * 8 + hg["vector"] * 2 + hg["scalar"] * 1.5) + border_px * border_ops * CPC[1]
    return lo / CLOCK_HZ * 1e3, hi / CLOCK_HZ * 1e3


def nms_ops(n: int, n_out: int) -> int:
    """Weighted NMS counts for n candidates and n_out outputs, worst case for the sort (reversed input: n (n - 1) / 2 shifts of
    6 counts) and for the IoU passes (every pass keeps all but one: sum of the remaining counts, 25 counts per IoU)."""
    sort = n * (n - 1) // 2 * 6
    iou = sum(n - k for k in range(n_out)) * 25
    return sort + iou + n_out * 60


def op_counts(lm_iters: int, n_cand: int):
    """Counts per call (see the module docstring)."""
    D, T = 10, 20
    det_px, lmk_px = 128 * 128, 256 * 256
    # 8-bit RGB warp per tensor pixel: Q32.32 steps (4) + index/fraction (4) + integer weights (10) + in-frame test (4) +
    # tap addresses (4) + 3 channels x (4 taps read + 4 multiply-adds + round/shift 2) (36) + 3 table stores (3)
    rgb_px = 4 + 4 + 10 + 4 + 4 + 36 + 3
    # plane-wise YUV, integer interior path, per pixel: Y like an 8-bit gray warp (4 + 4 + 10 + 4 + 2 + 8 + 2 = 34) + chroma
    # point, index and fraction (6) + clamps (8) + addresses (6) + 2 planes x (4 reads + 6 multiplies + 3 adds + round 3) (32)
    # + fixed-point conversion (11) + 3 x round and clamp (12) + 3 table stores (3)
    yuv_px = 34 + 6 + 8 + 6 + 32 + 11 + 12 + 3
    svd = 5 * 3 * (3 * 6 + 2 * D + 12 * 2) + 3 * D + 30          # ~5 Jacobi sweeps
    procrustes = 33 * (2 * D // 2 + 6 + 9 * 2 + 6) + svd + 33 * (9 * 2 + 3) + 33 * 12 + 60
    geometry = 468 * 2 + 468 * 5 + 468 * 2 + 33 * 3 * 6 + 3 * procrustes + 3 * 33 * (4 + D)
    lens_ray = 2 * D + D + D + 2 * T + 6
    tokens = 98 * (8 + 6 + 4 * D)
    validity = 2 * (16 * 12 + 40 + 3 * D) + 40
    ear = 2 * (3 * (4 + D) + D)
    matrix_head = svd + 60 + 2 * 30 + 3 * 45 + 80 + 2 * T
    boxes = 478 * 4 + 40
    measure_core = tokens + validity + ear + lens_ray + matrix_head + boxes + 3 * (4 + D)
    lm_iter = 200 * (15 + 3 + D + 6 + 18 + 4 + 21 * 4 + 12) + 300 + 80 + 200 * (15 + 2 * D + 6)
    mesh_fit = 202 * (lens_ray + 9 * 2 + D + 2 * D) + 200 * 20 + svd + 60 + lm_iters * lm_iter + 200 * 4 + 2 * D
    decode = 896 * (2 + T + D + 2) + n_cand * (16 * 2 + 4)
    nms = nms_ops(n_cand, max(1, n_cand // 8))
    lm_decode = 478 * (3 * 2 + 6 + 3)
    return {
        "detector letterbox (RGB888, 128x128)": rgb_px * det_px,
        "detector letterbox (I420 plane-wise, 128x128)": yuv_px * det_px,
        "detector decode (896 anchors)": decode,
        "weighted NMS + projection + ROI": nms + 200,
        "weighted NMS worst case (896 candidates, all apart)": nms_ops(896, 896),
        "weighted NMS worst case with max_out 64": nms_ops(64, 64) + 896 * 64,
        "landmark crop (RGB888, 256x256)": rgb_px * lmk_px,
        "landmark crop (I420 plane-wise, 256x256)": yuv_px * lmk_px,
        "landmark decode + un-projection": lm_decode,
        "tracking ROI (478 points)": 478 * 4 + 60,
        "face geometry (3 Procrustes)": geometry,
        "measurements without mesh fit": measure_core,
        f"mesh fit for resid ({lm_iters} LM iterations)": mesh_fit,
    }


def main() -> int:
    OUT.mkdir(exist_ok=True)
    inp = OUT / "bench_inputs.bin"
    prepare_inputs(inp)
    host, extra = host_bench(inp)
    lm_iters = int(extra.split("LM iterations")[-1]) if "LM iterations" in extra else 30
    n_cand = int(extra.split("detections ")[1].split(" ")[0]) if "detections " in extra else 10
    counts = op_counts(lm_iters, n_cand)
    rows = []
    for k, n in counts.items():
        lo, hi = n * CPC[0] / CLOCK_HZ * 1e3, n * CPC[1] / CLOCK_HZ * 1e3
        rows.append(dict(stage=k, ops=n, m55_ms_low=lo, m55_ms_high=hi))
    print(f"{'stage':56s} {'ops':>10s} {'M55 ms (estimate)':>20s}")
    for r in rows:
        print(f"{r['stage']:56s} {r['ops']:10d} {r['m55_ms_low']:8.2f} - {r['m55_ms_high']:6.2f}")
    per_frame_keys = [k for k in counts if "I420" in k or k.startswith(("detector decode", "weighted NMS +", "landmark decode", "tracking",
                                                                       "face geometry", "measurements"))]
    tot = sum(counts[k] for k in per_frame_keys)
    tot_det_track = tot - counts["detector letterbox (I420 plane-wise, 128x128)"] - counts["detector decode (896 anchors)"] - counts["weighted NMS + projection + ROI"]
    print(f"frame with detector (I420, no mesh fit): {tot} ops = {tot * CPC[0] / CLOCK_HZ * 1e3:.1f} - {tot * CPC[1] / CLOCK_HZ * 1e3:.1f} ms")
    print(f"tracked frame (I420, no detector, no mesh fit): {tot_det_track} ops = {tot_det_track * CPC[0] / CLOCK_HZ * 1e3:.1f} - "
          f"{tot_det_track * CPC[1] / CLOCK_HZ * 1e3:.1f} ms")
    hg = helium_group()
    crop_h = helium_ms(256 * 256, hg)
    det_h = helium_ms(128 * 96, hg, border_px=128 * 32)                   # 640 x 480 letterbox: 32 of 128 rows are zero border
    rest_track = tot_det_track - counts["landmark crop (I420 plane-wise, 256x256)"]
    rest_det = tot - counts["landmark crop (I420 plane-wise, 256x256)"] - counts["detector letterbox (I420 plane-wise, 128x128)"]
    ms = lambda n: (n * CPC[0] / CLOCK_HZ * 1e3, n * CPC[1] / CLOCK_HZ * 1e3)  # noqa: E731
    track_h = (crop_h[0] + ms(rest_track)[0], crop_h[1] + ms(rest_track)[1])
    frame_h = (crop_h[0] + det_h[0] + ms(rest_det)[0], crop_h[1] + det_h[1] + ms(rest_det)[1])
    print(f"\nHelium 4-pixel step (compiled, -O2): {hg['instructions']} instructions = {hg['gathers_scatters']} gathers/scatters, "
          f"{hg['vector'] - STEP_VEC} other vector (+{STEP_VEC} row stepping), {hg['scalar']} scalar")
    print(f"landmark crop (I420, Helium, 256x256): {crop_h[0]:.1f} - {crop_h[1]:.1f} ms (estimate)")
    print(f"detector letterbox (I420, Helium, 128x128, 32 border rows scalar): {det_h[0]:.1f} - {det_h[1]:.1f} ms (estimate)")
    print(f"tracked frame with Helium crop (no detector, no mesh fit): {track_h[0]:.1f} - {track_h[1]:.1f} ms (estimate)")
    print(f"frame with detector, Helium warps (no mesh fit): {frame_h[0]:.1f} - {frame_h[1]:.1f} ms (estimate)")
    print("\nhost (x86-64, gcc -O2, one core, other jobs running: relative weights only) per call:")
    for k, v in host.items():
        print(f"  {k:28s} {v / 1e3:10.2f} us")
    print(extra)
    json.dump(dict(counts=counts, rows=rows, host_ns=host, host_note=extra, clock_hz=CLOCK_HZ, cycles_per_count=CPC,
                   frame_with_detector_ops=tot, tracked_frame_ops=tot_det_track, helium_group=hg, helium_crop_ms=crop_h,
                   helium_letterbox_ms=det_h, helium_tracked_frame_ms=track_h, helium_frame_with_detector_ms=frame_h),
              open(OUT / "cost.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
