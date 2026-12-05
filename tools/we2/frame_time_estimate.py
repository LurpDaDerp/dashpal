#!/usr/bin/env python3
"""Frame-time ESTIMATE for both landmark variants of the WE2 pipeline (tracks T10, T11). Nothing here is measured on hardware.

  .venv/bin/python -B tools/we2/frame_time_estimate.py   -> markdown table on stdout, tools/we2/results/frame_time_estimate.json

Sources (all estimates):
  NPU times     Vela 5.2 (Himax ini, weights in flash): detector and a16w8 landmark model from models_manifest.json; gaze graphs
                A and B from gaze_manifest.json; the qat8 landmark model from track T1 section 9 (int8 activations, 73.4 ms).
  CPU times     track T5's M55 cost model (docs/rewrite/tracks/T5.md, tools/mpgraph/cost_model.py): Helium YUV crop and
                letterbox, decode, NMS, face geometry, measurements, mesh fit; track T2's CPU estimate for the int16 attention
                BATCH_MATMULs, the NPU/CPU hand-overs and the gaze C side (gaze_manifest.json cpu_cost_estimate).
  Capture       the OV5647 register table's frame rate is not documented (note D): 30 fps is assumed. A capture is triggered
                when the pipeline releases the frame buffer and completes at the end of the next full frame, so it takes
                between one and two frame times (33.3 to 66.7 ms).
Memory plans (dpv_config.h): a16w8 keeps the frame inside the arena, so the capture starts after the landmark Invoke and
overlaps only the measurements, the gaze stage and the transmit; qat8 has its own frame buffer, so the capture starts after
the crop and overlaps the landmark Invoke too. Low = every stage at its low estimate and the shortest capture; high = every
stage at its high estimate (incl. the NMS worst case) and the longest capture.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "firmware" / "we2" / "models"
OUT = ROOT / "tools" / "we2" / "results" / "frame_time_estimate.json"


def load():
    mm = json.loads((MODELS / "models_manifest.json").read_text())
    gm = json.loads((MODELS / "gaze_manifest.json").read_text())
    vt = {m["key"]: m["vela"]["time_ms"] for m in mm["models"]}
    cpu = gm["cpu_cost_estimate"]
    g = gm["vela"]["results"]
    return {
        # (low, high) ms
        "det_letterbox": (2.9, 5.4),                       # T5: detector letterbox, I420, Helium
        "det_npu": (vt["detector"], vt["detector"]),       # Vela
        "det_post": (0.12, 0.24 + 0.94),                   # T5: decode 0.11-0.23, NMS typical 0.002, worst (max_out 64) 0.94
        "lmk_crop": (12.0, 22.4),                          # T5: landmark crop 256 x 256, I420, Helium
        "lmk_npu_a16w8": (vt["landmarks"], vt["landmarks"]),
        "lmk_npu_qat8": (73.4, 73.4),                      # T1 section 9 (Vela, int8 activations)
        "meas": (0.05 + 0.06 + 0.04 + 2.9, 0.05 + 0.12 + 0.07 + 5.8),   # T5: decode, geometry, measurements, mesh fit
        "gaze_npu_a": (g["A_flash"]["time_ms"], g["A_flash"]["time_ms"]),
        "gaze_npu_b": (g["B_flash"]["time_ms"], g["B_flash"]["time_ms"]),
        "gaze_cpu_matmul": (cpu["attention_batch_matmul"]["ms"]["best"], cpu["attention_batch_matmul"]["ms"]["worst"]),
        "gaze_handover_cside": (cpu["npu_cpu_handover"]["ms"] + cpu["c_side"]["ms"],) * 2,
        "tx": (0.05, 0.1),                                 # FRAME packing (180 B) and queueing; the UART DMA runs in the background
        "capture": (1000.0 / 30.0, 2000.0 / 30.0),         # assumed 30 fps sensor
    }


REFRESH_MS = 1000.0     # dpv_acq.h DPV_ACQ_REFRESH_MS
TILES_PER_MISS = 2      # dpv_acq.h DPV_ACQ_TILES_PER_MISS


def frame(st, variant, gaze_every, i, det_runs=1.0):
    """det_runs: detector runs per frame (1; a small tracked face with the T11 face window: 1 + period / REFRESH_MS on
    average, see small_face)."""
    v = lambda k: st[k][i]  # noqa: E731
    gaze = v("gaze_npu_a") + v("gaze_npu_b") + v("gaze_cpu_matmul") + v("gaze_handover_cside")
    gaze_avg = gaze if gaze_every else gaze / 2.0
    det = det_runs * (v("det_letterbox") + v("det_npu") + v("det_post"))
    lmk = v(f"lmk_npu_{variant}")
    post = v("meas") + gaze_avg + v("tx")
    if variant == "a16w8":     # capture after the landmark Invoke, overlaps measurements + gaze + transmit
        period = det + v("lmk_crop") + lmk + max(v("capture"), post)
        bound = "capture" if v("capture") >= post else "CPU/NPU"
    else:                      # own frame buffer: capture after the crop, overlaps the landmark Invoke too
        period = det + v("lmk_crop") + max(v("capture"), lmk + post)
        bound = "capture" if v("capture") >= lmk + post else "CPU/NPU"
    return dict(det=det, crop=v("lmk_crop"), lmk=lmk, meas=v("meas"), gaze=gaze, gaze_per_frame=gaze_avg, tx=v("tx"),
                capture=v("capture"), period_ms=period, fps=1000.0 / period, bound=bound, det_runs_per_frame=det_runs)


def small_face(st, variant, i):
    """A small tracked face (T11 face window, gaze every frame): 1 + period / REFRESH_MS detector runs per frame on
    average (fixed point over the period)."""
    r = frame(st, variant, 1, i)
    for _ in range(30):
        r = frame(st, variant, 1, i, det_runs=1.0 + r["period_ms"] / REFRESH_MS)
    return r


def noface(st, i, orient_search):
    """A frame without a face: full frame + TILES_PER_MISS acquisition windows (+ one rotated full frame while the
    orientation search runs), no landmark model; the frame is released at the end, so the capture does not overlap."""
    v = lambda k: st[k][i]  # noqa: E731
    runs = 1 + TILES_PER_MISS + (1 if orient_search else 0)
    det = runs * (v("det_letterbox") + v("det_npu") + v("det_post"))
    period = det + v("tx") + v("capture")
    return dict(det_runs_per_frame=float(runs), det=det, capture=v("capture"), period_ms=period, fps=1000.0 / period)


def main() -> int:
    st = load()
    rows = {}
    for variant in ("a16w8", "qat8"):
        for every in (1, 0):
            for i, case in ((0, "low"), (1, "high")):
                rows[f"{variant}/{'every' if every else 'half'}/{case}"] = frame(st, variant, every, i)
    t11 = {}
    for variant in ("a16w8", "qat8"):
        for i, case in ((0, "low"), (1, "high")):
            t11[f"{variant}/small face, face window/{case}"] = small_face(st, variant, i)
    for i, case in ((0, "low"), (1, "high")):
        t11[f"no face/acquisition/{case}"] = noface(st, i, False)
        t11[f"no face/acquisition + orientation search/{case}"] = noface(st, i, True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(status="ESTIMATE (Vela + CPU cost models + assumed 30 fps capture; not measured)",
                                   stages_ms=st, frames=rows, t11=t11), indent=1) + "\n")
    print("| Variant | Gaze | Case | Detector | Crop | Landmarks | Meas. | Gaze/frame | Capture | Period ms | fps | Bound |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        var, g, case = k.split("/")
        print(f"| {var} | {'every frame' if g == 'every' else 'every 2nd'} | {case} | {r['det']:.1f} | {r['crop']:.1f} | "
              f"{r['lmk']:.1f} | {r['meas']:.1f} | {r['gaze_per_frame']:.1f} | {r['capture']:.1f} | {r['period_ms']:.1f} | "
              f"{r['fps']:.1f} | {r['bound']} |")
    print()
    print("| T11 case | Detector runs / frame | Detector ms | Period ms | fps |")
    print("|---|---|---|---|---|")
    for k, r in t11.items():
        print(f"| {k} | {r['det_runs_per_frame']:.2f} | {r['det']:.1f} | {r['period_ms']:.1f} | {r['fps']:.1f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
