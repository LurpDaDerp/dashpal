#!/usr/bin/env python3
"""How the HIL replay's frame codec changes what the firmware computes (host twin, LBW held-out drivers).

Consecutive frames of a few held-out Look Both Ways sessions, shaped like the device frame
(tools/hil_frames.py, focal geometry), go through the host twin (tools/hil_twin.py) once as the
exact RGB565 frame (raw = zlib, lossless) and once per lossy variant (JPEG quality x chroma
subsampling, decoded and truncated to RGB565 like the device's decoder).  Every variant's face and
eye models run on the ROI the raw run tracked on that frame, so the differences are the codec's
alone; each variant's landmarks then run through its own copy of the device's back end (gazec,
front end, engine).  Reported per variant: payload size, landmark displacement against raw (all /
eye region / iris, px in the 640 x 480 frame), presence change, network-gaze angle against raw,
gaze error against the LBW label, openness change, eyes-closed agreement.

    python tools/hil_codec_study.py --sessions Subject03_1_data Subject07_2_data Subject11_1_data --frames 150 --out artifacts/hil_codec_study.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import hil_frames as hf  # noqa: E402
import hil_proto as hp  # noqa: E402
from hil_replay import EYE_IDX, ang_err, stats  # noqa: E402

IRIS = list(range(468, 478))
VARIANTS = [("zlib", None, None)] + [("jpeg", q, s) for q in (80, 90, 95, 98) for s in ("420", "444")]


def name_of(v) -> str:
    return "zlib (lossless)" if v[0] == "zlib" else f"jpeg q{v[1]} {v[2]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", default=["Subject03_1_data", "Subject07_2_data", "Subject11_1_data"])
    ap.add_argument("--frames", type=int, default=150, help="consecutive frames per session")
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "hil_codec_study.json")
    args = ap.parse_args()
    from hil_twin import HostBackend, TwinPipeline

    pipe = TwinPipeline()
    acc = {name_of(v): {"bytes": [], "enc_ms": [], "lm_all": [], "lm_eye": [], "lm_iris": [], "pres": [], "gaze_vs_raw": [], "err": [],
                        "open": [], "closed_same": [], "face_lost": 0, "frames": 0} for v in VARIANTS}
    acc["raw"] = {"err": [], "frames": 0}
    t_start = time.time()
    for sess in args.sessions:
        src = hf.open_lbw(sess, "focal", start=args.start, count=args.frames)
        backs = {k: HostBackend(src.geometry.focal_scale) for k in acc}
        pipe.reset()
        print(f"{sess}: {len(src)} frames, t {src.metas[0].t:.1f}-{src.metas[-1].t:.1f} s", flush=True)
        for i in range(len(src)):
            m = src.metas[i]
            canvas = src.canvas(i)
            raw = hp.rgb_to_rgb565_be(canvas)
            res = pipe.process(raw)   # the reference: tracked on the exact frame
            info = dict(seq=i, t=m.t)
            luma, sharp, scene = backs["raw"].image_quality(raw, res["landmarks"] if res["face"] else None)
            r_raw = backs["raw"].step(i, m.t, res, luma, sharp, bool(res["face"]), False, frame=raw, scene=scene)
            acc["raw"]["frames"] += 1
            if r_raw["gv"] and m.label is not None:
                acc["raw"]["err"].append(ang_err(r_raw["gv"], m.label))
            for v in VARIANTS:
                a = acc[name_of(v)]
                t0 = time.perf_counter()
                payload = hp.encode(v[0], canvas, v[1] or 95, v[2] == "444")
                a["enc_ms"].append((time.perf_counter() - t0) * 1e3)
                a["bytes"].append(len(payload))
                frame = hp.decode(v[0], payload)
                a["frames"] += 1
                if res.get("roi") is None:
                    vres = {"face": 0, "presence": 0.0, "tracked": 0, "ran_detector": 1, "landmarks": None}
                else:
                    img = hp.rgb565_be_to_rgb(frame)
                    lres, pres = pipe._landmarks(img, res["roi"])
                    lm = None if lres is None else lres["landmarks"]
                    vres = {"face": int(lm is not None), "presence": pres, "tracked": res["tracked"], "ran_detector": res["ran_detector"],
                            "landmarks": lm, **(lres or {})}
                    if res["face"]:
                        a["pres"].append(abs(pres - res["presence"]))
                        if lm is None:
                            a["face_lost"] += 1
                        else:
                            d = np.linalg.norm((lm[:, :2] - res["landmarks"][:, :2]) * (hp.W, hp.H), axis=1)
                            a["lm_all"].append(float(d.mean()))
                            a["lm_eye"].append(float(d[EYE_IDX].mean()))
                            a["lm_iris"].append(float(d[IRIS].mean()))
                b = backs[name_of(v)]
                l2, s2, sc2 = b.image_quality(frame, vres["landmarks"] if vres["face"] else None)
                r = b.step(i, m.t, vres, l2, s2, bool(vres["face"]), False, frame=frame, scene=sc2)
                if r["gv"] and r_raw["gv"]:
                    a["gaze_vs_raw"].append(ang_err(r["gv"], r_raw["gv"]))
                if r["gv"] and m.label is not None:
                    a["err"].append(ang_err(r["gv"], m.label))
                if r.get("open") is not None and r_raw.get("open") is not None:
                    a["open"].append(abs(r["open"] - r_raw["open"]))
                a["closed_same"].append(int(r.get("closed") == r_raw.get("closed")))
    table = {"_meta": {"sessions": args.sessions, "frames_per_session": args.frames, "start": args.start, "geometry": "focal",
                       "seconds": round(time.time() - t_start, 1),
                       "raw_gaze_err_vs_label_deg": stats(acc["raw"]["err"])}}
    print(f"\nraw (exact RGB565): gaze error against the label {stats(acc['raw']['err'])}\n")
    print(f"{'variant':18s} {'KB':>6s} {'fps@0.9MB/s':>11s} {'lm px':>7s} {'eye px':>7s} {'iris px':>7s} {'gaze vs raw':>11s} {'p90':>6s} "
          f"{'err vs label':>12s} {'open':>7s} {'lost':>5s}")
    for v in VARIANTS:
        n = name_of(v)
        a = acc[n]
        row = {"payload_kb": round(float(np.mean(a["bytes"])) / 1024, 1), "host_encode_ms": round(float(np.mean(a["enc_ms"])), 1),
               "transfer_fps_at_0p9MBps": round(0.9e6 / float(np.mean(a["bytes"])), 1),
               "landmark_px_vs_raw": {"all": stats(a["lm_all"], 4), "eye_region": stats(a["lm_eye"], 4), "iris": stats(a["lm_iris"], 4)},
               "presence_abs_diff": stats(a["pres"], 5), "network_gaze_deg_vs_raw": stats(a["gaze_vs_raw"], 4),
               "gaze_err_vs_label_deg": stats(a["err"], 4), "openness_abs_diff": stats(a["open"], 5),
               "eyes_closed_agreement": round(float(np.mean(a["closed_same"])), 5), "face_lost_frames": a["face_lost"], "frames": a["frames"]}
        table[n] = row
        g = row["network_gaze_deg_vs_raw"] or {}
        e = row["gaze_err_vs_label_deg"] or {}
        lm = row["landmark_px_vs_raw"]
        print(f"{n:18s} {row['payload_kb']:6.1f} {row['transfer_fps_at_0p9MBps']:11.1f} {(lm['all'] or {}).get('mean', 0):7.3f} "
              f"{(lm['eye_region'] or {}).get('mean', 0):7.3f} {(lm['iris'] or {}).get('mean', 0):7.3f} {g.get('mean', 0):11.3f} {g.get('p90', 0):6.3f} "
              f"{e.get('mean', 0):12.3f} {(row['openness_abs_diff'] or {}).get('mean', 0):7.4f} {a['face_lost']:5d}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
