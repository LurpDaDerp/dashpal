#!/usr/bin/env python3
"""Track T11 part (a): face acquisition and eye detail against face size, float and shipped integer front end.

  .venv/bin/python -B tools/we2/face_size.py [--frames-d100 3] [--frames-lbw 6] [--jobs 8] [--out tools/we2/results/face_size.json]

Frames: people held out of track T1 and in gaze-deploy's tune split (tools/we2/mount_data.py): 100-Driver Cam1 and Cam2, day and night
(up to --frames-d100 frames per recording, from different clips), and LBW subjects 21-27 (--frames-lbw per session). Cam4
is left out: it films the driver from the side and the float pipeline finds no face on most of its frames.

Each frame is rendered as the WE2's 640 x 480 view with the driver's outer-eye-corner distance (IOD) set to each of
IOD_TARGETS px (the face centre at a random place, the same for every size), converted to I420 and decoded with the exact
sampler. On that frame:
  * full-frame detector (letterbox, as the firmware runs it), float (MediaPipe) and shipped int16 (T1 a16w8): driver found
    (a detection whose centre lies in the driver's landmark box and whose width is 0.5-2x the box width), its score, and
    other detections, each sorted by the float landmark model's presence on its ROI: >= 0.5 another real face
    (passengers are real faces), < 0.5 a false face;
  * zoomed detector windows (square, side 320 px = 2x and 213 px = 3x), the face centre placed at a random point of the
    window's central 50 %: the same counts, and false faces over every window of the 2x and 3x tile grids;
  * eye detail on the float detector's ROI (when found): float landmark model and the shipped a16w8 model against the
    reference (the float model on the full-resolution source, mapped into the frame), in % of IOD; iris-in-eye in % of eye
    width (T1's measure, every eye and axis pooled); EAR. Also the integer model against the float model on the same crop
    (T1's landmark gate quantities, at this face size).
Nothing is tuned here; no ground truth is used.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "we2"))
sys.path.insert(0, str(ROOT / "tools" / "models"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import mount_data as D  # noqa: E402

IOD_TARGETS = (16, 20, 24, 28, 32, 36, 40, 45, 50, 60, 70, 85, 100, 120)
WINDOWS = (320, 213)
W, H = D.W, D.H
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
IRIS = list(range(468, 478))
EYE_IRIS = EYE_R + EYE_L + IRIS
_NETS = {}


def nets():
    if not _NETS:
        from tests import mpgraph_ref as R
        from frontend_ref import IntNets
        _NETS["f"] = R.Nets()
        _NETS["q"] = IntNets()
    return _NETS


def rel_iris(L):
    out = []
    for iris, a, b in ((range(468, 473), 33, 133), (range(473, 478), 263, 362)):
        c = L[list(iris), :2].mean(0)
        w = np.linalg.norm(L[a, :2] - L[b, :2])
        out.append((c - (L[a, :2] + L[b, :2]) / 2) / w)
    return np.stack(out)


def ear(L):
    out = []
    for p1, p2, p3, p4, p5, p6 in ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)):
        d = lambda a, b: np.linalg.norm(L[a, :2] - L[b, :2])  # noqa: E731
        out.append((d(p2, p6) + d(p3, p5)) / (2.0 * d(p1, p4)))
    return np.array(out)


def detect(rgb, net, roi):
    """Detector on the square ROI (cx, cy, w, h, 0) of rgb (zero border), as the firmware's letterbox or zoom window."""
    from tests import mpgraph_ref as R
    x = R.warp(rgb, *roi, 128, 128, cv2.BORDER_CONSTANT).astype(np.float32) / 127.5 - 1.0
    rb, rs = net.detector(x)
    return [R.project(d, roi, W, H) for d in R.nms(R.decode(rb, rs))]


def classify(dets, rgb, box):
    """(driver detection or None, extra real faces, false faces) for projected detections against the driver's box."""
    from tests import mpgraph_ref as R
    bw = box[2] - box[0]
    hit, real, false = None, 0, 0
    for d in sorted(dets, key=lambda d: -d["s"]):
        b = d["box"] * [W, H, W, H]
        c = (b[:2] + b[2:]) / 2
        if hit is None and box[0] <= c[0] <= box[2] and box[1] <= c[1] <= box[3] and 0.5 * bw <= b[2] - b[0] <= 2.0 * bw:
            hit = d
            continue
        roi = R.roi_from_detection(d, W, H)
        _, logit = nets()["f"].landmarks(R.landmark_input(rgb, roi))
        if 1 / (1 + math.exp(-logit)) >= 0.5:
            real += 1
        else:
            false += 1
    return hit, real, false


def tile_grid(side):
    n_x = max(1, math.ceil(2 * W / side - 1))
    n_y = max(1, math.ceil(2 * H / side - 1))
    return [(side / 2 + (W - side) * i / max(1, n_x - 1), side / 2 + (H - side) * j / max(1, n_y - 1)) for j in range(n_y)
            for i in range(n_x)]


def landmarks(rgb, net, roi):
    from tests import mpgraph_ref as R
    raw, logit = net.landmarks(R.landmark_input(rgb, roi, uint8_warp=True))
    lm, p = R.landmarks_decode(raw, logit, roi, W, H)
    return lm[:, :2] * [W, H], p


def eye_detail(lm, ref, iod):
    d = np.linalg.norm(lm[EYE_IRIS] - ref[EYE_IRIS], axis=1) / iod * 100
    ri = np.abs(rel_iris(lm) - rel_iris(ref)).ravel() * 100
    return dict(eye_iris_pct_iod=float(d.mean()), iris_in_eye=ri.tolist(), ear_abs=np.abs(ear(lm) - ear(ref)).tolist())


def work(item):
    from tests import mpgraph_ref as R
    k, src, path, tod, person, seed = item
    rgb_src = D.load_rgb(path)
    if rgb_src is None:
        return None
    f = D.locate_face(rgb_src, nets()["f"])
    if f is None:
        return dict(k=k, src=src, tod=tod, person=person, path=path, located=False)
    rng = np.random.default_rng(seed)
    place = (rng.uniform(0.3, 0.7), rng.uniform(0.35, 0.65))
    woff = rng.uniform(-0.25, 0.25, size=(len(WINDOWS), 2))
    rows = []
    for T in IOD_TARGETS:
        frame, tf = D.render_mount(rgb_src, f["centre"], f["iod"], T, place)
        _, rgb = D.yuv_round_trip(frame)
        ref = D.map_points(f["lm_px"], tf)
        box = np.r_[ref.min(0), ref.max(0)]
        iod = float(np.linalg.norm(ref[33] - ref[263]))
        r = dict(T=T, iod=iod, box_w=float(box[2] - box[0]), inside=bool(box[0] >= 0 and box[1] >= 0 and box[2] <= W and box[3] <= H))
        lb = R.letterbox(W, H) + (0.0,)
        for name in ("f", "q"):
            hit, real, false = classify(detect(rgb, nets()[name], lb), rgb, box)
            r[f"full_{name}"] = dict(hit=hit is not None, score=float(hit["s"]) if hit else None, real=real, false=false)
            if name == "f" and hit is not None:
                roi = R.roi_from_detection(hit, W, H)
                lf, pf = landmarks(rgb, nets()["f"], roi)
                lq, pq = landmarks(rgb, nets()["q"], roi)
                r["detail"] = dict(presence_f=pf, presence_q=pq, float_vs_ref=eye_detail(lf, ref, iod),
                                   int_vs_ref=eye_detail(lq, ref, iod), int_vs_float=eye_detail(lq, lf, iod))
            for wi, side in enumerate(WINDOWS):
                c = np.array(f["centre"]) * tf[0] + tf[1:]
                c = c - woff[wi] * side
                roi = (float(c[0]), float(c[1]), float(side), float(side), 0.0)
                hit, real, false = classify(detect(rgb, nets()[name], roi), rgb, box)
                r[f"win{side}_{name}"] = dict(hit=hit is not None, score=float(hit["s"]) if hit else None, real=real, false=false)
                if T in (24, 36, 50):   # false faces over the whole tile grid (three sizes keep the run short)
                    fl = rl = 0
                    for (cx, cy) in tile_grid(side):
                        _, re_, fa = classify(detect(rgb, nets()[name], (cx, cy, float(side), float(side), 0.0)), rgb, box)
                        fl += fa
                        rl += re_
                    r[f"grid{side}_{name}"] = dict(tiles=len(tile_grid(side)), false=fl, real=rl)
        rows.append(r)
    return dict(k=k, src=src, tod=tod, person=person, path=path, located=True, iod_src=f["iod"], place=place, rows=rows)


def items(n_d100, n_lbw, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    for g in D.d100_groups(cams=("Cam1", "Cam2"), need=()):
        clips = list(g["clips"].values())
        for j in rng.permutation(len(clips))[:n_d100]:
            fr = clips[j]
            out.append(("d100", fr[int(rng.integers(len(fr)))], g["tod"], g["person"]))
    for s in D.lbw_sequences():
        for j in rng.choice(len(s["frames"]), n_lbw, replace=False):
            out.append(("lbw", s["frames"][int(j)], "day", s["person"]))
    return [(k, *it, int(rng.integers(1 << 30))) for k, it in enumerate(out)]


def summarise(res):
    ok = [r for r in res if r and r["located"]]
    out = {}
    for sub in ("all", "d100_day", "d100_night", "lbw"):
        sel = [r for r in ok if sub == "all" or (r["src"] + ("_" + r["tod"] if r["src"] == "d100" else "")) == sub]
        if not sel:
            continue
        per = {}
        for ti, T in enumerate(IOD_TARGETS):
            rows = [r["rows"][ti] for r in sel if r["rows"][ti]["inside"]]
            if not rows:
                continue
            e = dict(n=len(rows), iod_median=float(np.median([x["iod"] for x in rows])))
            for key in ["full_f", "full_q"] + [f"win{s}_{n}" for s in WINDOWS for n in "fq"]:
                e[key] = dict(found=float(np.mean([x[key]["hit"] for x in rows])),
                              false_per_frame=float(np.mean([x[key]["false"] for x in rows])),
                              real_other_per_frame=float(np.mean([x[key]["real"] for x in rows])))
            for key in [f"grid{s}_{n}" for s in WINDOWS for n in "fq"]:
                g = [x[key] for x in rows if key in x]
                if g:
                    e[key] = dict(tiles=int(sum(x["tiles"] for x in g)), false=int(sum(x["false"] for x in g)),
                                  real=int(sum(x["real"] for x in g)))
            det = [x["detail"] for x in rows if "detail" in x]
            if det:
                dd = {}
                for which in ("float_vs_ref", "int_vs_ref", "int_vs_float"):
                    ri = np.concatenate([x[which]["iris_in_eye"] for x in det])
                    ea = np.concatenate([x[which]["ear_abs"] for x in det])
                    dd[which] = dict(n=len(det), eye_iris_pct_iod_mean=float(np.mean([x[which]["eye_iris_pct_iod"] for x in det])),
                                     iris_in_eye_p95=float(np.percentile(ri, 95)), ear_abs_p95=float(np.percentile(ea, 95)))
                dd["presence_q_below_half"] = int(sum(x["presence_q"] < 0.5 for x in det))
                dd["presence_f_below_half"] = int(sum(x["presence_f"] < 0.5 for x in det))
                e["detail"] = dd
            per[str(T)] = e
        out[sub] = dict(frames=len(sel), by_iod=per)
    return out


def mount_table():
    """IOD in px at 640 x 480 for the Seeed OV5647 lenses (pinhole focal lengths, see T11.md section 2)."""
    px = 2592 / 640 * 1.4e-3     # mm per 640-px pixel: OV5647 1.4 um pixels, full 2592-px width read out as 640 (4x skip)
    lenses = {
        "OV5647-62, 62 deg read as horizontal": 320 / math.tan(math.radians(31)),
        "OV5647-62, 3.4 mm focal length": 3.4 / px,
        "OV5647-62, 62 deg read as diagonal (firmware default)": 400 / math.tan(math.radians(31)),
        "OV5647-160, 160 deg diagonal, equidistant fisheye (centre)": 400 / math.radians(80),
        "OV5647-160, 3.15 mm focal length (centre)": 3.15 / px,
    }
    out = {}
    for name, fx in lenses.items():
        out[name] = dict(fx=round(fx, 1), iod_px={f"{d:.1f} m": {f"yaw {y}": round(D.iod_px(fx, d, y), 1) for y in (0, 30)}
                                                  for d in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-d100", type=int, default=4)
    ap.add_argument("--frames-lbw", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "tools" / "we2" / "results" / "face_size.json"))
    a = ap.parse_args()
    t0 = time.time()
    its = items(a.frames_d100, a.frames_lbw)
    print(f"{len(its)} frames, {len(IOD_TARGETS)} sizes", flush=True)
    with mp.get_context("fork").Pool(a.jobs) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(work, its, chunksize=2)):
            res.append(r)
            if i % 25 == 0:
                print(f"{i}/{len(its)} {time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: r["k"] if r else 1 << 40)
    report = dict(about=__doc__.split("\n\n")[0], iod_targets=IOD_TARGETS, windows=WINDOWS, mount=mount_table(),
                  summary=summarise(res), seconds=round(time.time() - t0, 1),
                  frames=[{k: v for k, v in r.items() if k != "rows"} for r in res if r])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1, default=float) + "\n")
    rows_out = Path(a.out).with_suffix(".rows.json")
    rows_out.write_text(json.dumps([r for r in res if r], default=float) + "\n")
    s = report["summary"]["all"]["by_iod"]
    for T in s:
        e = s[T]
        print(T, e["n"], " ".join(f"{k}={e[k]['found']:.2f}/{e[k]['false_per_frame']:.2f}" for k in e if k.startswith(("full", "win"))),
              "detail" if "detail" in e else "", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
