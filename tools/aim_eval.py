#!/usr/bin/env python3
"""The aim score's evidence (docs/AIM_LIMITS.md): where the deployed models follow a driver's gaze reliably, by camera
placement, and how the setup's aim score (dms/aim.py, the aim.* settings) rates those placements.

Four steps:

    sweep   Look Both Ways held-out drivers re-rendered (esp-gaze-synth renderer v3) for camera placements that vary the
            camera angle to the face, where the face sits in the frame, the distance, the roll and the corners, run
            through the board's host twin (tools/hil_twin.py: the deployed face / eye / gaze models, the device's back end
            and dms-core).  Writes per-frame rows (.npy) per session piece into --out.  Needs the esp-gaze-synth checkout,
            the LBW frames and the teacher archive (--synth, --lbw, --teacher); ~40 min on 15 WSL workers.
    derive  One run directory -> <dir>_derived.npz: every row with its centred gaze error (the chain's median offset
            removed, what calibration absorbs).
    cells   Derived runs -> tests/data/aim_cells.json: one row per placement with the measured metrics, its class
            (reliable / marginal / unreliable) and the resting-pose aim inputs (the median of the board-measured inputs
            over each chain's frames 3-12, the driver still and looking ahead as the aiming step asks).
    report  The fixture scored with dms/aim.py: the class table and the camera-angle grid of docs/AIM_LIMITS.md.

    python tools/aim_eval.py sweep --out runs/aim --sets angle,pos,dist,mix,dfine,dtrack,roll,corner,edge
    python tools/aim_eval.py derive runs/aim
    python tools/aim_eval.py cells runs/aim_derived.npz --out tests/data/aim_cells.json
    python tools/aim_eval.py report

Reliable: the face tracked in 98 % of frames or more, a centred gaze error of 3.3 deg or less (median) and 9.6 or less
(90th percentile), raw error 9 deg or less.  Unreliable: tracked under 95 %, or centred error over 4.0 / 11.0, or raw over
12.  Otherwise marginal.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "tests/data/aim_cells.json"
for p in (str(ROOT / "tools"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

HELDOUT = ("Subject03", "Subject07", "Subject11", "Subject15", "Subject19", "Subject23", "Subject27")
LBW_FOCAL, LBW_SIDE = 1.1614, 800
W, H = 640, 480
FOCAL = 0.77
EYE_OFFSET = 2.0
CHAIN = 12
CHAINS_PER_SESSION = 2
REL = dict(face=0.98, cerr=3.3, c90=9.6, raw=9.0)       # reliable at or within all four
UNREL = dict(face=0.95, cerr=4.0, c90=11.0, raw=12.0)   # unreliable beyond any one

FIELDS = ("set", "pi", "az", "el", "dist", "offx", "offy", "roll", "d0", "chain", "pos",
          "face", "pres", "trk", "det", "q", "gaze", "err", "gy", "gp", "ly", "lp",
          "hy", "hp", "hr", "inf", "bx", "by", "iod",
          "gt_inf", "gt_bx", "gt_by", "gt_iod", "lm_px", "eye_px", "eyeq", "label_ok", "luma",
          "x0", "x1", "y0", "y1", "gx0", "gx1", "gy0", "gy1")
Q = {"TRACKING": 0, "HEAD_ONLY": 1, "LOST": 2}
SET_NAMES = {0: "angle", 1: "pos", 2: "dist", 3: "mix", 4: "dfine", 5: "dtrack", 6: "roll", 7: "corner", 8: "edge_x",
             9: "edge_y", 10: "edge_x_450", 11: "edge_y_450"}


def placements(sets: set[str]) -> list[tuple]:
    """(set, az, el, dist, offx, offy, roll, d0): d0 = the distance of the chain's first 2 frames (NaN = dist)"""
    out = []
    nan = float("nan")
    if "angle" in sets:      # the camera's angle to the face, 650 mm, centred
        for el in range(-20, 41, 10):
            for az in range(-50, 51, 10):
                out.append((0, az, el, 650.0, 0.0, 0.0, 0.0, nan))
    if "pos" in sets:        # where the face sits (the camera rotated about its own centre)
        for oy in range(-30, 31, 3):
            for ox in range(-39, 40, 3):
                out.append((1, 0, -10, 650.0, float(ox), float(oy), 0.0, nan))
    if "dist" in sets:
        for d in (250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 800, 900, 1000, 1100, 1200, 1400, 1600, 1900):
            out.append((2, 0, -10, float(d), 0.0, 0.0, 0.0, nan))
    if "mix" in sets:        # angle x position, and position at a close / far seat
        for az in (-30, 30):
            for ox in range(-30, 31, 6):
                out.append((3, az, -10, 650.0, float(ox), 0.0, 0.0, nan))
        for oy in range(-24, 25, 6):
            out.append((3, 0, 20, 650.0, 0.0, float(oy), 0.0, nan))
        for d in (450, 1000):
            for ox in range(-36, 37, 6):
                out.append((3, 0, -10, float(d), float(ox), 0.0, 0.0, nan))
    if "dfine" in sets:      # acquisition at the far limit
        for d in range(700, 1001, 25):
            out.append((4, 0, -10, float(d), 0.0, 0.0, 0.0, nan))
    if "dtrack" in sets:     # acquired at 650 mm, then moved back: the tracking limit
        for d in range(700, 1401, 50):
            out.append((5, 0, -10, float(d), 0.0, 0.0, 0.0, 650.0))
    if "roll" in sets:
        for r in range(-35, 36, 5):
            out.append((6, 0, -10, 650.0, 0.0, 0.0, float(r), nan))
    if "edge" in sets:       # fine steps near the frame edges
        for ox in np.arange(-34.5, 34.6, 1.5):
            out.append((8, 0, -10, 650.0, float(ox), 0.0, 0.0, nan))
        for oy in np.arange(-30.0, 24.1, 1.5):
            out.append((9, 0, -10, 650.0, 0.0, float(oy), 0.0, nan))
        for ox in np.arange(-34.5, 34.6, 3.0):
            out.append((10, 0, -10, 450.0, float(ox), 0.0, 0.0, nan))
        for oy in np.arange(-30.0, 24.1, 3.0):
            out.append((11, 0, -10, 450.0, 0.0, float(oy), 0.0, nan))
    if "corner" in sets:     # the corners at a close seat
        for ox in range(-30, 31, 6):
            for oy in range(-24, 25, 6):
                out.append((7, 0, -10, 450.0, float(ox), float(oy), 0.0, nan))
    return out


# ---------------------------------------------------------------------------------------------------- sweep
_G: dict = {}


def _init(synth: str) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if synth not in sys.path:
        sys.path.insert(0, synth)
    import cv2
    cv2.setNumThreads(1)
    from hil_twin import HostBackend, TwinPipeline
    _G["pipe"] = TwinPipeline()
    _G["back"] = HostBackend(FOCAL)


def session_rest(lms):
    from synth import geom, mesh
    Rs, A = [], []
    for lm in lms:
        X = mesh.reconstruct(lm.astype(np.float64), LBW_SIDE, LBW_SIDE, LBW_FOCAL, 1.0)
        Rs.append(mesh.head_axes(X))
        A.append(0.5 * (X[468] + X[473]))
    return geom.mean_rotation(np.array(Rs)), np.median(np.array(A), 0)


def _job(args):
    import cv2
    from hil_proto import rgb_to_rgb565_be
    from synth import geom, render

    from dms.gaze_inputs import eye_center_and_iod, landmark_validity

    lbw, session, fids, lms, labels, R_rest, anchor, plist = args
    pipe, back = _G["pipe"], _G["back"]
    srcs = []
    for k in range(len(fids)):
        img = cv2.imread(str(Path(lbw) / session / "face_ims" / f"{int(fids[k]):08d}_face.png"))
        srcs.append(None if img is None else render.SourceFrame(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), lms[k].astype(np.float64), LBW_FOCAL, relief=1.0))
    rows = []
    eye_idx = np.r_[33, 133, 263, 362, 468, 473, 159, 145, 386, 374]
    for pi, (st, az, el, dist, ox, oy, roll, d0) in enumerate(plist):
        pl = geom.Placement(azimuth=float(az), elevation=float(el), roll=float(roll), distance=float(dist), focal_scale=FOCAL,
                            off_x=float(ox), off_y=float(oy), width=W, height=H)
        R, C = geom.camera_pose(anchor, R_rest, pl)
        if math.isfinite(d0):
            pl0 = geom.Placement(azimuth=float(az), elevation=float(el), roll=float(roll), distance=float(d0), focal_scale=FOCAL,
                                 off_x=float(ox), off_y=float(oy), width=W, height=H)
            R0, C0 = geom.camera_pose(anchor, R_rest, pl0)
        for ch in range(CHAINS_PER_SESSION):
            pipe.reset()
            back.reset()
            for pos in range(CHAIN):
                k = ch * CHAIN + pos
                src = srcs[k]
                row = dict.fromkeys(FIELDS, math.nan)
                row.update({"set": st, "pi": pi, "az": az, "el": el, "dist": dist, "offx": ox, "offy": oy, "roll": roll, "d0": d0,
                            "chain": ch, "pos": pos})
                plc, Rc, Cc = (pl0, R0, C0) if (math.isfinite(d0) and pos < 2) else (pl, R, C)
                t = (int(fids[k]) - int(fids[ch * CHAIN])) / 15.0
                if src is None:
                    rows.append(row)
                    continue
                try:
                    rr = render.render(src, Rc, Cc, plc, eye_offset=EYE_OFFSET)
                    frame = render.compose(src, rr, plc)
                except ValueError:
                    rr, frame = None, np.zeros((H, W, 3), np.uint8)
                if rr is not None:
                    lt = rr.lm
                    row["gt_inf"] = float(np.mean(landmark_validity(lt)))
                    c, iod = eye_center_and_iod(lt, W, H)
                    row["gt_bx"], row["gt_by"], row["gt_iod"] = float(c[0]), float(c[1]), float(iod)
                    row["gx0"], row["gx1"] = float(lt[:, 0].min()), float(lt[:, 0].max())
                    row["gy0"], row["gy1"] = float(lt[:, 1].min() * H / W), float(lt[:, 1].max() * H / W)
                    from egaze.devpipe import cp as scp
                    rects = [(e.cx, e.cy, e.w, e.h, e.rotation) for e in scp.eye_rects(lt, W, H)]
                    q = render.eye_quality(rr, rects)
                    row["eyeq"] = float(q[:, 0].max())
                lab = geom.stored_rotate(labels[k].astype(np.float64), Rc) if rr is not None else None
                if lab is not None and np.all(np.isfinite(lab)) and np.linalg.norm(lab) > 0.5:
                    lab = lab / np.linalg.norm(lab)
                    row["label_ok"] = 1.0
                    row["ly"] = math.degrees(math.atan2(lab[0], lab[2]))
                    row["lp"] = math.degrees(math.atan2(-lab[1], math.hypot(lab[0], lab[2])))
                else:
                    lab = None
                    row["label_ok"] = 0.0
                fb = rgb_to_rgb565_be(frame)
                res = pipe.process(fb, t)
                luma, sharp, scene = back.image_quality(fb, res["landmarks"] if res["face"] else None)
                r = back.step(k, t, res, luma, sharp, True, False, frame=fb, scene=scene)
                row["face"], row["pres"], row["trk"], row["det"] = (float(res["face"]), float(res["presence"]), float(res["tracked"]),
                                                                    float(res["ran_detector"]))
                row["q"] = float(Q.get(r.get("q"), 3))
                row["luma"] = float(luma)
                if res["face"] and res["landmarks"] is not None:
                    lm = np.asarray(res["landmarks"], np.float64)
                    row["inf"] = float(np.mean(landmark_validity(lm)))
                    c, iod = eye_center_and_iod(lm, W, H)
                    row["bx"], row["by"], row["iod"] = float(c[0]), float(c[1]), float(iod)
                    row["x0"], row["x1"] = float(lm[:, 0].min()), float(lm[:, 0].max())
                    row["y0"], row["y1"] = float(lm[:, 1].min() * H / W), float(lm[:, 1].max() * H / W)
                    hd = r.get("head") or [math.nan] * 3
                    row["hy"], row["hp"], row["hr"] = (float(v) if v is not None else math.nan for v in hd)
                    if rr is not None:
                        d = np.linalg.norm((lm[:, :2] - rr.lm[:, :2]) * (W, H), axis=1)
                        row["lm_px"] = float(d.mean())
                        row["eye_px"] = float(d[eye_idx].mean())
                gv = r.get("gv")
                if gv:
                    g = np.asarray(gv, np.float64)
                    g = g / np.linalg.norm(g)
                    row["gaze"] = 1.0
                    row["gy"] = math.degrees(math.atan2(g[0], g[2]))
                    row["gp"] = math.degrees(math.atan2(-g[1], math.hypot(g[0], g[2])))
                    if lab is not None:
                        row["err"] = math.degrees(math.acos(max(-1.0, min(1.0, float(g @ lab)))))
                rows.append(row)
    return session, np.array([[row[f] for f in FIELDS] for row in rows], np.float64)


def _piece(p):
    lbw, s, f, l, g, R, A, items = p
    lo = items[0][0]
    session, arr = _job((lbw, s, f, l, g, R, A, [it[1] for it in items]))
    arr[:, FIELDS.index("pi")] += lo
    return f"{session}_{lo:04d}", arr


def cmd_sweep(a) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    plist = placements(set(a.sets.split(",")))
    if a.limit_placements:
        plist = plist[: a.limit_placements]
    t0 = time.time()
    z = np.load(a.teacher)
    subj, sess, fids, det = z["subject_ids"], z["session_ids"], z["frame_ids"], z["detected"]
    rows_all = np.flatnonzero(np.isin(subj, HELDOUT) & det)
    L, G = z["landmarks"][rows_all], z["gaze_camera"][rows_all]
    sess, fids = sess[rows_all], fids[rows_all]
    print(f"teacher loaded {time.time() - t0:.0f} s, {len(plist)} placements", flush=True)
    if str(a.synth) not in sys.path:
        sys.path.insert(0, str(a.synth))
    rng = np.random.default_rng(a.seed)
    want = set(a.sessions.split(",")) if a.sessions else None
    pieces = []
    step = max(1, len(plist) // 8)   # each session's placements in pieces, so the pool stays busy
    for s in sorted(set(sess)):
        if want and s not in want:
            continue
        idx = np.flatnonzero(sess == s)
        idx = idx[np.argsort(fids[idx])]
        sub = idx[np.linspace(0, len(idx) - 1, min(60, len(idx))).astype(int)]
        R_rest, anchor = session_rest(L[sub])
        pick = []   # two chains of CHAIN consecutive frames, at 1/3 and 2/3 of the session (+ jitter)
        for frac in (1 / 3, 2 / 3)[:CHAINS_PER_SESSION]:
            st = int(frac * (len(idx) - CHAIN)) + int(rng.integers(-50, 50))
            st = max(0, min(len(idx) - CHAIN, st))
            pick.extend(idx[st:st + CHAIN].tolist())
        pick = np.asarray(pick)
        for lo in range(0, len(plist), step):
            pieces.append((str(a.lbw), s, fids[pick].astype(np.int64), L[pick], G[pick].astype(np.float64), R_rest, anchor,
                           [(lo + i, p) for i, p in enumerate(plist[lo:lo + step])]))
    done = 0
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(a.synth),)) as ex:
        for name, arr in ex.map(_piece, pieces):
            np.save(a.out / f"{name}.npy", arr)
            done += 1
            print(f"{done}/{len(pieces)} {name} {arr.shape} {time.time() - t0:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------- derive
def cmd_derive(a) -> int:
    files = sorted(a.run.glob("*.npy"))
    if not files:
        raise SystemExit(f"no .npy rows in {a.run}")
    names = [f.stem.rsplit("_", 1)[0] for f in files]
    uniq = sorted(set(names))
    arrs = [np.load(f) for f in files]
    A = np.concatenate(arrs)
    sid = np.concatenate([np.full(len(x), uniq.index(n)) for x, n in zip(arrs, names)])
    F = {f: i for i, f in enumerate(FIELDS)}
    col = lambda n: A[:, F[n]]  # noqa: E731
    dy, dp = col("gy") - col("ly"), col("gp") - col("lp")
    key = sid * 100000 + col("pi").astype(int) * 10 + col("chain").astype(int)
    cerr = np.full(len(A), np.nan)
    ok = np.isfinite(dy) & np.isfinite(dp)
    order = np.argsort(key, kind="stable")
    for grp in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        g = grp[ok[grp]]
        if len(g) >= 4:   # the chain's median offset removed: what calibration absorbs
            cerr[g] = np.hypot(dy[g] - np.median(dy[g]), dp[g] - np.median(dp[g]))
    out = a.run.parent / f"{a.run.name}_derived.npz"
    np.savez_compressed(out, A=A, sid=sid, cerr=cerr, fields=np.array(FIELDS))
    print(f"{len(A)} rows, {len(uniq)} sessions -> {out}")
    return 0


# ---------------------------------------------------------------------------------------------------- cells
def classify(face: float, cerr: float, c90: float, raw: float) -> str:
    if face >= REL["face"] and cerr <= REL["cerr"] and c90 <= REL["c90"] and raw <= REL["raw"]:
        return "reliable"
    if face < UNREL["face"] or not cerr <= UNREL["cerr"] or not c90 <= UNREL["c90"] or not raw <= UNREL["raw"]:
        return "unreliable"
    return "marginal"


def _nanmed(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else math.nan


def cells_of(path: Path) -> list[dict]:
    z = np.load(path, allow_pickle=False)
    A, cerr = z["A"], z["cerr"]
    F = {f: i for i, f in enumerate(z["fields"].tolist())}
    col = lambda n: A[:, F[n]] if n in F else np.full(len(A), math.nan)  # noqa: E731
    has_box = "x0" in F
    st_, pi_, pos = col("set"), col("pi"), col("pos")
    out = []
    for st, pi in np.unique(np.stack([st_, pi_], 1), axis=0):
        m = (st_ == st) & (pi_ == pi)
        if not has_box and st not in (0, 2):
            continue   # an early run without the landmark box: only its centred placements have a box (below)
        m2 = m & (pos >= 2)
        e = cerr[m2 & np.isfinite(cerr)]
        r = col("err")[m2 & np.isfinite(col("err"))]
        face = float(np.nanmean(col("face")[m2]))
        ce = float(np.median(e)) if len(e) else math.nan
        c90 = float(np.percentile(e, 90)) if len(e) else math.nan
        raw = float(np.median(r)) if len(r) else math.nan
        iod = _nanmed(col("iod")[m2])
        if has_box:
            box = [_nanmed(col(n)[m2]) for n in ("x0", "x1", "y0", "y1")]
        else:   # centred faces: a box from the eye midpoint and a frontal face's own extent (0.8 / 0.8 / 0.6 / 1.3 IOD)
            bx, by = _nanmed(col("bx")[m2]), _nanmed(col("by")[m2])
            box = [bx - 0.8 * iod, bx + 0.8 * iod, by - 0.6 * iod, by + 1.3 * iod]
        val = lambda v: None if not math.isfinite(v) else round(v, 6)  # noqa: E731
        out.append({
            "set": int(st), "set_name": SET_NAMES.get(int(st), str(int(st))), "pi": int(pi),
            "az": val(_nanmed(col("az")[m])), "el": val(_nanmed(col("el")[m])), "dist": val(_nanmed(col("dist")[m])),
            "offx": val(_nanmed(col("offx")[m])), "offy": val(_nanmed(col("offy")[m])), "roll_place": val(_nanmed(col("roll")[m])),
            "class": classify(face, ce, c90, raw),
            "metrics": {"face": val(face), "cerr": val(ce), "c90": val(c90), "raw": val(raw)},
            "rest": {"face": bool(face >= 0.5), "x0": val(box[0]), "x1": val(box[1]), "y0": val(box[2]), "y1": val(box[3]),
                     "aspect": H / W, "iod": val(iod), "yaw": val(_nanmed(col("hy")[m2])), "pitch": val(_nanmed(col("hp")[m2])),
                     "roll": val(_nanmed(col("hr")[m2])), "luma": val(_nanmed(col("luma")[m2]))},
        })
    return out


def cmd_cells(a) -> int:
    rows = []
    for p in a.derived:
        rows += cells_of(p)
    doc = {"notes": ["One row per camera placement of the aim sweep (tools/aim_eval.py; docs/AIM_LIMITS.md): the measured metrics "
                     "over each chain's frames 3-12, the class, and the aim score's resting-pose inputs (medians).",
                     "Reliable: face >= 0.98, cerr <= 3.3, c90 <= 9.6, raw <= 9.0 deg; unreliable: face < 0.95 or cerr > 4.0 or "
                     "c90 > 11.0 or raw > 12.0; else marginal.  None = not measured."],
           "cells": rows}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"{len(rows)} placements -> {a.out}")
    return 0


# ---------------------------------------------------------------------------------------------------- report
def score_cell(c: dict, cfg=None):
    from dms.aim import AimInput, aim_score
    from dms.config import AimConfig
    r = c["rest"]
    f = lambda k: math.nan if r[k] is None else float(r[k])  # noqa: E731
    inp = AimInput(face=bool(r["face"]), x0=f("x0"), x1=f("x1"), y0=f("y0"), y1=f("y1"), aspect=float(r["aspect"]), iod=f("iod"),
                   yaw=f("yaw"), pitch=f("pitch"), roll=f("roll"), luma=f("luma"))
    return aim_score(inp, cfg or AimConfig())


def load_cells(path: Path = CELLS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def cmd_report(a) -> int:
    cells = load_cells(a.cells)
    scores = [score_cell(c).score for c in cells]
    print("| measured class | placements | score min / median / max | >= 0.9 | <= 0.3 |")
    print("|---|---:|---|---:|---:|")
    for cls in ("reliable", "marginal", "unreliable"):
        v = np.array([s for s, c in zip(scores, cells) if c["class"] == cls])
        if len(v):
            print(f"| {cls} | {len(v)} | {v.min():.2f} / {np.median(v):.2f} / {v.max():.2f} | {100 * np.mean(v >= 0.9):.0f} % | "
                  f"{100 * np.mean(v <= 0.3):.0f} % |")
    print("\nScore at the resting pose by camera angle (650 mm, centred; m marginal, u unreliable):\n")
    grid = [c for c in cells if c["set"] == 0]
    azs = sorted({c["az"] for c in grid})
    els = sorted({c["el"] for c in grid})
    print("| el \\ az | " + " | ".join(f"{a_:+.0f}" for a_ in azs) + " |")
    print("|---|" + "---:|" * len(azs))
    for e_ in els:
        row = []
        for a_ in azs:
            c = next((c for c in grid if c["az"] == a_ and c["el"] == e_), None)
            if c is None:
                row.append("-")
                continue
            tag = {"reliable": "", "marginal": " m", "unreliable": " u"}[c["class"]]
            row.append(f"{score_cell(c).score:.2f}{tag}")
        print(f"| {e_:+.0f} | " + " | ".join(row) + " |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--sets", default="angle,pos,dist,mix,dfine,dtrack,roll,corner,edge")
    s.add_argument("--workers", type=int, default=14)
    s.add_argument("--sessions", default="")
    s.add_argument("--limit-placements", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--synth", type=Path, default=Path.home() / "DevelopmentWSL2/esp-gaze-synth")
    s.add_argument("--lbw", type=Path, default=Path.home() / "DevelopmentWSL2/Datasets/lbw/train")
    s.add_argument("--teacher", type=Path, default=Path.home() / "DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/"
                                                                   "module1/lbw_dense_mesh15_track.npz")
    d = sub.add_parser("derive")
    d.add_argument("run", type=Path)
    c = sub.add_parser("cells")
    c.add_argument("derived", type=Path, nargs="+")
    c.add_argument("--out", type=Path, default=CELLS)
    r = sub.add_parser("report")
    r.add_argument("--cells", type=Path, default=CELLS)
    a = ap.parse_args()
    return {"sweep": cmd_sweep, "derive": cmd_derive, "cells": cmd_cells, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
