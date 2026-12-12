#!/usr/bin/env python3
"""Face-clipping benchmark: how far the driver's face can leave the 640 x 480 frame before the WE2 pipeline's gaze, head pose
and eyelid outputs stop being accurate, and which cheap per-frame measure tells the device so (docs/CLIP_BENCH.md).

  systemd-run --user --scope -p MemoryMax=8G -- .venv/bin/python -B tools/we2/clip_bench.py [--procs 10]
  systemd-run --user --scope -p MemoryMax=8G -- .venv/bin/python -B tools/we2/clip_bench.py --quick     # 4 faces, a minute or two

Pipeline: the pinned F4 E1 host twin of the shipped vision-board build (build_we2app_f4e1/libdpv_host.so, sha256 a2d6b1a4...,
the copy tools/gaze_eval/sealed_e1.py pins under build_models/gaze/devpath/sealed2_lib/): dpv_core + dpv_pipe + mpgraph
(BlazeFace detector, R192 face mesh parts a/b/h, E64m eye model on two 64 px eye crops), measurements, gaze head 3 (E1 = V9_R192
landmark ridge + bins_gate eye head), with the product switches 'x lm 192', 'x gz 3', 'x trk 1', 'x roi 0' (gaze every frame),
driven through tools/gaze_eval/devpath.py's worker set-up (tests/we2app_lib.Sim, LiteRT for the networks, no rebuild). FRAMEs
are decoded with dms/dp_link.py; the merged landmarks (478 points; 468-477 = the eye model's iris points) come from
dpvh_landmarks, the eye model's ok flags and crop-clip counter from dpvh_eye_last.

Faces: 40 stills from three gaze sets with ground truth (tools/gaze_eval/adapters.py, never a sealed subject): LBW 10 16 22 24 26
(driving simulator), MPIIFaceGaze p05 p10 p13 (laptop webcam), Columbia 0011 0012 0019 0024 (studio, several head poses; tune
identities, not the shipped model's training identities). Per subject the rows are spread over the gaze labels (farthest-point
sampling on yaw / pitch), seeded.

Rendering: each still is undistorted and scaled about its face (one similarity, outer-eye-corner distance = --iod px) onto a
1480 x 1140 canvas; outside the source image the canvas is a neutral background (grey 118 with faint blurred noise, no face
content). A frame is a 640 x 480 window of the canvas, so the part of the face outside the window is simply absent. The lens
follows the window (the canvas K' with the principal point moved by the window offset, sent with SET_LENS, which only sets the
lens): every window is then the same camera viewing the same scene with its sensor shifted, so frames differ only by the
truncation, and the gaze, head rotation and ground truth compare directly in the camera frame. --fixed-lens keeps the centred
window's lens instead (a fixed device lens; a face pasted off-axis then lacks the oblique view a real off-axis face shows, so the
comparison moves to the ray frame).

Clip amount f: the window edge cuts f of the face's landmark box (lm_box of the unclipped centred frame) off the frame, along x
(left / right), y (top / bottom) or both (corners). f < 0: the face is inside with a margin of -f box sizes.

Modes:
  track  (primary) tracker reset, the centred frame fed until the face is found (devpath's 3-8 feeds), then the window slides at
         <= 10 px per frame to f = -0.15, then f in steps of 0.01 to 0.30 and 0.025 to 1.00, one frame per step (66.7 ms clock):
         the face mesh stays in tracker mode as on the device. Errors against this sweep's own reference: the median over its
         frames at f in [-0.15, -0.05] (face fully inside, near the same edge).
  cold   every f on its own: tracker reset, the frame fed 3 times (up to 8 while no face, devpath), the last FRAME kept (detector
         path). Reference: the cold result at f = -0.10.
Per frame: face / gaze-ran / gaze-valid flags, gaze in the ray frame (Rn(ray) gaze_cam: invariant to where the face sits),
head rotation in the ray frame (Rn(ray) head_R), lids (EAR), eye_ok (FRAME bits) and the eye model's ok flags, the eye crop clip
counter, lm_box, face_box, and the candidate clip measures computed from the frame's own outputs (overhang, outside area,
points outside, iris points outside); the nominal iris positions (the centred frame's iris points moved with the window) give
whether each iris is truly inside.

Output: --out (default tools/we2/results/clip_bench.json): per mode x size x direction x f summaries, the baseline noise, the
measure comparison, the per-side cut-offs and their checks; --raw (default the system temp folder; not committed): every job's
frame rows as a pickle. --from-raw <pickle> re-runs only the analysis. The full run is 560 jobs (about 8 minutes with 12
processes on this PC).
"""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

LIB_PIN = WT / "build_models/gaze/devpath/sealed2_lib/libdpv_host_f4e1_a2d6b1a478cf.so"
LIB_SRC = WT / "build_we2app_f4e1/libdpv_host.so"
LIB_SHA = "a2d6b1a478cf231f57b5a6a37d926c51776e00fb3d2cee4b16fbfb0fff2556e5"
PRE = ["x lm 192", "x gz 3", "x trk 1", "x roi 0"]
F4 = dict(a="build_models/student/export/parts/R192_float_a16w8_a.tflite",
          b="build_models/student/export/parts/R192_float_a16w8_b.tflite",
          h="build_models/student/export/parts/R192_float_a16w8_h.tflite",
          eye="build_models/eye/train/E64m/E64m_a16w8_minmax.tflite", fs=1)

W, H = 640, 480
MX, MY = 420, 330                     # canvas margin around the centred window
CW, CH = W + 2 * MX, H + 2 * MY
BG_GREY = 118
DT_MS = 66.7
IOD_MAIN, IOD_SMALL, IOD_LARGE = 60.0, 40.0, 90.0   # outer-eye-corner px: about 1.0 m, 1.5 m, 0.67 m with the default lens
SIDES = ("left", "right", "top", "bottom")
CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right")
DIRS = SIDES + CORNERS
F_REPORT = (0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90, 1.00)
REF_LO, REF_HI = -0.15, -0.05         # tracking reference window (face fully inside, near the edge)
GAZE_ALLOW, HEAD_ALLOW, LID_ALLOW = 2.0, 2.0, 0.02   # degradation allowed over the baseline p90 (design choice, CLIP_BENCH.md)
COLD_REF_F = -0.10
FACES = {"lbw": (("10", "16", "22", "24", "26"), 3), "mpiifacegaze": (("p05", "p10", "p13"), 4),
         "columbia": (("0011", "0012", "0019", "0024"), 3)}
EXTRA_FACE = ("lbw", "10")            # one more still to reach 40
SEED = 20261211
IRIS = (list(range(468, 473)), list(range(473, 478)))     # subject's right eye (image left), left eye
EYE_PTS = ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
           [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])
FF_FACE, FF_GAZE = 0x1, 0x2          # dp_link FF_FACE, FF_GAZE


def axis_of(direction):
    sx = -1 if "left" in direction else (1 if "right" in direction else 0)
    sy = -1 if "top" in direction else (1 if "bottom" in direction else 0)
    return sx, sy


def f_schedule():
    a = np.round(np.arange(-0.15, 0.30 + 1e-9, 0.01), 4)
    b = np.round(np.arange(0.325, 1.0 + 1e-9, 0.025), 4)
    return np.concatenate([a, b])


# ------------------------------------------------------------------------------------------------ face selection
def farthest_points(yp, k, rng):
    idx = [int(rng.integers(len(yp)))]
    d = np.linalg.norm(yp - yp[idx[0]], axis=1)
    while len(idx) < min(k, len(yp)):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(yp - yp[i], axis=1))
    return idx


def select_faces(quick=False):
    from tools.gaze_eval import adapters as A
    from tools.gaze_eval import geometry as G
    rng = np.random.default_rng(SEED)
    faces = []
    for set_name, (subjects, per) in FACES.items():
        for sj in subjects:
            d = A.load(set_name, [sj])
            ok = np.isfinite(d["lm"][:, :, :2]).all((1, 2)) & np.isfinite(d["label"]).all(1)
            rows = np.flatnonzero(ok)
            if set_name == "lbw":            # sequences: thin to every 25th labelled frame before sampling
                rows = rows[::25]
            yp = np.asarray(G.yaw_pitch_deg(np.asarray(d["label"], np.float64)[rows]), np.float64).reshape(len(rows), 2)
            n = per + (1 if (set_name, sj) == EXTRA_FACE else 0)
            for j in farthest_points(yp, n, rng):
                i = int(rows[j])
                faces.append(dict(set=set_name, subject=sj, row=i, src=str(d["src"][i]), K=np.asarray(d["K"][i], float),
                                  dist=np.asarray(d["dist"][i], float), w=int(d["w"][i]), h=int(d["h"][i]),
                                  lm=np.asarray(d["lm"][i], np.float32), label=np.asarray(d["label"][i], float),
                                  label_yp=[float(v) for v in yp[j]]))
    for k, f in enumerate(faces):
        f["id"] = k
    if quick:
        faces = [faces[0], faces[16], faces[28], faces[5]]
    return faces


# ------------------------------------------------------------------------------------------------ rendering
def canvas_of(face, iod):
    """(canvas RGB CH x CW, Similarity source -> canvas, centred-window lens tuple)."""
    import cv2
    from tools.gaze_eval import geometry as G
    from tools.gaze_eval import adapters as A
    img = A.read_src(face["set"], face["src"])
    K, dist = face["K"], face["dist"]
    px = G.undistort_px(face["lm"][:, :2].astype(np.float64) * [face["w"], face["h"]], K, dist)
    s = iod / float(np.linalg.norm(px[33] - px[263]))
    c = 0.5 * (px.min(0) + px.max(0))
    sim = G.Similarity(s, MX + G.DEV_C_CV[0] - s * c[0], MY + G.DEV_C_CV[1] - s * c[1])
    xs, ys = np.meshgrid(np.arange(CW, dtype=np.float64), np.arange(CH, dtype=np.float64))
    u, v = (xs - sim.tx) / s, (ys - sim.ty) / s
    if G.has_dist(dist):
        fx, fy, cx, cy = (float(q) for q in K)
        xd, yd = G.distort_norm((u - cx) / fx, (v - cy) / fy, dist)
        u, v = fx * xd + cx, fy * yd + cy
    src = img
    if s < 1.0:
        src = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        u, v = (u + 0.5) * s - 0.5, (v + 0.5) * s - 0.5
    u32, v32 = u.astype(np.float32), v.astype(np.float32)
    out = cv2.remap(src, u32, v32, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)).astype(np.float32)
    mask = cv2.remap(np.ones(src.shape[:2], np.float32), u32, v32, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=0)[..., None]
    rng = np.random.default_rng([SEED, face["id"]])
    noise = cv2.GaussianBlur(rng.normal(0, 1, (CH // 8, CW // 8)).astype(np.float32), (0, 0), 2.0)
    noise = cv2.resize(noise / (noise.std() + 1e-6), (CW, CH), interpolation=cv2.INTER_LINEAR) * 6.0
    bg = np.clip(BG_GREY + noise, 0, 255)[..., None].repeat(3, 2)
    canvas = np.clip(np.round(out * mask + bg * (1 - mask)), 0, 255).astype(np.uint8)
    return canvas, sim, sim.device_K(K)          # OpenCV K' of the canvas; a window at (x, y) has K' - (0, 0, x, y)


# ------------------------------------------------------------------------------------------------ worker
_S = {}


def lib_path():
    for p in (LIB_PIN, LIB_SRC):
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == LIB_SHA:
            return p
    raise SystemExit(f"no host twin with sha256 {LIB_SHA[:12]} at {LIB_PIN} or {LIB_SRC}")


def variant():
    from tools.gaze_eval import devpath as D
    sys.path.insert(0, str(WT / "tools/hw"))
    import inject_face as IF
    calls = [[fn, list(args)] for fn, args in IF.host_pre_plan(PRE) if fn != "skip"]
    return dict(D.SHIPPED, name="clip_bench", lib=str(lib_path()), f4={k: (str(WT / p) if isinstance(p, str) else p)
                                                                         for k, p in F4.items()}, host_calls=calls)


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from tools.gaze_eval import devpath as D
    D._init(variant())
    _S.update(D._W)
    _S["fid"] = 0


def ray_rot(ray):
    """mpg_ray_rotation (mpg_lens.c): Rn maps the unit ray to +z; g_ray = Rn g_cam."""
    a = np.asarray(ray, np.float64)
    a = a / np.linalg.norm(a)
    v0, v1, c = a[1], -a[0], a[2]
    k = 1.0 / (1.0 + c)
    return np.array([[1 - v1 * v1 * k, v0 * v1 * k, v1], [v0 * v1 * k, 1 - v0 * v0 * k, -v0], [-v1, v0, 1 - (v0 * v0 + v1 * v1) * k]])


def measures(lm_box, face_box, lm):
    """Candidate clip measures from one frame's own outputs (NaN without a face)."""
    out = dict(ovh=np.nan, ovh_l=np.nan, ovh_r=np.nan, ovh_t=np.nan, ovh_b=np.nan, area_out=np.nan, fb_ovh=np.nan,
               pts_out=-1, mesh_out=-1, iris_out_r=-1, iris_out_l=-1, eye_out_r=-1, eye_out_l=-1)
    b = np.asarray(lm_box, np.float64)
    if not np.isfinite(b).all() or b[2] <= b[0] or b[3] <= b[1]:
        return out
    bw, bh = b[2] - b[0], b[3] - b[1]
    l, r, t, bt = -b[0] / bw, (b[2] - 1) / bw, -b[1] / bh, (b[3] - 1) / bh
    out.update(ovh_l=l, ovh_r=r, ovh_t=t, ovh_b=bt, ovh=max(l, r, t, bt))
    iw = max(0.0, min(b[2], 1) - max(b[0], 0))
    ih = max(0.0, min(b[3], 1) - max(b[1], 0))
    out["area_out"] = 1.0 - iw * ih / (bw * bh)
    fb = np.asarray(face_box, np.float64) / [W, H, W, H]
    fw, fh = fb[2] - fb[0], fb[3] - fb[1]
    out["fb_ovh"] = max(-fb[0] / fw, (fb[2] - 1) / fw, -fb[1] / fh, (fb[3] - 1) / fh)
    x, y = lm[:, 0], lm[:, 1]
    o = (x < 0) | (x >= 1) | (y < 0) | (y >= 1)
    out.update(pts_out=int(o.sum()), mesh_out=int(o[:468].sum()), iris_out_r=int(o[IRIS[0]].sum()), iris_out_l=int(o[IRIS[1]].sum()),
               eye_out_r=int(o[EYE_PTS[0]].sum()), eye_out_l=int(o[EYE_PTS[1]].sum()))
    return out


def feed(buf, lens=None):
    s, L = _S["s"], _S["L"]
    if lens is not None:                 # SET_LENS only sets the lens (dpv_pipe_set_lens); the track is untouched
        s.send(L.Control(L.OP_SET_LENS, lens=tuple(float(x) for x in lens)))
        s.poll()
    s.frame(buf, W, H, _S["fid"], 1)
    _S["fid"] += 1
    fr = [m for t, _, m in s.take() if t == L.T_FRAME]
    s.advance(DT_MS)
    s.poll()
    return fr[-1] if fr else None


def reset(lens):
    s, L, WL = _S["s"], _S["L"], _S["WL"]
    s.send(L.Control(L.OP_RESET_TRACKER))
    s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
    s.send(L.Control(L.OP_SET_LENS, lens=tuple(float(x) for x in lens)))
    s.poll()
    s.take()
    s.lib.dpvh_orient_flags(0, 0)
    s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)


def still(buf):
    """devpath's per-still procedure after a reset (which set the lens): 3 feeds, up to 8 while no face; the last FRAME."""
    last, n = None, 0
    while True:
        fr = feed(buf)
        n += 1
        if fr is not None:
            last = fr
        face = last is not None and bool(last.flags & FF_FACE)
        if n >= 3 and (face or n >= 8):
            return last, n


def eye_last():
    s = _S["s"]
    ok, cnt = np.zeros(2, np.uint8), np.zeros(6, np.uint32)
    s.lib.dpvh_eye_last(None, None, ok.ctypes.data_as(C.POINTER(C.c_uint8)), None, cnt.ctypes.data_as(C.POINTER(C.c_uint32)))
    return ok, cnt


def window(canvas, x0, y0):
    """(I420 of the window at canvas (x0, y0), xi, yi, its lens tuple). Lens mode 'shift' (default): the principal point moves
    with the window, so every window is the same camera looking at the same scene with its sensor shifted, and only the
    truncation differs between frames; 'fixed': the centred window's lens for every window, as a fixed device lens (the face
    then sits off-axis without the oblique view a real off-axis face would show)."""
    from tests.we2app_lib import i420_from_rgb
    from tools.gaze_eval import geometry as G
    xi, yi = int(round(x0)), int(round(y0))
    ox, oy = (xi, yi) if _S["lens_mode"] == "shift" else (MX, MY)
    lens = G.mpg_lens(_S["Kcanvas"] - np.array([0, 0, ox, oy], float))
    return i420_from_rgb(np.ascontiguousarray(canvas[yi:yi + H, xi:xi + W])), xi, yi, lens


def record(fr, xi, yi, ref_box_c, ref_iris_c, f_nom, det_before):
    """One row from a FRAME (window at canvas (xi, yi))."""
    L = _S["L"]
    row = dict(f=float(f_nom), wx=xi, wy=yi, face=0, gaze=0, gaze_ran=0, eye_ok_r=0, eye_ok_l=0, net_ok_r=0, net_ok_l=0, clip_cnt=0,
               g_ray=[np.nan] * 3, head=[np.nan] * 9, lid=[np.nan] * 2, lm_box=[np.nan] * 4, face_box=[np.nan] * 4, iod=np.nan,
               presence=np.nan, why=-1, det_ran=0, ray=[np.nan] * 3)
    # nominal (true) geometry of this window: the reference box / iris points in frame coordinates
    rb = ref_box_c - [xi, yi, xi, yi]
    row["true_box"] = [float(v) for v in rb]
    for e, nm in enumerate(("r", "l")):
        p = ref_iris_c[e] - [xi, yi]
        row[f"true_iris_in_{nm}"] = int(((p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)).all())
        row[f"true_iris_any_{nm}"] = int(((p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)).any())
    m = measures([np.nan] * 4, [np.nan] * 4, np.zeros((478, 3)))
    if fr is not None:
        row["det_ran"] = int(bool(fr.flags & L.FF_DET_RAN))
        row["presence"] = float(fr.presence)
    if fr is not None and fr.flags & FF_FACE:
        s = _S["s"]
        lm = s.landmarks().copy()
        ok, cnt = eye_last()
        row.update(face=1, gaze=int(bool(fr.flags & FF_GAZE)), gaze_ran=int(bool(fr.flags & L.FF_GAZE_RAN)),
                   eye_ok_r=int(bool(fr.flags & L.FF_EYE_OK_R)), eye_ok_l=int(bool(fr.flags & L.FF_EYE_OK_L)),
                   net_ok_r=int(ok[0]), net_ok_l=int(ok[1]), clip_cnt=int(cnt[4]), lm_box=list(map(float, fr.lm_box)),
                   face_box=list(map(float, fr.face_box)), iod=float(fr.iod_px), why=int(s.gaze_state()["why"]))
        ray = np.asarray(fr.ray, np.float64)
        row["ray"] = list(map(float, ray))
        # compared in the camera frame (lens 'shift': the same camera for every window) or in the ray frame (lens 'fixed')
        Rn = ray_rot(ray) if _S["lens_mode"] == "fixed" and np.isfinite(ray).all() else np.eye(3)
        if _S["lens_mode"] == "shift" or np.isfinite(ray).all():
            if fr.flags & FF_GAZE:
                row["g_ray"] = list(Rn @ np.asarray(fr.gaze, np.float64))
            if fr.flags & L.FF_HEAD_R:
                row["head"] = list((Rn @ np.asarray(fr.head_R, np.float64).reshape(3, 3)).reshape(-1))
        if fr.flags & L.FF_LID:
            row["lid"] = list(map(float, fr.lid))
        m = measures(fr.lm_box, fr.face_box, lm)
    row.update(m)
    return row


def ref_geometry(fr, xi, yi):
    """The centred frame's lm_box and iris points in canvas pixels."""
    b = np.asarray(fr.lm_box, np.float64) * [W, H, W, H] + [xi, yi, xi, yi]
    lm = _S["s"].landmarks().copy()
    iris = [lm[idx, :2].astype(np.float64) * [W, H] + [xi, yi] for idx in IRIS]
    return b, iris


def window_for(ref_box_c, direction, f):
    """Canvas origin of the window that cuts fraction f of the reference box along the direction's axes; the other axis centred."""
    sx, sy = axis_of(direction)
    bw, bh = ref_box_c[2] - ref_box_c[0], ref_box_c[3] - ref_box_c[1]
    x0, y0 = MX, MY
    if sx < 0:
        x0 = ref_box_c[0] + f * bw
    elif sx > 0:
        x0 = ref_box_c[2] - f * bw - W
    if sy < 0:
        y0 = ref_box_c[1] + f * bh
    elif sy > 0:
        y0 = ref_box_c[3] - f * bh - H
    return float(np.clip(x0, 0, CW - W)), float(np.clip(y0, 0, CH - H))


def run_job(job):
    if not _S:
        _init()
    t0 = time.time()
    _S["lens_mode"] = job.get("lens_mode", "shift")
    face, iod, direction, mode = job["face"], job["iod"], job["dir"], job["mode"]
    canvas, sim, _S["Kcanvas"] = canvas_of(face, iod)
    buf, xi, yi, lens = window(canvas, MX, MY)
    reset(lens)
    fr, n = still(buf)
    base = dict(face_id=face["id"], set=face["set"], subject=face["subject"], iod_target=iod, dir=direction, mode=mode,
                lens_mode=_S["lens_mode"])
    if fr is None or not fr.flags & FF_FACE:
        return dict(base, ok=0, rows=[], seconds=time.time() - t0)
    ref_box_c, ref_iris_c = ref_geometry(fr, xi, yi)
    centre = record(fr, xi, yi, ref_box_c, ref_iris_c, np.nan, 0)
    rows = []
    if mode == "track":
        fs = f_schedule()
        tx, ty = window_for(ref_box_c, direction, fs[0])
        steps = int(math.ceil(max(abs(tx - MX), abs(ty - MY)) / 10.0))
        for k in range(1, steps):                       # approach at <= 10 px per frame (not recorded)
            buf, xi, yi, lens = window(canvas, MX + (tx - MX) * k / steps, MY + (ty - MY) * k / steps)
            feed(buf, lens)
        for f in fs:
            buf, xi, yi, lens = window(canvas, *window_for(ref_box_c, direction, f))
            rows.append(record(feed(buf, lens), xi, yi, ref_box_c, ref_iris_c, f, 0))
    else:
        for f in (COLD_REF_F,) + F_REPORT:
            buf, xi, yi, lens = window(canvas, *window_for(ref_box_c, direction, f))
            reset(lens)
            fr, n = still(buf)
            r = record(fr, xi, yi, ref_box_c, ref_iris_c, f, 0)
            r["feeds"] = n
            rows.append(r)
    return dict(base, ok=1, centre=centre, ref_box_px=[float(v) for v in ref_box_c - [MX, MY, MX, MY]], rows=rows,
                seconds=time.time() - t0)


# ------------------------------------------------------------------------------------------------ errors
def ang(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def rot_ang(Ra, Rb):
    Ra, Rb = np.asarray(Ra, np.float64).reshape(3, 3), np.asarray(Rb, np.float64).reshape(3, 3)
    if not (np.isfinite(Ra).all() and np.isfinite(Rb).all()):
        return np.nan
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra @ Rb.T) - 1) / 2))))


def mean_rot(Rs):
    M = np.mean([np.asarray(R).reshape(3, 3) for R in Rs], 0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def unit_median(vs):
    v = np.median(np.asarray(vs, np.float64), 0)
    return v / np.linalg.norm(v)


def flatten(results, faces_by_id):
    """Per-frame table with errors against each job's reference."""
    cols = {}

    def put(k, v):
        cols.setdefault(k, []).append(v)
    for res in results:
        if not res["ok"]:
            continue
        rows = res["rows"]
        if res["mode"] == "track":
            refs = [r for r in rows if REF_LO - 1e-9 <= r["f"] <= REF_HI + 1e-9 and r["face"]]
        else:
            refs = [r for r in rows if abs(r["f"] - COLD_REF_F) < 1e-9 and r["face"]]
        g = [r["g_ray"] for r in refs if np.isfinite(r["g_ray"]).all()]
        hd = [r["head"] for r in refs if np.isfinite(r["head"]).all()]
        ld = [r["lid"] for r in refs if np.isfinite(r["lid"]).all()]
        g_ref = unit_median(g) if g else np.full(3, np.nan)
        h_ref = mean_rot(hd) if hd else np.full((3, 3), np.nan)
        l_ref = np.median(np.asarray(ld), 0) if ld else np.full(2, np.nan)
        c = res["centre"]
        # ground truth: the label is a camera-frame vector, unchanged by the similarity; lens 'shift' compares in the camera
        # frame directly, lens 'fixed' in the centred frame's ray frame (its lens is the render's physical K')
        gt = np.asarray(faces_by_id[res["face_id"]]["label"], np.float64)
        if res.get("lens_mode") == "fixed":
            gt = ray_rot(c["ray"]) @ gt if np.isfinite(c["ray"]).all() else np.full(3, np.nan)
        jit_ok = res["mode"] == "track"
        for r in rows:
            put("face_id", res["face_id"]); put("set", res["set"]); put("iod_target", res["iod_target"]); put("dir", res["dir"])
            put("mode", res["mode"])
            for k in ("f", "face", "gaze", "gaze_ran", "eye_ok_r", "eye_ok_l", "net_ok_r", "net_ok_l", "clip_cnt", "iod", "presence",
                      "why", "det_ran", "ovh", "ovh_l", "ovh_r", "ovh_t", "ovh_b", "area_out", "fb_ovh", "pts_out", "mesh_out",
                      "iris_out_r", "iris_out_l", "eye_out_r", "eye_out_l", "true_iris_in_r", "true_iris_in_l", "true_iris_any_r",
                      "true_iris_any_l"):
                put(k, r[k])
            put("lm_box", r["lm_box"]); put("true_box", r["true_box"])
            put("err_gaze", ang(r["g_ray"], g_ref))
            put("err_gaze_centre", ang(r["g_ray"], c["g_ray"]))
            put("err_gt", ang(r["g_ray"], gt))
            put("err_head", rot_ang(r["head"], h_ref))
            dl = np.abs(np.asarray(r["lid"], np.float64) - l_ref)
            put("err_lid", float(np.max(dl)) if np.isfinite(dl).all() else np.nan)
            put("err_lid_rel", float(np.max(dl / l_ref)) if np.isfinite(dl).all() else np.nan)
            put("in_ref", int(jit_ok and REF_LO - 1e-9 <= r["f"] <= REF_HI + 1e-9))
        res["gt_err_centre"] = ang(c["g_ray"], gt)
    out = {}
    for k, v in cols.items():
        if k in ("set", "dir", "mode"):
            out[k] = np.array(v)
        else:
            out[k] = np.asarray(v, np.float64)
    return out


# ------------------------------------------------------------------------------------------------ analysis
def q(x, p):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else None


def rate(x):
    x = np.asarray(x, np.float64)
    return float(np.mean(x)) if x.size else None


def summarise(T, sel, keys=("err_gaze", "err_head", "err_lid", "err_lid_rel", "err_gt")):
    s = dict(n=int(sel.sum()), face=rate(T["face"][sel]), gaze_valid=rate(T["gaze"][sel]),
             eye_ok_both=rate((T["eye_ok_r"][sel] > 0) & (T["eye_ok_l"][sel] > 0)),
             net_ok_both=rate((T["net_ok_r"][sel] > 0) & (T["net_ok_l"][sel] > 0)),
             true_iris_both_in=rate((T["true_iris_in_r"][sel] > 0) & (T["true_iris_in_l"][sel] > 0)),
             true_iris_none_in=rate((T["true_iris_any_r"][sel] == 0) & (T["true_iris_any_l"][sel] == 0)))
    fs = sel & (T["face"] > 0)
    for k in keys:
        s[k] = dict(p50=q(T[k][fs], 50), p90=q(T[k][fs], 90), max=q(T[k][fs], 100))
    for k in ("ovh", "area_out", "pts_out", "fb_ovh"):
        s["own_" + k] = dict(p10=q(T[k][fs], 10), p50=q(T[k][fs], 50), p90=q(T[k][fs], 90))
    return s


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    m = np.isfinite(score)
    score, label = score[m], label[m]
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return None
    ra = np.argsort(np.argsort(a[m]))
    rb = np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


def bins_table(T, sel, mkey, edges, ekey):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = sel & (T[mkey] > lo) & (T[mkey] <= hi)
        rows.append(dict(lo=float(lo), hi=float(hi), n=int(b.sum()), p50=q(T[ekey][b], 50), p90=q(T[ekey][b], 90)))
    return rows


def cutoff_from_bins(rows, bound, min_n=8):
    """The largest upper edge such that every populated bin up to it has p90 <= bound."""
    best = None
    for r in rows:
        if r["n"] < min_n:
            continue
        if r["p90"] is None or r["p90"] > bound:
            break
        best = r["hi"]
    return best


def analyse(T, results):
    A = {}
    trk = (T["mode"] == "track")
    main = T["iod_target"] == IOD_MAIN
    # ---- baseline noise: tracking, main size, frames in the reference window
    ref = trk & main & (T["in_ref"] > 0) & (T["face"] > 0)
    A["baseline"] = dict(
        about="tracking sweeps at the main face size, frames with the face fully inside near the edge (f in [-0.15, -0.05]), "
              "against their sweep's reference (median): the pipeline's own frame-to-frame noise as the face drifts 1.5 px/frame",
        n=int(ref.sum()), gaze=dict(p50=q(T["err_gaze"][ref], 50), p90=q(T["err_gaze"][ref], 90), p95=q(T["err_gaze"][ref], 95)),
        head=dict(p50=q(T["err_head"][ref], 50), p90=q(T["err_head"][ref], 90)),
        lid=dict(p50=q(T["err_lid"][ref], 50), p90=q(T["err_lid"][ref], 90)),
        lid_rel=dict(p50=q(T["err_lid_rel"][ref], 50), p90=q(T["err_lid_rel"][ref], 90)),
        own_ovh=dict(p50=q(T["ovh"][ref], 50), p99=q(T["ovh"][ref], 99), max=q(T["ovh"][ref], 100)),
        centre_vs_ref_gaze=dict(p50=q(T["err_gaze_centre"][ref], 50), p90=q(T["err_gaze_centre"][ref], 90)))
    gt_c = [r["gt_err_centre"] for r in results if r.get("ok") and r["mode"] == "track" and r["iod_target"] == IOD_MAIN]
    A["baseline"]["gt_err_centred"] = dict(p50=q(gt_c, 50), p90=q(gt_c, 90))
    bj = A["baseline"]
    bounds = dict(gaze=bj["gaze"]["p90"] + GAZE_ALLOW, head=bj["head"]["p90"] + HEAD_ALLOW, lid=bj["lid"]["p90"] + LID_ALLOW)
    A["bounds"] = dict(bounds, rule=f"accurate = p90 error against the unclipped reference <= the baseline p90 + an allowance "
                                    f"({GAZE_ALLOW} deg gaze, {HEAD_ALLOW} deg head, {LID_ALLOW} EAR lids)")
    A["baseline"]["per_set_gaze_p90"] = {sn: q(T["err_gaze"][ref & (T["set"] == sn)], 90) for sn in FACES}
    # ---- landmark-noise tolerance at the edge: own measure on frames whose face is truly inside (f in (-0.05, 0])
    near = trk & main & (T["face"] > 0) & (T["f"] > -0.05 + 1e-9) & (T["f"] <= 1e-9)
    inside = trk & main & (T["face"] > 0) & (T["f"] <= 1e-9)
    # ---- frame-to-frame noise of the own overhang while the face slides (for hysteresis): per tracking sweep (main size, sides),
    # frames with f in [0, 0.30]: the change of (ovh - f) from one frame to the next, and the spread of (ovh - f) about its median
    dif, dev = [], []
    for fid in np.unique(T["face_id"]):
        for d in SIDES:
            m = trk & main & (T["face_id"] == fid) & (T["dir"] == d) & (T["face"] > 0) & (T["f"] >= -1e-9) & (T["f"] <= 0.30 + 1e-9)
            r = T["ovh"][m] - T["f"][m]
            if r.size >= 5:
                dif += list(np.abs(np.diff(r)))
                dev += list(np.abs(r - np.median(r)))
    A["ovh_noise"] = dict(step_abs_p50=q(dif, 50), step_abs_p90=q(dif, 90), step_abs_p99=q(dif, 99), dev_abs_p90=q(dev, 90))
    A["edge_tolerance"] = dict(n=int(near.sum()), ovh_p50=q(T["ovh"][near], 50), ovh_p95=q(T["ovh"][near], 95),
                               ovh_p99=q(T["ovh"][near], 99), ovh_max=q(T["ovh"][near], 100),
                               ovh_max_all_inside=q(T["ovh"][inside], 100), ovh_p99_all_inside=q(T["ovh"][inside], 99),
                               pts_out_max_inside=q(T["pts_out"][inside], 100))
    # ---- per nominal f cut-offs and detection loss, per direction
    per_dir = {}
    for d in DIRS:
        sd = trk & main & (T["dir"] == d)
        cut = {}
        for ek, bk in (("err_gaze", "gaze"), ("err_head", "head"), ("err_lid", "lid")):
            best = None
            for f in F_REPORT:
                b = sd & (np.abs(T["f"] - f) < 1e-6) & (T["face"] > 0)
                p90 = q(T[ek][b], 90)
                if p90 is None or p90 > bounds[bk] or rate(T["face"][sd & (np.abs(T["f"] - f) < 1e-6)]) < 0.9:
                    break
                best = f
            cut[bk] = best
        if not sd.any():
            continue
        fl = [f for f in f_schedule() if f >= 0 and (rate(T["face"][sd & (np.abs(T["f"] - f) < 1e-6)]) or 0) < 0.5]
        gv = [f for f in f_schedule() if f >= 0 and (rate(T["gaze"][sd & (np.abs(T["f"] - f) < 1e-6)]) or 0) < 0.5]
        per_dir[d] = dict(nominal_cutoff=cut, face_lost_half=fl[0] if fl else None, gaze_invalid_half=gv[0] if gv else None)
        sc = (T["mode"] == "cold") & main & (T["dir"] == d)
        if sc.any():
            fl = [f for f in F_REPORT if (rate(T["face"][sc & (np.abs(T["f"] - f) < 1e-6)]) or 0) < 0.5]
            per_dir[d]["cold_face_lost_half"] = fl[0] if fl else None
    A["per_direction_nominal"] = per_dir
    # ---- which measure predicts the error (tracking, main size, face found, f >= -0.15)
    sel = trk & main & (T["face"] > 0)
    big = T["err_gaze"] > bounds["gaze"]
    T["iris_out_any"] = ((T["iris_out_r"] > 0) | (T["iris_out_l"] > 0)).astype(float)
    T["iris_out_sum"] = T["iris_out_r"] + T["iris_out_l"]
    comp = {}
    for mk in ("ovh", "area_out", "fb_ovh", "pts_out", "mesh_out", "iris_out_sum"):
        comp[mk] = dict(spearman_gaze=spearman(T[mk][sel], T["err_gaze"][sel]), auc_gaze=auc(T[mk][sel], big[sel]),
                        auc_head=auc(T[mk][sel], (T["err_head"] > bounds["head"])[sel]),
                        auc_lid=auc(T[mk][sel], (T["err_lid"] > bounds["lid"])[sel]))
    comp["nominal_f"] = dict(spearman_gaze=spearman(T["f"][sel], T["err_gaze"][sel]), auc_gaze=auc(T["f"][sel], big[sel]))
    A["measure_comparison"] = comp
    # ---- cut-offs in the chosen measure (ovh: the largest per-side overhang of the frame's own lm_box, in box sizes), per group
    # of nominal directions. Bound per group and output: max(global baseline p90, the group's own unclipped p90 (ovh <= 0)) + the
    # allowance, so noise a direction's sweeps show before any clipping is not counted as clipping damage; the cut-off is the
    # upper edge of the last bin, from 0 up, whose p90 stays within the bound.
    edges = np.array([-1.0, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 2.0])
    allow = dict(gaze=GAZE_ALLOW, head=HEAD_ALLOW, lid=LID_ALLOW)
    base_p90 = dict(gaze=bj["gaze"]["p90"], head=bj["head"]["p90"], lid=bj["lid"]["p90"])
    ekeys = (("err_gaze", "gaze"), ("err_head", "head"), ("err_lid", "lid"))

    def group_cuts(gsel):
        tabs = {ek: bins_table(T, gsel, "ovh", edges, ek) for ek, _ in ekeys}
        out = dict(bins=tabs)
        for ek, bk in ekeys:
            own = q(T[ek][gsel & (T["ovh"] <= 0)], 90)
            bd = max(base_p90[bk], own if own is not None else 0.0) + allow[bk]
            out[f"bound_{bk}"] = bd
            out[f"cut_{bk}"] = cutoff_from_bins(tabs[ek], bd)
        return out
    gdefs = {"sides_lr": ["left", "right"], "top": ["top"], "bottom": ["bottom"], "corners": list(CORNERS)}
    mc = {g: group_cuts(sel & np.isin(T["dir"], dl)) for g, dl in gdefs.items()}
    A["ovh_cutoffs"] = mc
    # ---- the per-side rule: each side's own overhang against its side's cut-off (left / right share one)
    rule = {k: dict(lr=mc["sides_lr"][f"cut_{k}"], top=mc["top"][f"cut_{k}"], bottom=mc["bottom"][f"cut_{k}"]) for k in allow}
    A["per_side_cutoffs"] = rule

    def beyond(k):
        r = rule[k]
        return (T["ovh_l"] > r["lr"]) | (T["ovh_r"] > r["lr"]) | (T["ovh_t"] > r["top"]) | (T["ovh_b"] > r["bottom"])
    chk = {}
    for ek, bk in ekeys:
        bad = beyond(bk)
        rows = {}
        for d in DIRS:
            sd = sel & (T["dir"] == d)
            acc_clip = sd & ~bad & (T["ovh"] > 0)
            rej = sd & bad
            bd = mc["corners" if d in CORNERS else ("sides_lr" if d in ("left", "right") else d)][f"bound_{bk}"]
            rows[d] = dict(accepted_clipped_n=int(acc_clip.sum()), accepted_clipped_p50=q(T[ek][acc_clip], 50),
                           accepted_clipped_p90=q(T[ek][acc_clip], 90),
                           accepted_over_bound=rate(T[ek][acc_clip] > bd) if acc_clip.any() else None,
                           rejected_n=int(rej.sum()), rejected_p50=q(T[ek][rej], 50),
                           first_nominal_f_rejected_half=next((f for f in F_REPORT
                                                               if (rate(bad[sd & (np.abs(T["f"] - f) < 1e-6)].astype(float)) or 0) >= 0.5),
                                                              None))
        chk[bk] = rows
    A["per_side_rule_check"] = chk
    # ---- red level: where the detector alone (cold) finds the face on half the frames, in the own overhang of that side
    red = {}
    for d in SIDES:
        sc = (T["mode"] == "cold") & main & (T["dir"] == d)
        fr = [(f, rate(T["face"][sc & (np.abs(T["f"] - f) < 1e-6)]) or 0.0,
               q(T[{"left": "ovh_l", "right": "ovh_r", "top": "ovh_t", "bottom": "ovh_b"}[d]][sc & (np.abs(T["f"] - f) < 1e-6)
                                                                                             & (T["face"] > 0)], 50)) for f in F_REPORT]
        f50 = own50 = None
        for (f0, r0, o0), (f1, r1, o1) in zip(fr[:-1], fr[1:]):
            if r0 >= 0.5 > r1:
                t = (r0 - 0.5) / (r0 - r1)
                f50 = f0 + t * (f1 - f0)
                own50 = o0 + t * ((o1 if o1 is not None else o0) - o0) if o0 is not None else None
                break
        red[d] = dict(cold_face_half_nominal_f=f50, cold_face_half_own_ovh=own50)
    A["cold_detection_half"] = red
    # ---- face size: the same per-group gaze cut-offs at IOD 40 and 90 px, against the main size on the same faces
    sz = {}
    sub_ids = np.unique(T["face_id"][trk & (T["iod_target"] == IOD_SMALL)])
    for iod in (IOD_SMALL, IOD_MAIN, IOD_LARGE):
        ssel = trk & (T["iod_target"] == iod) & (T["face"] > 0) & np.isin(T["face_id"], sub_ids)
        d = {}
        for g in ("sides_lr", "top", "bottom"):
            gc = group_cuts(ssel & np.isin(T["dir"], gdefs[g]))
            d[g] = {k: gc[k] for k in ("cut_gaze", "cut_head", "cut_lid", "bound_gaze")}
        ref_s = trk & (T["iod_target"] == iod) & (T["in_ref"] > 0) & (T["face"] > 0) & np.isin(T["face_id"], sub_ids)
        d["baseline_gaze_p90"] = q(T["err_gaze"][ref_s], 90)
        d["iod_px_median"] = q(T["iod"][ssel & (T["f"] <= 0)], 50)
        sm = trk & (T["iod_target"] == iod) & np.isin(T["face_id"], sub_ids)
        d["face_lost_half_nominal"] = {dd: next((f for f in f_schedule() if f >= 0 and (rate(T["face"][sm & (T["dir"] == dd) &
                                                (np.abs(T["f"] - f) < 1e-6)]) or 0) < 0.5), None) for dd in SIDES}
        sz[f"iod{int(iod)}"] = d
    A["face_size_check"] = dict(faces=[int(v) for v in sub_ids], **sz)
    nb = {}
    for iod in (IOD_SMALL, IOD_MAIN, IOD_LARGE):
        for g in ("sides_lr", "top", "bottom"):
            m = trk & (T["iod_target"] == iod) & np.isin(T["face_id"], sub_ids) & np.isin(T["dir"], gdefs[g]) & (T["face"] > 0)
            nb[f"iod{int(iod)}/{g}"] = {f"{f:.2f}": [q(T["err_gaze"][m & (np.abs(T["f"] - f) < 1e-6)], 50),
                                                    q(T["err_gaze"][m & (np.abs(T["f"] - f) < 1e-6)], 90)]
                                       for f in F_REPORT[:12]}
    A["face_size_check"]["nominal_gaze_p50_p90"] = nb
    # ---- mesh collapse: a mesh that pulls itself inside the frame hides its clip from the overhang. Its box then shrinks against
    # the face's unclipped box (here the centred frame's box; on the device the box size held from the last unclipped frames)
    lb, tbx = T["lm_box"], T["true_box"]
    size = np.sqrt((lb[:, 2] - lb[:, 0]) * W * (lb[:, 3] - lb[:, 1]) * H / ((tbx[:, 2] - tbx[:, 0]) * (tbx[:, 3] - tbx[:, 1])))
    T["size_ratio"] = size
    tb_in = (T["true_iris_in_r"] > 0) & (T["true_iris_in_l"] > 0)
    acc = sel & ~beyond("gaze")
    sh = {}
    for thr in (0.80, 0.85, 0.90):
        fl = acc & (size < thr)
        sh[f"{thr:.2f}"] = dict(flagged=int(fl.sum()), of_accepted=int(acc.sum()), err_gaze_p50_flagged=q(T["err_gaze"][fl], 50),
                                err_gaze_p90_unflagged=q(T["err_gaze"][acc & ~fl], 90),
                                unclipped_flag_rate=rate((size < thr)[sel & (T["f"] <= 0)].astype(float)),
                                iris_cut_within_rule_caught=rate((size < thr)[acc & ~tb_in].astype(float)))
    A["shrink_check"] = dict(size_ratio_unclipped_p1=q(size[sel & (T["f"] <= 0)], 1), thresholds=sh)
    # ---- nominal f against the own measure (does the frame see its clip?)
    nm = {}
    for d in DIRS:
        sd = sel & (T["dir"] == d)
        nm[d] = [dict(f=f, own_ovh_p50=q(T["ovh"][sd & (np.abs(T["f"] - f) < 1e-6)], 50),
                      own_ovh_p10=q(T["ovh"][sd & (np.abs(T["f"] - f) < 1e-6)], 10)) for f in F_REPORT]
    A["nominal_vs_own"] = nm
    # ---- iris rule: frames with the face found, by true iris visibility
    ir = {}
    tb = (T["true_iris_in_r"] > 0) & (T["true_iris_in_l"] > 0)
    t1 = ((T["true_iris_in_r"] > 0) ^ (T["true_iris_in_l"] > 0))
    t0 = (T["true_iris_any_r"] == 0) & (T["true_iris_any_l"] == 0)
    for nmk, m in (("both_in", tb), ("one_cut", t1), ("none_visible", t0)):
        b = sel & m & (T["f"] >= 0)
        ir[nmk] = dict(n=int(b.sum()), gaze_valid=rate(T["gaze"][b]), err_gaze_p50=q(T["err_gaze"][b], 50),
                       err_gaze_p90=q(T["err_gaze"][b], 90), err_head_p90=q(T["err_head"][b], 90), err_lid_p90=q(T["err_lid"][b], 90),
                       own_ovh_p10=q(T["ovh"][b], 10), own_ovh_p50=q(T["ovh"][b], 50))
    # both irises inside but beyond the per-side gaze rule: is an iris rule alone enough?
    b = sel & tb & beyond("gaze")
    ir["both_in_beyond_rule"] = dict(n=int(b.sum()), err_gaze_p50=q(T["err_gaze"][b], 50), err_gaze_p90=q(T["err_gaze"][b], 90))
    # an iris cut but within the per-side rule (would the iris rule ever fire first?)
    b = sel & ~tb & ~beyond("gaze")
    ir["iris_cut_within_rule"] = dict(n=int(b.sum()), err_gaze_p90=q(T["err_gaze"][b], 90))
    own1 = sel & (T["iris_out_any"] > 0)
    ir["own_iris_point_out"] = dict(n=int(own1.sum()), err_gaze_p50=q(T["err_gaze"][own1], 50), err_gaze_p90=q(T["err_gaze"][own1], 90),
                                    own_ovh_p10=q(T["ovh"][own1], 10))
    A["iris"] = ir
    return A


def summaries(T):
    S = {}
    for mode in ("track", "cold"):
        for iod in (IOD_MAIN, IOD_SMALL, IOD_LARGE):
            for d in DIRS:
                base = (T["mode"] == mode) & (T["iod_target"] == iod) & (T["dir"] == d)
                if not base.any():
                    continue
                key = f"{mode}/iod{int(iod)}/{d}"
                S[key] = {f"{f:.2f}": summarise(T, base & (np.abs(T["f"] - f) < 1e-6)) for f in F_REPORT}
    return S


# ------------------------------------------------------------------------------------------------ measure timing (C)
TIMING_C = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
/* XIAO side: the largest per-side overhang of the FRAME's lm_box (normalised x0 y0 x1 y1), in box widths / heights. */
static float clip_ovh(const float b[4])
{
    const float w = b[2] - b[0], h = b[3] - b[1];
    if (!(w > 0.0f && h > 0.0f)) return NAN;
    float m = -b[0] / w, t;
    t = (b[2] - 1.0f) / w; if (t > m) m = t;
    t = -b[1] / h;         if (t > m) m = t;
    t = (b[3] - 1.0f) / h; if (t > m) m = t;
    return m;
}
/* WE2 side: the same from the 478 merged landmarks (normalised x, y, z) before gaze_runner_run, plus the iris points outside. */
static float clip_ovh_lm(const float *lm, int n, int *iris_out)
{
    float x0 = lm[0], x1 = lm[0], y0 = lm[1], y1 = lm[1];
    int k = 0;
    for (int i = 1; i < n; ++i) {
        const float x = lm[3 * i], y = lm[3 * i + 1];
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        if (i >= 468 && (x < 0.0f || x >= 1.0f || y < 0.0f || y >= 1.0f)) ++k;
    }
    *iris_out = k;
    const float b[4] = {x0, y0, x1, y1};
    return clip_ovh(b);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(void)
{
    enum { NB = 4096, N = 2000000, NL = 20000 };
    static float boxes[NB][4];
    static float lm[478 * 3];
    srand(1);
    for (int i = 0; i < NB; ++i) {
        float x0 = (rand() % 1000) / 1000.0f - 0.2f, y0 = (rand() % 1000) / 1000.0f - 0.2f;
        boxes[i][0] = x0; boxes[i][1] = y0; boxes[i][2] = x0 + 0.25f; boxes[i][3] = y0 + 0.35f;
    }
    for (int i = 0; i < 478 * 3; ++i) lm[i] = (rand() % 1000) / 1000.0f * 1.1f - 0.05f;
    volatile float sink = 0.0f;
    double t0 = now();
    for (int i = 0; i < N; ++i) sink += clip_ovh(boxes[i & (NB - 1)]);
    double t1 = now();
    int io = 0;
    for (int i = 0; i < NL; ++i) { lm[3 * (i % 478)] += 1e-7f; sink += clip_ovh_lm(lm, 478, &io); }
    double t2 = now();
    printf("{\"box_ns\": %.2f, \"lm478_ns\": %.1f}\n", (t1 - t0) / N * 1e9, (t2 - t1) / NL * 1e9);
    return (int)(sink * 0.0f);
}
"""


def time_measure():
    with tempfile.TemporaryDirectory() as td:
        src, exe = Path(td) / "t.c", Path(td) / "t"
        src.write_text(TIMING_C)
        subprocess.run(["gcc", "-O2", "-std=c99", "-D_POSIX_C_SOURCE=199309L", "-o", str(exe), str(src), "-lm"], check=True)
        return json.loads(subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout)


# ------------------------------------------------------------------------------------------------ main
def jobs_for(faces, quick, lens_mode="shift"):
    jobs = []
    for f in faces:
        for d in (SIDES if quick else DIRS):
            jobs.append(dict(face=f, iod=IOD_MAIN, dir=d, mode="track"))
    for f in faces:
        for d in (("left", "top") if quick else SIDES):
            jobs.append(dict(face=f, iod=IOD_MAIN, dir=d, mode="cold"))
    if not quick:
        sub = faces[::4][:10]
        for iod in (IOD_SMALL, IOD_LARGE):
            for f in sub:
                for d in SIDES:
                    jobs.append(dict(face=f, iod=iod, dir=d, mode="track"))
    for j in jobs:
        j["lens_mode"] = lens_mode
    return jobs


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="4 faces, 4 sides tracking, 2 sides cold (smoke test)")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--raw", type=Path, default=None, help="per-frame rows (.json.gz-like npz), default a temp dir")
    ap.add_argument("--from-raw", type=Path, default=None, help="skip the runs, analyse this raw file")
    ap.add_argument("--fixed-lens", action="store_true", help="keep the centred window's lens for every window (side check)")
    a = ap.parse_args()
    out = a.out or (WT / "tools/we2/results" / ("clip_bench_quick.json" if a.quick else "clip_bench.json"))
    t0 = time.time()
    import pickle
    if a.from_raw:
        with open(a.from_raw, "rb") as fh:
            blob = pickle.load(fh)
        faces, results = blob["faces"], blob["results"]
    else:
        faces = select_faces(a.quick)
        jobs = jobs_for(faces, a.quick, "fixed" if a.fixed_lens else "shift")
        print(f"{len(faces)} faces, {len(jobs)} jobs, {a.procs} processes", flush=True)
        results = []
        with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn"), initializer=_init) as ex:
            for k, r in enumerate(ex.map(run_job, jobs, chunksize=1)):
                results.append(r)
                if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                    print(f"  {k + 1}/{len(jobs)} jobs, {time.time() - t0:.0f} s", flush=True)
        raw = a.raw or Path(tempfile.gettempdir()) / ("clip_bench_raw_quick.pkl" if a.quick else "clip_bench_raw.pkl")
        raw.parent.mkdir(parents=True, exist_ok=True)
        with open(raw, "wb") as fh:
            pickle.dump(dict(faces=faces, results=results), fh)
        print(f"raw rows -> {raw}")
    by_id = {f["id"]: f for f in faces}
    T = flatten(results, by_id)
    A = analyse(T, results)
    timing = time_measure()
    face_list = [dict(id=f["id"], set=f["set"], subject=f["subject"], row=f["row"], src=f["src"], label_yaw_pitch=f["label_yp"])
                 for f in faces]
    rep = dict(about=__doc__.split("\n\n")[0], pipeline=dict(lib=str(lib_path().relative_to(WT)), lib_sha256=LIB_SHA, switches=PRE,
                                                             models=F4, dt_ms=DT_MS),
               sizes=dict(main=IOD_MAIN, small=IOD_SMALL, large=IOD_LARGE), faces=face_list,
               n_jobs=len(results), n_ok=int(sum(r.get("ok", 0) for r in results)),
               failed=[dict(face_id=r["face_id"], dir=r["dir"], mode=r["mode"], iod=r["iod_target"]) for r in results if not r.get("ok")],
               analysis=A, measure_timing_host=timing, summary=summaries(T), seconds=round(time.time() - t0, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(to_jsonable(rep), indent=1) + "\n")
    print(json.dumps(to_jsonable(dict(baseline=A["baseline"], bounds=A["bounds"], edge=A["edge_tolerance"],
                                      per_dir=A["per_direction_nominal"], comp=A["measure_comparison"], ovh_noise=A["ovh_noise"],
                                      ovh_cut={k: {kk: vv for kk, vv in v.items() if kk != "bins"} for k, v in A["ovh_cutoffs"].items()},
                                      rule=A["per_side_cutoffs"], rule_check=A["per_side_rule_check"], red=A["cold_detection_half"],
                                      size=A["face_size_check"], shrink=A["shrink_check"],
                                      iris=A["iris"], timing=timing)), indent=1))
    print(f"-> {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
