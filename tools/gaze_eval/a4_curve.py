"""Addendum 4, D1 / D2: gaze error against face size (IOD px) for E1 on the host device path, with the camera model, the float
FaceLandmarker at the same scale and the full-resolution float landmarks, and the simulator check on MPIIFaceGaze.

Rows (no sealed subject anywhere; protocol.json lists):
  ctrl  validation subjects of LBW (10 16 24 26; 250 rows each), MPIIFaceGaze (p10 p13; 500), SJTUgaze (p05 p13; 500), Columbia
        (0011 0012; all 105): one seeded sample per subject (default_rng([SEED, crc32(set), crc32(subject)]) over rows with float
        landmarks), rendered at protocol scale ('proto', PROTOCOL 4) and at IOD 120 / 90 / 60 / 45 / 32 px (devpath.iod_similarity:
        outer-corner span, face centre on the principal point). A row enters a scale only if its native outer-corner IOD (float
        landmarks, undistorted) is at least the target: no upsampling (cells a set cannot supply stay empty).
  v1    every non-sealed MPIIFaceGaze subject (train_pool, 10): device IOD at protocol scale = native x DEV_F / f; the subject's far
        third (<= 33.3 percentile) and near third (>= 66.7) sampled (200 each); 'v1proto' = both at protocol scale (real near, real
        far), 'v1nf' = the near rows re-rendered at the median device IOD of the subject's far rows (the simulator's far).
Every cell in three camera arms (a4_camera: ideal / sensor / noise), noise seeded per row ([SEED, crc32(set|subject|mode), row]).

Lines per row (heads held out: each subject scored by the CV fold that holds it out, D.fold_table; V9_R192 'cv<k>' of
W_ridge_v9r192.npz + bins_gate 'cv<k>' of build_models/gaze/a4/bins_gate_folds.pt (a4_folds), gz 3 combine = E1 by fold):
  c   device path: the pinned F4 E1 host twin (sealed_e1.pinned, lib a2d6b1a4) with the product switches, devpath PROTOCOL 4 stills;
      G5 host chain on the cached lm / lm_mesh / FRAME head and ray (as sealed_e1.heads_device). Also E1 ship fit ('all' +
      chead_bins_gate.npz: fitted on these subjects at protocol scale) and the two heads alone.
  a   float FaceLandmarker (mediapipe 1.2.2, face_landmarker.task, IMAGE mode, as cli._mp_init) on the SAME rendered frame; G5 float
      chain (g5_engine._frame_inputs: features in both slots, MediaPipe face matrix head) with the device K of the render.
  b   the record's full-resolution float landmarks mapped into the device frame (geometry.device_landmarks) and the record's face
      matrix; same float chain and K: the heads with no resolution loss (only bins_gate's log-px input sees the scale).

Stages:
  cache [--measure] [--procs 12] [--only v1|ctrl]   (.venv-models)  device path -> build_models/gaze/a4/dev/<arm>/<mode>/<set>/<subject>.npz
  float [--measure] [--procs 12]                    (.venv)         line a -> build_models/gaze/a4/float/<arm>/<mode>/<set>/<subject>.npz
  score [--procs 8]                                 (.venv)         -> tools/models/gaze/results/a4/a4_curve.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol

WT = Path(__file__).resolve().parents[2]
ROOT = WT / "build_models/gaze/a4"
RES = WT / "tools/models/gaze/results/a4"
OUT = RES / "a4_curve.json"
FOLDS_PT = ROOT / "bins_gate_folds.pt"
SEED = 20261206
SCALES = (120, 90, 60, 45, 32)
CTRL = {"lbw": 250, "mpiifacegaze": 500, "sjtugaze": 500, "columbia": 0}
ALL = {"lbw": 150, "mpiifacegaze": 300, "sjtugaze": 300, "columbia": 0}   # group 'all': every other subject with a CV fold
ALL_ARMS = ("ideal", "noise")
V1_SET, V1_N = "mpiifacegaze", 200
ARMS = ("ideal", "sensor", "noise")
IOD_BINS = (0.0, 38.5, 52.5, 75.0, 105.0, 135.0, 1e9)          # around 32 / 45 / 60 / 90 / 120 / 150 px
IOD_BIN_NAMES = ("<38.5", "38.5-52.5", "52.5-75", "75-105", "105-135", ">135")
EYE_GROUPS = {"iris_x": (slice(0, 1), 0), "iris_y": (slice(1, 2), 1), "upper_lid": (slice(4, 9), 1), "lower_lid": (slice(9, 14), 1)}


def cell_path(kind, arm, mode, s, u):
    return ROOT / kind / arm / str(mode) / s / f"{u}.npz"


def _seed(s, u, mode, row):
    return (SEED, zlib.crc32(f"{s}|{u}|{mode}".encode()), int(row))


def native_iod(d):
    n = len(d["subject"])
    out = np.full(n, np.nan)
    for i in range(n):
        lm = d["lm"][i]
        if np.isfinite(lm[:, :2]).all():
            px = G.undistort_px(lm[[33, 263], :2].astype(np.float64) * [float(d["w"][i]), float(d["h"][i])],
                                np.asarray(d["K"][i], np.float64), np.asarray(d["dist"][i], np.float64))
            out[i] = float(np.linalg.norm(px[0] - px[1]))
    return out


def proto_scale(d):
    K = np.asarray(d["K"], np.float64)
    return G.DEV_F / (0.5 * (K[:, 0] + K[:, 1]))


def subject_cells(s, u, group, d, nat):
    """[(mode, rows (indices into d), target iod or None)] for one subject."""
    ok = np.flatnonzero(np.isfinite(nat))
    if group in ("ctrl", "all"):
        rng = np.random.default_rng([SEED, zlib.crc32(s.encode()), zlib.crc32(str(u).encode())])
        n = (CTRL if group == "ctrl" else ALL)[s]
        pick = np.sort(rng.choice(ok, n, replace=False)) if n and len(ok) > n else ok
        cells = [("proto", pick, None)] if group == "ctrl" else []
        for L in SCALES:
            r = pick[nat[pick] >= L]
            if len(r):
                cells.append((L, r, float(L)))
        return cells
    dev = nat * proto_scale(d)
    q1, q2 = np.percentile(dev[ok], [100 / 3, 200 / 3])
    rng = np.random.default_rng([SEED, zlib.crc32(b"v1"), zlib.crc32(str(u).encode())])
    far = ok[dev[ok] <= q1]
    near = ok[dev[ok] >= q2]
    far = np.sort(rng.choice(far, min(V1_N, len(far)), replace=False))
    near = np.sort(rng.choice(near, min(V1_N, len(near)), replace=False))
    tgt = float(np.median(dev[far]))
    return [("v1proto", np.sort(np.concatenate([far, near])), None), ("v1nf", near, tgt)]


def plan(p):
    out = [(V1_SET, u, "v1") for u in p["sets"][V1_SET]["subjects"]["train_pool"]]
    out += [(s, u, "ctrl") for s in CTRL for u in p["sets"][s]["subjects"]["validation"]]
    from tools.gaze_eval.arms import data as AD
    ft = AD.fold_table(p)
    out += [(s, u, "all") for s in ALL for u in sorted(ft[s]) if ft[s][u] >= 0 and u not in p["sets"][s]["subjects"]["validation"]]
    for s, u, _ in out:
        if u in p["sets"][s]["subjects"]["sealed"]:
            raise SystemExit(f"sealed subject {s}:{u} in the plan")
    return out


_MAT = {}


def record_matrix(s, row_index):
    from tools.gaze_eval.arms import data as AD
    if s not in _MAT:
        with np.load(AD.RECORDS[s], allow_pickle=False) as z:
            _MAT[s] = z["matrix"].astype(np.float32)
    return _MAT[s][np.asarray(row_index, np.int64)]


# ------------------------------------------------------------------------------------------------ device path
_CTX = {}


def _winit(variant):
    from tools.gaze_eval import a4_camera as C
    from tools.gaze_eval import devpath as D
    D._init(variant)

    def patched(img, K, dist, sim, w=G.DEV_W, h=G.DEV_H):
        return C.frame(img, K, dist, sim, _CTX["arm"], _CTX["seed"], w, h)
    D.G.render = patched


def _wjob(job):
    from tools.gaze_eval import devpath as D
    _CTX.update(arm=job["arm"], seed=job["seed"])
    return D._still(job)


def cache(procs=12, measure=False, only=None, log=print):
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import sealed_e1 as SE
    p = load_protocol()
    variant = dict(SE.variant(True), name="a4")
    todo = [x for x in plan(p) if only is None or x[2] == only]
    if measure:
        todo = todo[:1]
    t_all = time.time()
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=_winit, initargs=(variant,)) as ex:
        for s, u, group in todo:
            d = A.load(s, [u])
            nat = native_iod(d)
            for mode, rows, tgt in subject_cells(s, u, group, d, nat):
                if measure:
                    rows = rows[:48]
                for arm in (ALL_ARMS if group == "all" else ARMS):
                    path = cell_path("dev", arm, mode, s, u)
                    if path.exists() and not measure:
                        continue
                    t0 = time.time()
                    jobs, meta = D.plan_rows(d, rows, iod=tgt)
                    for j, r in zip(jobs, rows):
                        j["arm"], j["seed"] = arm, _seed(s, u, mode, d["row_index"][r])
                    res = list(ex.map(_wjob, jobs, chunksize=4))
                    out = D._stack(res)
                    out.update(subject=d["subject"][rows], camera=d["camera"][rows], row_index=d["row_index"][rows], src=d["src"][rows],
                               label=d["label"][rows], head_R_truth=d["head_R"][rows], K=d["K"][rows], dist=d["dist"][rows],
                               w=d["w"][rows], h=d["h"][rows], lm_rec=d["lm"][rows].astype(np.float32),
                               matrix_rec=record_matrix(s, d["row_index"][rows]), native_iod=nat[rows],
                               proto_iod=(nat * proto_scale(d))[rows], target=np.full(len(rows), np.nan if tgt is None else tgt),
                               sim=np.array([m["sim"] for m in meta]), lens=np.array([m["lens"] for m in meta], np.float32),
                               seed=np.array([j["seed"] for j in jobs], np.int64))
                    info = dict(set=s, subject=u, group=group, mode=str(mode), arm=arm, target=tgt, rows=len(rows),
                                seconds=round(time.time() - t0, 1), procs=procs, variant=variant["name"], lib_sha256=SE.SHA_LIB,
                                pre=SE.PRE, label="host device-path, camera arm " + arm)
                    out["meta"] = np.array(json.dumps(info))
                    face = (out["flags"] & 1).astype(bool)
                    log(f"{s} {u} {mode} {arm}: {len(rows)} rows, face {face.mean():.3f}, {info['seconds']} s", flush=True)
                    if measure:
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_name(path.stem + ".tmp.npz")
                    np.savez_compressed(tmp, **out)
                    os.replace(tmp, path)
    log(f"cache done {time.time() - t_all:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ float landmarker (line a)
_MP = {}


def _finit():
    import cv2
    cv2.setNumThreads(1)
    from tools.gaze_eval import cli
    cli._mp_init()
    _MP.update(cli._MP)


def _fjob(job):
    from tools.gaze_eval import a4_camera as C
    if not np.isfinite(job["sim"]).all():
        return None
    img = A.read_src(job["set"], job["src"])
    fr = C.frame(img, job["K"], job["dist"], G.Similarity(*job["sim"]), job["arm"], tuple(int(x) for x in job["seed"]))
    mp = _MP["mp"]
    r = _MP["lmk"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr)))
    if not r.face_landmarks:
        return None
    lm = np.array([[q.x, q.y, q.z] for q in r.face_landmarks[0]], np.float32)
    return lm, np.asarray(r.facial_transformation_matrixes[0], np.float32)


def floatpass(procs=12, measure=False, log=print):
    cells = sorted(q for q in ROOT.glob("dev/*/*/*/*.npz") if not q.name.endswith(".tmp.npz"))
    if measure:
        cells = cells[:1]
    t_all = time.time()
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=_finit) as ex:
        for cp in cells:
            arm, mode, s, u = cp.parts[-4], cp.parts[-3], cp.parts[-2], cp.stem
            path = cell_path("float", arm, mode, s, u)
            if path.exists() and not measure:
                continue
            t0 = time.time()
            with np.load(cp, allow_pickle=False) as z:
                c = {k: z[k] for k in ("src", "K", "dist", "sim", "seed")}
            n = len(c["src"]) if not measure else min(48, len(c["src"]))
            jobs = [dict(set=s, src=str(c["src"][i]), K=c["K"][i], dist=c["dist"][i], sim=c["sim"][i], arm=arm, seed=c["seed"][i])
                    for i in range(n)]
            res = list(ex.map(_fjob, jobs, chunksize=4))
            lm = np.full((n, 478, 3), np.nan, np.float32)
            M = np.full((n, 4, 4), np.nan, np.float32)
            for i, r in enumerate(res):
                if r is not None:
                    lm[i], M[i] = r
            det = np.isfinite(lm).all((1, 2))
            log(f"float {s} {u} {mode} {arm}: {n} rows, found {det.mean():.3f}, {time.time() - t0:.1f} s", flush=True)
            if measure:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez_compressed(tmp, lm=lm, matrix=M, detected=det,
                                meta=np.array(json.dumps(dict(label="float FaceLandmarker (mediapipe 1.2.2, face_landmarker.task, "
                                                                    "IMAGE mode) on the same rendered frame", arm=arm, mode=mode))))
            os.replace(tmp, path)
    log(f"float done {time.time() - t_all:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ scoring
def _yp(g):
    y, p = G.yaw_pitch_deg(g)          # (yaw, pitch) in degrees
    return np.asarray(y, np.float64).ravel(), np.asarray(p, np.float64).ravel()


def metrics(g, lab, sub):
    """Subject-mean angular error, yaw / pitch MAE, within-subject gains, the error with the gain loss removed (oracle rescale of
    each axis' within-subject deviations by 1 / gain: analysis only), and the residual SD per axis in label degrees."""
    v = np.isfinite(g).all(1) & np.isfinite(lab).all(1)
    if v.sum() < 10:
        return dict(n=int(v.sum()))
    g, lab, sub = G.unit(g[v]), G.unit(lab[v]), np.asarray(sub)[v]
    e = G.ang_err(g, lab)
    yg, pg = _yp(g)
    yl, pl = _yp(lab)
    us = np.unique(sub)

    def smean(x):
        return float(np.mean([x[sub == u].mean() for u in us]))
    dev = {}
    for nm, a in (("yg", yg), ("pg", pg), ("yl", yl), ("pl", pl)):
        dv = a.copy()
        for u in us:
            k = sub == u
            dv[k] -= a[k].mean()
        dev[nm] = dv
    gy = float((dev["yg"] * dev["yl"]).sum() / (dev["yl"] ** 2).sum())
    gp = float((dev["pg"] * dev["pl"]).sum() / (dev["pl"] ** 2).sum())
    yc = yg - dev["yg"] + dev["yg"] / gy
    pc = pg - dev["pg"] + dev["pg"] / gp
    ec = G.ang_err(G.vec_from_yaw_pitch(yc, np.clip(pc, -89, 89)), lab)
    ry = (dev["yg"] - gy * dev["yl"]).std() / abs(gy)
    rp = (dev["pg"] - gp * dev["pl"]).std() / abs(gp)
    return dict(n=int(v.sum()), subjects=int(len(us)), err=smean(e), yaw_mae=smean(np.abs(yg - yl)), pitch_mae=smean(np.abs(pg - pl)),
                yaw_gain=gy, pitch_gain=gp, err_gain_removed=smean(ec), yaw_resid_sd=float(ry), pitch_resid_sd=float(rp))


def _load_nets():
    import torch
    from tools.gaze_eval import g5_devpath as GD
    from tools.gaze_eval.arms import rt3_g2 as R2
    st = torch.load(FOLDS_PT, weights_only=False)
    nets = {}
    for key, sd_ in st["models"].items():
        m = R2.Gate(73, 32, len(R2.CENTERS))
        m.load_state_dict(sd_["state"])
        m.eval()
        nets[key] = (m, sd_["mu"], sd_["sd"])
    with np.load(GD.V9W, allow_pickle=False) as z:
        Wz = {k: z[k] for k in z.files}
    return nets, Wz


def heads(inp, fk, nets, Wz, ship=False):
    from tools.gaze_eval import g5_combo as GC
    from tools.gaze_eval import g5_devpath as GD
    n = len(fk)
    gV, gB = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    for k in np.unique(fk):
        i = np.flatnonzero(inp["okv"] & (fk == k))
        if len(i):
            gV[i] = GD.v9_predict(Wz, k, inp["Fv"][i], inp["Hv"][i], inp["ray9"][i])
        i = np.flatnonzero(inp["okb"] & (fk == k))
        if len(i):
            gB[i] = GD.bins_predict(nets, "bins_gate", k, inp["X"][i], inp["V"][i], inp["Hr"][i], inp["rayb"][i])
    out = dict(V9=gV, bins=gB, E1=GC.combine(gV, gB)[0])
    if ship:
        sV, sB = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
        i = np.flatnonzero(inp["okv"])
        if len(i):
            sV[i] = GD.v9_predict(Wz, "all", inp["Fv"][i], inp["Hv"][i], inp["ray9"][i])
        i = np.flatnonzero(inp["okb"])
        if len(i):
            sB[i] = GD.chead_predict("bins_gate", inp["X"][i], inp["V"][i], inp["Hr"][i], inp["rayb"][i], "chead_bins_gate.npz")
        out["E1_ship"] = GC.combine(sV, sB)[0]
    return out


def device_inputs(c, procs):
    from tools.gaze_eval import g5_devpath as GD
    face = (c["flags"].astype(int) & 1) > 0
    lm_e = np.where(face[:, None, None], c["lm"], np.nan).astype(np.float32)
    lm_r = np.where(face[:, None, None], c["lm_mesh"], np.nan).astype(np.float32)
    X, V, Hr, rayb, okb, _ = GD.r192_features(lm_e, lm_r, c["lens"][:, :4].astype(np.float64), procs)
    Fv, iod, Hv, ray9, okv = GD.v9_inputs(lm_e, c["ray"], c["head_R"], c["flags"])
    return dict(X=X, V=V, Hr=Hr, rayb=rayb, okb=okb, Fv=Fv, Hv=Hv, ray9=ray9, okv=okv)


def float_inputs(lm, M, Kcv, procs):
    from tools.gaze_eval import g5_engine as GE
    n = len(lm)
    out = dict(X=np.full((n, 2, 147), np.nan), V=np.full((n, 2), np.nan), Hr=np.full((n, 3, 3), np.nan), rayb=np.full((n, 3), np.nan),
               Fv=None, Hv=np.full((n, 9), np.nan), iod=np.full(n, np.nan))
    ok = np.isfinite(lm).all((1, 2)) & np.isfinite(M).all((1, 2)) & np.isfinite(Kcv).all(1)
    i = np.flatnonzero(ok)
    if len(i):
        inp = GE._frame_inputs(dict(lm=lm[i].astype(np.float32), w=np.full(len(i), float(G.DEV_W)), h=np.full(len(i), float(G.DEV_H)),
                                    K=Kcv[i].astype(np.float64), matrix=M[i]), procs)
        out["X"][i], out["V"][i], out["Hr"][i], out["rayb"][i] = inp["X"], inp["V"], inp["Hr"], inp["ray"]
        out["Fv"] = np.full((n,) + inp["Fv"].shape[1:], np.nan)
        out["Fv"][i], out["Hv"][i], out["iod"][i] = inp["Fv"], inp["Hv"], inp["iod"]
    if out["Fv"] is None:
        out["Fv"] = np.full((n, 98, 2), np.nan)
    out["ray9"] = out["rayb"]
    out["okb"] = np.isfinite(out["X"]).all((1, 2)) & np.isfinite(out["V"]).all(1) & np.isfinite(out["Hr"]).all((1, 2)) \
        & np.isfinite(out["rayb"]).all(1)
    out["okv"] = np.isfinite(out["Fv"]).all((1, 2)) & np.isfinite(out["Hv"]).all(1) & (out["iod"] > 1) & np.isfinite(out["rayb"]).all(1)
    return out


def device_K(c):
    return np.array([G.Similarity(*c["sim"][i]).device_K(c["K"][i]) for i in range(len(c["sim"]))])


def b_landmarks(c):
    n = len(c["sim"])
    out = np.full((n, 478, 3), np.nan, np.float32)
    for i in range(n):
        if np.isfinite(c["lm_rec"][i]).all() and np.isfinite(c["sim"][i]).all():
            out[i] = G.device_landmarks(c["lm_rec"][i], float(c["w"][i]), float(c["h"][i]), np.asarray(c["K"][i], np.float64),
                                        np.asarray(c["dist"][i], np.float64), G.Similarity(*c["sim"][i]))
    return out


def eye_in_head(lab, Hr, ray):
    from tools.gaze_eval.a1_ceiling import ray_rotation
    n = len(lab)
    e = np.full((n, 3), np.nan)
    ok = np.isfinite(lab).all(1) & np.isfinite(Hr).all((1, 2)) & np.isfinite(ray).all(1)
    if ok.any():
        y = np.einsum("nij,nj->ni", ray_rotation(G.unit(ray[ok])), lab[ok])
        e[ok] = np.einsum("nji,nj->ni", Hr[ok], y)
    return e


def _slope(f, t, sub):
    ok = np.isfinite(f) & np.isfinite(t)
    if ok.sum() < 20:
        return np.nan
    f, t, sub = f[ok].copy(), t[ok].copy(), sub[ok]
    for u in np.unique(sub):
        k = sub == u
        f[k] -= f[k].mean()
        t[k] -= t[k].mean()
    return float((f * t).sum() / (t * t).sum())


def _noise(f, ref, sub):
    d = f - ref
    ok = np.isfinite(d)
    if ok.sum() < 20:
        return np.nan
    d, sub = d[ok].copy(), sub[ok]
    for u in np.unique(sub):
        d[sub == u] -= d[sub == u].mean()
    return float(d.std())


def _grp(X, eye, o, sl):
    return np.nanmean(X[:, eye, o + sl.start:o + sl.stop], 1) if sl.stop - sl.start > 1 else X[:, eye, o + sl.start]


def feature_groups(lines, eih_b, sub):
    """Per eye-feature group: within-subject slope on the eye-in-head target angle (feature units per degree), noise = SD of the
    line minus the full-resolution float (b) on the same rows (per-subject offset removed), noise-equivalent angle = noise /
    |slope_b|, slope ratio = slope_line / slope_b (1 = no gain loss). Means over the two eyes."""
    if not np.isfinite(eih_b).any():
        return {}
    yaw, pitch = _yp(eih_b)
    tgt = (yaw, pitch)
    Xb = lines["b"][0]
    out = {}
    for gname, (sl, ax) in EYE_GROUPS.items():
        out[gname] = {}
        for lname, (X, slot) in lines.items():
            o = 73 * slot
            vs, vb, vn = [], [], []
            for eye in (0, 1):
                f, fb = _grp(X, eye, o, sl), _grp(Xb, eye, 0, sl)
                t = -tgt[ax] if (ax == 0 and eye == 1) else tgt[ax]      # eye 1 is mirrored in x (rt3_feats): its yaw slope flips
                vs.append(_slope(f, t, sub))
                vb.append(_slope(fb, t, sub))
                vn.append(_noise(f, fb, sub))
            s_, sb, nz = float(np.nanmean(vs)), float(np.nanmean(vb)), float(np.nanmean(vn))
            out[gname][lname] = dict(slope=s_, slope_ratio=s_ / sb if sb else np.nan, noise=nz, nea_deg=nz / abs(sb) if sb else np.nan)
    return out


def _rot_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def head_noise(Ha, Hb, sub):
    """Head (as each head's input sees it, 3 x 3) of a line against line b: median rotation angle, and the median after removing
    each subject's mean relative rotation (the noise part)."""
    ok = np.isfinite(Ha).all((1, 2)) & np.isfinite(Hb).all((1, 2))
    if ok.sum() < 20:
        return dict(n=int(ok.sum()))
    Q = np.einsum("nij,nkj->nik", Ha[ok], Hb[ok])
    s = np.asarray(sub)[ok]
    res = np.empty(len(Q))
    for u in np.unique(s):
        k = s == u
        U, _, Vt = np.linalg.svd(Q[k].mean(0))
        Qm = U @ Vt
        res[k] = _rot_angle(np.einsum("nij,kj->nik", Q[k], Qm))
    return dict(n=int(ok.sum()), median_deg=float(np.median(_rot_angle(Q))), median_offset_removed_deg=float(np.median(res)))


def load_cell(kind, arm, mode, s, subs):
    parts = [cell_path(kind, arm, mode, s, u) for u in subs]
    parts = [p for p in parts if p.exists()]
    if not parts:
        return None
    zs = [np.load(p, allow_pickle=False) for p in parts]
    keys = [k for k in zs[0].files if k != "meta"]
    return {k: np.concatenate([z[k] for z in zs]) for k in keys}


def score_cell(c, f, s, ft, nets, Wz, procs, feats=True):
    """Lines c (device), a (float at scale), b (full-res float) on one cell; metrics per line and on the rows valid in all three."""
    sub = c["subject"].astype(str)
    fk = np.array([f"cv{ft[s][u]}" for u in sub])
    lab = c["label"].astype(np.float64)
    Kd = device_K(c)
    di = device_inputs(c, procs)
    hc = heads(di, fk, nets, Wz, ship=True)
    lmb = b_landmarks(c)
    bi = float_inputs(lmb, c["matrix_rec"].astype(np.float64), Kd, procs)
    hb = heads(bi, fk, nets, Wz)
    lines = {"c": hc["E1"], "c_ship": hc["E1_ship"], "c_V9": hc["V9"], "c_bins": hc["bins"], "b": hb["E1"]}
    ai = None
    if f is not None:
        ai = float_inputs(f["lm"], f["matrix"].astype(np.float64), Kd, procs)
        lines["a"] = heads(ai, fk, nets, Wz)["E1"]
    flags = c["flags"].astype(int)
    face = (flags & 1) > 0
    common = np.ones(len(sub), bool)
    for k in ("c", "b", "a"):
        if k in lines:
            common &= np.isfinite(lines[k]).all(1)
    tg = c["target"].astype(np.float64)
    out = dict(rows=int(len(sub)), subjects=sorted(set(sub.tolist())),
               device=dict(face_share=float(face.mean()), valid_share=float(((flags & 2) > 0).mean()),
                           eye_ok_share=float(c["eye_ok"][face].astype(bool).all(1).mean()) if face.any() else None,
                           eye_ok_each=float(c["eye_ok"][face].astype(float).mean()) if face.any() else None,
                           iod_px_median=float(np.nanmedian(c["iod_px"][face])) if face.any() else None,
                           native_over_target_median=float(np.nanmedian(c["native_iod"] / tg)) if np.isfinite(tg).any() else None,
                           native_over_target_ge4_share=float((c["native_iod"] / tg >= 4).mean()) if np.isfinite(tg).any() else None),
               float_found_share=float(f["detected"].mean()) if f is not None else None,
               lines={k: metrics(g, lab, sub) for k, g in lines.items()},
               common_rows={k: metrics(np.where(common[:, None], g, np.nan), lab, sub) for k, g in lines.items() if k in ("a", "b", "c")})
    if feats:
        eih = eye_in_head(lab, bi["Hr"], bi["rayb"])
        fl = {"b": (bi["X"], 0), "c_eyenet": (di["X"], 0), "c_mesh": (di["X"], 1)}
        if ai is not None:
            fl["a"] = (ai["X"], 0)
        out["feature_groups"] = feature_groups(fl, eih, sub)
        Hb = bi["Hv"].reshape(-1, 3, 3)
        out["head_vs_b"] = {"c_matrix_head": head_noise(di["Hv"].reshape(-1, 3, 3), Hb, sub),
                            "c_rigid_fit": head_noise(di["Hr"], bi["Hr"], sub)}
        if ai is not None:
            out["head_vs_b"]["a_matrix_head"] = head_noise(ai["Hv"].reshape(-1, 3, 3), Hb, sub)
            out["head_vs_b"]["a_rigid_fit"] = head_noise(ai["Hr"], bi["Hr"], sub)
        ew = 0.5 * (np.linalg.norm((lmb[:, 33, :2] - lmb[:, 133, :2]) * [G.DEV_W, G.DEV_H], axis=1)
                    + np.linalg.norm((lmb[:, 362, :2] - lmb[:, 263, :2]) * [G.DEV_W, G.DEV_H], axis=1))
        sb = out["feature_groups"].get("iris_x", {}).get("b", {}).get("slope", np.nan)
        out["pixel_bound"] = dict(eye_width_px_median=float(np.nanmedian(ew)), iris_x_slope_b_per_deg=sb,
                                  deg_per_px_measured=float(1.0 / (abs(sb) * np.nanmedian(ew))) if sb and np.isfinite(sb) else None)
    return out, dict(lines=lines, common=common, di=di, sub=sub, lab=lab, c=c)


def _bin_metrics(g, lab, sub, iod):
    out = {}
    for lo, hi, nm in zip(IOD_BINS[:-1], IOD_BINS[1:], IOD_BIN_NAMES):
        m = (iod >= lo) & (iod < hi)
        if m.sum() >= 30:
            out[nm] = dict(iod_median=float(np.median(iod[m])), **metrics(np.where(m[:, None], g, np.nan), lab, sub))
    return out


def _ypb(M):
    """Head yaw / pitch for binning (the 3 x 3's third axis, negated; any fixed mapping serves, both sides use it)."""
    return _yp(-M[:, :, 2])


def landmark_stats(x, sel):
    c, di = x["c"], x["di"]
    lm = c["lm"][sel].astype(np.float64)
    ew = 0.5 * (np.linalg.norm((lm[:, 33, :2] - lm[:, 133, :2]) * [G.DEV_W, G.DEV_H], axis=1)
                + np.linalg.norm((lm[:, 362, :2] - lm[:, 263, :2]) * [G.DEV_W, G.DEV_H], axis=1))
    X = di["X"][sel]
    lid = np.nanmean(X[:, :, 4:9], 2) - np.nanmean(X[:, :, 9:14], 2)
    return dict(rows=int(sel.sum()), iris_x_sd=float(np.nanstd(X[:, :, 0])), iris_y_sd=float(np.nanstd(X[:, :, 1])),
                eye_width_px_median=float(np.nanmedian(ew)), lid_height_median=float(np.nanmedian(lid)),
                iod_px_median=float(np.nanmedian(c["iod_px"][sel])),
                face_share=float(((c["flags"][sel].astype(int) & 1) > 0).mean()))


def v1_compare(xp, xn, seed=SEED):
    """Real far (v1proto far third) against the simulator's far (v1nf: near rows re-rendered at the far IOD), on rows matched per
    subject in bins of label yaw / pitch (7.5 deg) and head-truth yaw / pitch (10 deg); plus real near for reference."""
    cp, cn = xp["c"], xn["c"]
    far = np.zeros(len(cp["subject"]), bool)
    for u in np.unique(cp["subject"]):
        k = cp["subject"] == u
        far[k] = cp["proto_iod"][k] <= np.median(cp["proto_iod"][k])   # v1proto = far third + near third: split at the median
    near = ~far

    def keys(c):
        yl, pl = _yp(c["label"].astype(np.float64))
        yh, ph = _ypb(c["head_R_truth"].astype(np.float64))
        return np.array([f"{s}|{int(np.floor(a / 7.5))}|{int(np.floor(b / 7.5))}|{int(np.floor(e / 10))}|{int(np.floor(f / 10))}"
                         for s, a, b, e, f in zip(c["subject"], yl, pl, yh, ph)])
    kp, kn = keys(cp), keys(cn)
    rng = np.random.default_rng(seed)
    mf, mn = np.zeros(len(kp), bool), np.zeros(len(kn), bool)
    for key in sorted(set(kp[far].tolist()) & set(kn.tolist())):
        a = np.flatnonzero(far & (kp == key))
        b = np.flatnonzero(kn == key)
        m = min(len(a), len(b))
        mf[rng.choice(a, m, replace=False)] = True
        mn[rng.choice(b, m, replace=False)] = True
    out = dict(matched_rows=int(mf.sum()), far_rows=int(far.sum()), sim_rows=int(len(kn)),
               iod_real_far_median=float(np.median(cp["proto_iod"][far])), iod_sim_target_median=float(np.median(cn["target"])),
               lines={})
    for ln in ("c", "a", "b"):
        if ln not in xp["lines"] or ln not in xn["lines"]:
            continue
        gp, gn = xp["lines"][ln], xn["lines"][ln]
        out["lines"][ln] = dict(
            real_far_matched=metrics(np.where(mf[:, None], gp, np.nan), xp["lab"], xp["sub"]),
            sim_far_matched=metrics(np.where(mn[:, None], gn, np.nan), xn["lab"], xn["sub"]),
            real_far_all=metrics(np.where(far[:, None], gp, np.nan), xp["lab"], xp["sub"]),
            real_near_all=metrics(np.where(near[:, None], gp, np.nan), xp["lab"], xp["sub"]),
            sim_far_all=metrics(gn, xn["lab"], xn["sub"]))
    out["landmarks"] = dict(real_far_matched=landmark_stats(xp, mf), sim_far_matched=landmark_stats(xn, mn),
                            real_near=landmark_stats(xp, near))
    return out


def float_real(nets, Wz, procs=8, stride=2):
    """Float-only sets with real distance (host float, record landmarks in each record's own image; device-equivalent IOD = native
    outer-corner px x DEV_F / fx), E1 by fold, binned by IOD."""
    sys.path.insert(0, str(WT / "tools/models/gaze"))
    from gdref import records as R
    from tools.gaze_eval import g5_engine as GE
    from tools.gaze_eval import sealed_e1 as SE
    from tools.gaze_eval.arms import data as AD
    p = load_protocol()
    ft = AD.fold_table(p)
    out = {}
    for s in SE.FLOAT_SETS:
        rec = SE.float_rows(s, p["sets"][s]["subjects"]["validation"], False)
        n0 = len(rec["subject"])
        keep = np.arange(0, n0, stride)
        rec = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n0 else v) for k, v in rec.items()}
        lab = AD._labels(s, rec)
        w, h = rec["w"].astype(np.float64), rec["h"].astype(np.float64)
        K = rec["K"].astype(np.float64) if "K" in rec else np.full((len(w), 4), np.nan)
        miss = ~np.isfinite(K).all(1)
        K[miss] = R.nominal_K(w[miss], h[miss])
        valid = R.valid_rows(rec) & np.isfinite(rec["matrix"]).all((1, 2))
        lm = rec["lm"].astype(np.float32)
        nat = np.linalg.norm((lm[:, 33, :2].astype(np.float64) - lm[:, 263, :2]) * np.stack([w, h], 1), axis=1)
        iod = np.where(valid, nat * G.DEV_F / K[:, 0], np.nan)
        sub = rec["subject"].astype(str)
        fk = np.array([f"cv{ft[s][u]}" for u in sub])
        n = len(sub)
        inp = dict(X=np.full((n, 2, 147), np.nan), V=np.full((n, 2), np.nan), Hr=np.full((n, 3, 3), np.nan), rayb=np.full((n, 3), np.nan),
                   Fv=np.full((n, 98, 2), np.nan), Hv=np.full((n, 9), np.nan), iod=np.full(n, np.nan))
        i = np.flatnonzero(valid)
        r = GE._frame_inputs(dict(lm=lm[i], w=w[i], h=h[i], K=K[i], matrix=rec["matrix"][i]), procs)
        inp["X"][i], inp["V"][i], inp["Hr"][i], inp["rayb"][i] = r["X"], r["V"], r["Hr"], r["ray"]
        inp["Fv"][i], inp["Hv"][i], inp["iod"][i] = r["Fv"], r["Hv"], r["iod"]
        inp["ray9"] = inp["rayb"]
        inp["okb"] = np.isfinite(inp["X"]).all((1, 2)) & np.isfinite(inp["V"]).all(1) & np.isfinite(inp["Hr"]).all((1, 2)) \
            & np.isfinite(inp["rayb"]).all(1)
        inp["okv"] = np.isfinite(inp["Fv"]).all((1, 2)) & np.isfinite(inp["Hv"]).all(1) & (inp["iod"] > 1) & np.isfinite(inp["rayb"]).all(1)
        g = heads(inp, fk, nets, Wz)["E1"]
        out[s] = dict(label="host float (record landmarks), E1 by fold; IOD = device-equivalent outer-corner px", stride=stride,
                      rows=int(n), subjects=sorted(set(sub.tolist())), iod_p5_50_95=[float(x) for x in np.nanpercentile(iod, [5, 50, 95])],
                      all=metrics(g, lab, sub), by_iod=_bin_metrics(g, lab, sub, iod))
        del rec, lm, inp, r
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def score(procs=8, parts=("ctrl", "v1", "float_real"), log=print):
    from tools.gaze_eval import a4_camera as C
    from tools.gaze_eval.arms import data as AD
    p = load_protocol()
    ft = AD.fold_table(p)
    nets, Wz = _load_nets()
    res = dict(label="Addendum 4 D1 / D2 (tools/gaze_eval/a4_curve.py): host device-path through the pinned F4 E1 twin with camera "
                     "arms (a4_camera); host float (mediapipe at scale = a; full-resolution record landmarks = b); heads by the CV fold "
                     "that holds each subject out (E1 = V9_R192 cv<k> + bins_gate cv<k>); c_ship = the shipped fit (fitted on these "
                     "subjects at protocol scale)", camera_model=C.__doc__, ctrl={}, real_distance={}, v1={})
    if OUT.exists():
        old = json.loads(OUT.read_text())
        for k in ("ctrl", "real_distance", "v1", "float_real"):
            if k in old and k.split("_")[0] not in parts and k not in parts:
                res[k] = old[k]
    keep_proto = {}
    if "ctrl" in parts:
        for s in CTRL:
            subs = p["sets"][s]["subjects"]["validation"]
            res["ctrl"][s] = {}
            for arm in ARMS:
                res["ctrl"][s][arm] = {}
                for mode in ("proto",) + SCALES:
                    c = load_cell("dev", arm, mode, s, subs)
                    if c is None:
                        continue
                    f = load_cell("float", arm, mode, s, subs)
                    r, x = score_cell(c, f, s, ft, nets, Wz, procs)
                    res["ctrl"][s][arm][str(mode)] = r
                    if mode == "proto":
                        keep_proto[(s, arm)] = x
                    log(f"ctrl {s} {arm} {mode}: c {r['lines']['c'].get('err', np.nan):.2f} a {r['lines'].get('a', {}).get('err', np.nan):.2f}"
                        f" b {r['lines']['b'].get('err', np.nan):.2f}", flush=True)
        for (s, arm), x in keep_proto.items():
            c = x["c"]
            iod = np.where((c["flags"].astype(int) & 1) > 0, c["iod_px"], c["proto_iod"]).astype(np.float64)
            res["real_distance"].setdefault(s, {})[arm] = {ln: _bin_metrics(x["lines"][ln], x["lab"], x["sub"], iod)
                                                             for ln in ("c", "a", "b") if ln in x["lines"]}
    if "v1" in parts:
        subs = p["sets"][V1_SET]["subjects"]["train_pool"]
        for arm in ARMS:
            cp, cn = load_cell("dev", arm, "v1proto", V1_SET, subs), load_cell("dev", arm, "v1nf", V1_SET, subs)
            if cp is None or cn is None:
                continue
            _, xp = score_cell(cp, load_cell("float", arm, "v1proto", V1_SET, subs), V1_SET, ft, nets, Wz, procs, feats=False)
            _, xn = score_cell(cn, load_cell("float", arm, "v1nf", V1_SET, subs), V1_SET, ft, nets, Wz, procs, feats=False)
            res["v1"][arm] = v1_compare(xp, xn)
            iod = np.where((cp["flags"].astype(int) & 1) > 0, cp["iod_px"], cp["proto_iod"]).astype(np.float64)
            res["real_distance"].setdefault("mpiifacegaze_v1_10subjects", {})[arm] = {
                ln: _bin_metrics(xp["lines"][ln], xp["lab"], xp["sub"], iod) for ln in ("c", "a", "b") if ln in xp["lines"]}
            log(f"v1 {arm}: matched {res['v1'][arm]['matched_rows']}", flush=True)
    if "float_real" in parts:
        res["float_real"] = float_real(nets, Wz, procs)
    RES.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(_clean(res), indent=1))
    os.replace(tmp, OUT)
    log(f"wrote {OUT}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cache", "float", "score"))
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--only", choices=("v1", "ctrl", "all"))
    ap.add_argument("--parts", default="ctrl,v1,float_real")
    a = ap.parse_args(argv)
    if a.stage == "cache":
        cache(a.procs, a.measure, a.only)
    elif a.stage == "float":
        floatpass(a.procs, a.measure)
    else:
        score(min(a.procs, 8), tuple(a.parts.split(",")))


if __name__ == "__main__":
    main()
