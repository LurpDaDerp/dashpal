"""G5 item C (measure only): eye-net point error in tracker mode vs detector mode on the SAME LBW frames, F4 host build.

Frames: a random subset of devseq's LBW tune face frames (seed 20261206, spread over every sequence). Each is rendered exactly as in
the sequence run (same similarity, lens, I420), then run in detector mode = devpath PROTOCOL 4 (OP_RESET_TRACKER, SET_LENS, feed 3
times, up to 8 while no face, keep the last FRAME). Tracker mode = devseq's stored result for the same frame (sequence, tracker
history). Reference: the record's host float landmarks (h_hyb) mapped into the same device frame (undistort with the LBW lens,
no distortion, then the sequence similarity), as the render does.

Per eye point group (corners 33/133/263/362, upper lid, lower lid, iris centre 468/473, iris edges), error = device minus float
in units of the float eye width (corner distance), horizontal (x) and vertical (y) separately (median / p90 of |error|), for the
merged points (lm: eye-net points on the eye) and R192's own points (lm_mesh). Head inputs: rt3_r192 features of both modes on the
same frames; |tracker - detector| and each mode's |device - float| per feature block in units of the block's SD, and the
bins_gate / bins_both / V9_R192 predictions (fold models): tracker vs float, detector vs float (yaw / pitch, deg).
Label: host device-path.

    .venv-models/bin/python -B -m tools.gaze_eval.g5_trackcmp [--n 2400] [--procs 6]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from tools.gaze_eval import devpath as DP
from tools.gaze_eval import devseq as DS
from tools.gaze_eval import geometry as G

WT = DP.WT
OUT = WT / "tools/models/gaze/results/rt3/g5_trackcmp.json"
CACHE = WT / "build_models/gaze/devseq/trackcmp_lbw.npz"
EYES = [dict(corners=[33, 133], upper=[161, 160, 159, 158, 157], lower=[163, 144, 145, 153, 154], iris_c=[468], iris_e=[469, 470, 471, 472]),
        dict(corners=[263, 362], upper=[388, 387, 386, 385, 384], lower=[390, 373, 374, 380, 381], iris_c=[473], iris_e=[474, 475, 476, 477])]


def _still(job):
    import cv2
    s, WL, L = DP._W["s"], DP._W["WL"], DP._W["L"]
    K, sim, lens = np.asarray(job["K"]), G.Similarity(*job["sim"]), tuple(job["lens"])
    s.send(L.Control(L.OP_RESET_TRACKER))
    s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
    s.send(L.Control(L.OP_SET_LENS, lens=lens))
    s.poll()
    s.take()
    s.lib.dpvh_orient_flags(0, 0)
    s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)
    bgr = cv2.imread(job["src"], cv2.IMREAD_COLOR)
    frame = G.render(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, np.zeros(5), sim)
    i420 = WL.i420_from_rgb(frame)
    lm = np.full((478, 3), np.nan, np.float32)
    lm_mesh = np.full((478, 3), np.nan, np.float32)
    face = False
    for n in range(8):
        s.frame(i420, G.DEV_W, G.DEV_H, DP._W["fid"], 1)
        DP._W["fid"] += 1
        fr = [m for tt, _, m in s.take() if tt == L.T_FRAME]
        face = bool(fr and fr[-1].flags & L.FF_FACE)
        s.advance(66.7)
        s.poll()
        if n >= 2 and face:
            break
    if face:
        import ctypes as C
        lm = s.landmarks().astype(np.float32)
        ok = np.zeros(2, np.uint8)
        s.lib.dpvh_eye_last(None, None, ok.ctypes.data_as(C.POINTER(C.c_uint8)), lm_mesh.ctypes.data_as(C.POINTER(C.c_float)), None)
    return job["i"], lm, lm_mesh


def run_detector(n, procs):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    seqs = DS.plan("lbw_tune", ("Look_Down", "Drive_Safe_heldout", "Text_Left", "Text_Right"))
    with np.load(DS.OUT / "seq_f4" / "lbw_tune.npz", allow_pickle=False) as z:
        frame, ran, flags = z["frame"], z["ran"], z["flags"]
        face = (ran == 1) & ((flags.astype(int) & 1) > 0)
        pos = {int(f): i for i, f in enumerate(frame)}
        cand = []
        for q in seqs:
            for k, f in enumerate(q["frames"]):
                if face[pos[int(f)]]:
                    cand.append((q, k))
        rng = np.random.default_rng(20261206)
        pick = sorted(rng.choice(len(cand), n, replace=False).tolist())
        jobs = []
        for i, c in enumerate(pick):
            q, k = cand[c]
            jobs.append(dict(i=i, frame=int(q["frames"][k]), src=q["src"][k], K=q["K"], sim=q["sim"], lens=q["lens"]))
        rows = np.array([pos[j["frame"]] for j in jobs])
        lm_t, lmm_t = z["lm"][rows], z["lm_mesh"][rows]
    lm_d = np.full((n, 478, 3), np.nan, np.float32)
    lmm_d = np.full((n, 478, 3), np.nan, np.float32)
    var = DS.variant("f4")
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=DP._init, initargs=(var,)) as ex:
        for i, a, b in ex.map(_still, jobs, chunksize=16):
            lm_d[i], lmm_d[i] = a, b
    frames = np.array([j["frame"] for j in jobs])
    sims = np.array([j["sim"] for j in jobs], np.float64)
    Ks = np.array([j["K"] for j in jobs], np.float64)
    lens = np.array([j["lens"][:4] for j in jobs], np.float64)
    tmp = CACHE.with_name(CACHE.stem + ".tmp.npz")
    np.savez(tmp, frame=frames, sim=sims, K=Ks, lens=lens, lm_t=lm_t, lmm_t=lmm_t, lm_d=lm_d, lmm_d=lmm_d)
    os.replace(tmp, CACHE)


def float_in_device(frames, sims, Ks):
    with np.load(WT / "build_engine/g5/rows_lbw_tune.npz", allow_pickle=False) as r:
        fpos, lm_all, w_all, h_all = r["face_pos"], r["lm"], r["w"], r["h"]
    out = np.full((len(frames), 478, 2), np.nan)
    for i, f in enumerate(frames):
        p = fpos[f]
        if p < 0:
            continue
        px = G.undistort_px(lm_all[p][:, :2].astype(np.float64) * [w_all[p], h_all[p]], Ks[i], np.zeros(5))
        out[i] = np.asarray(G.Similarity(*sims[i]).apply(px), np.float64).reshape(-1, 2)
    return out


def _st(x):
    x = np.abs(x[np.isfinite(x)])
    return dict(median=round(float(np.median(x)), 4), p90=round(float(np.percentile(x, 90)), 4), n=int(len(x))) if len(x) else None


def analyse(procs):
    from tools.gaze_eval import g5_devpath as P
    from tools.gaze_eval.g5_engine import _yp
    with np.load(CACHE, allow_pickle=False) as z:
        c = {k: z[k] for k in z.files}
    fl = float_in_device(c["frame"], c["sim"], c["K"])
    wh = np.array([G.DEV_W, G.DEV_H], np.float64)
    ok = np.isfinite(fl).all((1, 2)) & np.isfinite(c["lm_t"]).all((1, 2)) & np.isfinite(c["lm_d"]).all((1, 2))
    res = dict(frames=int(len(ok)), frames_all_valid=int(ok.sum()), detector_face_share=float(np.isfinite(c["lm_d"][:, 0, 0]).mean()),
               units="eye widths (float corner distance)", label="host device-path; reference host float h_hyb mapped into the device frame")
    pts = {}
    for mode, key in (("tracker", "lm_t"), ("detector", "lm_d"), ("tracker_mesh", "lmm_t"), ("detector_mesh", "lmm_d")):
        dev = c[key][ok][:, :, :2].astype(np.float64) * wh
        f = fl[ok]
        pts[mode] = {}
        for eye_i, e in enumerate(EYES):
            ew = np.linalg.norm(f[:, e["corners"][0]] - f[:, e["corners"][1]], axis=-1)
            for g, ids in e.items():
                err = (dev[:, ids] - f[:, ids]) / ew[:, None, None]
                d = pts[mode].setdefault(g, dict(x=[], y=[]))
                d["x"].append(err[..., 0].ravel())
                d["y"].append(err[..., 1].ravel())
        pts[mode] = {g: dict(x=_st(np.concatenate(v["x"])), y=_st(np.concatenate(v["y"]))) for g, v in pts[mode].items()}
    res["point_error"] = pts
    # head inputs
    i = np.flatnonzero(ok)
    lens = c["lens"][i]
    Xt, Vt, Ht, rt, okt, _ = P.r192_features(c["lm_t"][i], c["lmm_t"][i], lens, procs)
    Xd, Vd, Hd, rd, okd, _ = P.r192_features(c["lm_d"][i], c["lmm_d"][i], lens, procs)
    flm = np.concatenate([fl[i] / wh, np.zeros((len(i), 478, 1))], 2).astype(np.float32)
    with np.load(WT / "build_engine/g5/rows_lbw_tune.npz", allow_pickle=False) as r:
        fp_ = r["face_pos"][c["frame"][i]]
        fz = r["lm"][fp_][:, :, 2:3].astype(np.float64)
        wr = r["w"][fp_].astype(np.float64)
    flm[:, :, 2:3] = fz * (wr * c["sim"][i, 0] / G.DEV_W)[:, None, None]   # normalised depth follows the x scale into the device frame
    Xf, Vf, Hf, rf, okf, _ = P.r192_features(flm, flm, lens, procs)
    m = okt & okd & okf
    sd = np.nanstd(Xf[m], axis=0)
    blocks = dict(en_eng=slice(0, 15), en_raw=slice(15, 73), mesh_eng=slice(73, 88), mesh_raw=slice(88, 146), size=slice(146, 147))
    fd = {}
    for b, s in blocks.items():
        fd[b] = dict(tracker_minus_detector=_st(((Xt[m] - Xd[m]) / (sd + 1e-9))[:, :, s]),
                     tracker_minus_float=_st(((Xt[m] - Xf[m]) / (sd + 1e-9))[:, :, s]),
                     detector_minus_float=_st(((Xd[m] - Xf[m]) / (sd + 1e-9))[:, :, s]))
    res["feature_difference_in_float_sd"] = fd
    store, nets, Wz = P.load_heads()
    with np.load(WT / "build_engine/g5/rows_lbw_tune.npz", allow_pickle=False) as r:
        subj = r["subject"].astype(str)[r["face_pos"][c["frame"][i]]]
    fk = np.array([f"cv{store['lbw_fold_of'][s]}" for s in subj])
    preds = {}
    for line in ("bins_gate", "bins_both"):
        for mode, (X, V, H, ray) in (("tracker", (Xt, Vt, Ht, rt)), ("detector", (Xd, Vd, Hd, rd)), ("float", (Xf, Vf, Hf, rf))):
            g = np.full((len(i), 3), np.nan)
            for f_ in np.unique(fk):
                j = np.flatnonzero((fk == f_) & m)
                g[j] = P.bins_predict(nets, line, f_, X[j], V[j], H[j], ray[j])
            preds[(line, mode)] = g
    pe = {}
    for line in ("bins_gate", "bins_both"):
        yf, pf = _yp(preds[(line, "float")])
        for mode in ("tracker", "detector"):
            y, p = _yp(preds[(line, mode)])
            pe[f"{line}_{mode}_minus_float"] = dict(yaw=_st(y - yf), pitch=_st(p - pf),
                                                    yaw_bias=round(float(np.nanmedian(y - yf)), 3), pitch_bias=round(float(np.nanmedian(p - pf)), 3))
    res["prediction_difference_deg"] = pe
    res["frames_scored"] = int(m.sum())
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if not a.analyse_only:
        run_detector(a.n, a.procs)
    analyse(a.procs)


if __name__ == "__main__":
    main()
