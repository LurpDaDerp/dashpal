"""G1.0 (ADDENDUM_3B 1.1): the mesh-fit head rotation against head truth, before any single-stream model is built on it.

Non-sealed rows only: device rows from the amendment-6 training-pool caches (build_models/gaze/devpath/pool_k, train_pool
subjects only, DC.plan asserts none is sealed); float rows through gdref.records.load_record with roles open / tune / train
(sealed rows are never read; gaze4hri_head uses the gaze4hri splits).

Head sources, all as a camera-frame rotation R_cam (convention of gdref.geometry.head_rotation: frontal facing the camera = I,
forward f = R_cam (0, 0, -1)):
  device_matrix   host device-path: the cache's head_R = mpg_matrix_head(M, ray) with M = mpg_face_geometry(device landmarks),
                  i.e. MediaPipe's geometry pipeline (canonical mesh, weighted Procrustes, MediaPipe's 63 deg virtual camera)
                  re-expressed along the device's own landmark ray (what V9 and the single-stream design use).
  device_meshfit  host device-path: mpg_mesh_fit on the same device landmarks with the device's real lens (the rigid points
                  only; the firmware's fallback head). Fixes (a) real lens and (b) rigid points of ADDENDUM_3B 1.1.
  mp_native       host float: MediaPipe FaceLandmarker's own facial_transformation_matrix (record 'matrix'), re-expressed along
                  the record's landmark ray (record K) exactly as the device does.
  port_float      host float: the device's C port mpg_face_geometry on the float landmarks (record image size), same
                  re-expression: port fidelity against mp_native (angle) and a device-fit number for sets without an adapter.
  meshfit_float   host float: mpg_mesh_fit with the record's K on the float landmarks.
Truth: SJTUgaze x_head_R_annot (device caches carry it as head_R_truth), Gaze4HRI mocap (head_R; its zero differs per
subject by the headband placement), BIWI (head_R; its zero differs from MediaPipe's by a few degrees), MPIIFaceGaze
(x_head_R_annot, 6-point PnP, noisy), Columbia (nominal). The truth axis signs are put in the model convention by
score.head_convention (signs only, from the annotations alone).
Per group: yaw and pitch of the forward axis: gain (OLS slope of estimate on truth), Pearson r, bias (mean estimate - truth),
mean absolute error, the same after removing each subject's own mean offset (what a per-driver offset term could at best give:
fix (c)), and the forward-axis angle. Labels per source as above. Writes tools/models/gaze/results/rt3/g10_head.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ortho, ray_rotation, unit
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC

WT = D.WT
for p in (WT / "tests",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import mpgraph_lib as M  # noqa: E402

from gdref import records as R  # noqa: E402  (path set by arms.data)

OUT = WT / "tools/models/gaze/results/rt3/g10_head.json"
SEED = 20261205
FLIP = np.diag([1.0, -1.0, -1.0])
REC = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/records")
FLOAT_SETS = {"sjtugaze": (REC / "sjtugaze__g2rec.npz", "x_head_R_annot", 300),
              "gaze4hri_head": (REC / "gaze4hri_head__g2rec.npz", "head_R", 300),
              "biwi": (REC / "biwi__g2rec.npz", "head_R", 400),
              "mpiifacegaze": (REC / "mpiifacegaze__g2rec.npz", "x_head_R_annot", 300)}


def matrix_head_cam(Mx, ray):
    """mpg_matrix_head in numpy: R_cam = Rn(ray)^T Rn(t) F ortho(M3) F, t = (M03, -M13, -M23)."""
    Mx = np.asarray(Mx, np.float64)
    Rmp = FLIP @ ortho(Mx[..., :3, :3]) @ FLIP
    t = np.stack([Mx[..., 0, 3], -Mx[..., 1, 3], -Mx[..., 2, 3]], -1)
    return np.swapaxes(ray_rotation(ray), -1, -2) @ ray_rotation(unit(t)) @ Rmp


def fwd(Rc):
    return Rc @ np.array([0.0, 0.0, -1.0])


def rot_angle(A, B):
    c = (np.trace(np.swapaxes(A, -1, -2) @ B, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def stats(R_est, R_tru, subj, group=None):
    ok = np.isfinite(R_est).all((1, 2)) & np.isfinite(R_tru).all((1, 2))
    if ok.sum() < 20:
        return None
    fe, ft = fwd(R_est[ok]), fwd(R_tru[ok])
    ye, pe = G.yaw_pitch_deg(fe)
    yt, pt = G.yaw_pitch_deg(ft)
    sub = np.asarray(subj)[ok].astype(str)
    out = dict(rows=int(ok.sum()), subjects=int(len(np.unique(sub))), forward_angle_mean=float(np.mean(G.ang_err(fe, ft))),
               forward_angle_median=float(np.median(G.ang_err(fe, ft))))
    for ax, e, t in (("yaw", ye, yt), ("pitch", pe, pt)):
        d = e - t
        dc = d.copy()
        for u in np.unique(sub):
            m = sub == u
            dc[m] -= d[m].mean()
        sd = float(np.std(t))
        tc, ec = t.copy(), e.copy()
        for u in np.unique(sub):
            m = sub == u
            tc[m] -= t[m].mean()
            ec[m] -= e[m].mean()
        sdc = float(np.std(tc))
        out[ax] = dict(gain=float(np.polyfit(t, e, 1)[0]) if sd > 1e-6 else None,
                       r=float(np.corrcoef(t, e)[0, 1]) if sd > 1e-6 else None, bias=float(d.mean()),
                       gain_within_subject=float(np.polyfit(tc, ec, 1)[0]) if sdc > 1e-6 else None,
                       r_within_subject=float(np.corrcoef(tc, ec)[0, 1]) if sdc > 1e-6 else None, truth_sd_within_subject=sdc,
                       mae=float(np.abs(d).mean()), mae_subject_offset_removed=float(np.abs(dc).mean()),
                       truth_sd=sd, truth_range_p5_p95=[float(np.percentile(t, 5)), float(np.percentile(t, 95))])
    return out


def fits_on(lm, w, h, K_cv, ray):
    """(port matrix head R_cam, mesh-fit R_cam) of one row of normalised landmarks; K_cv OpenCV (fx, fy, cx, cy)."""
    Mx, rc = M.face_geometry(lm, int(w), int(h))
    Rm = matrix_head_cam(Mx, ray) if Mx is not None else np.full((3, 3), np.nan)
    lens = G.mpg_lens(K_cv)
    ln = M.lens(M.LENS_PINHOLE, int(w), int(h), *[float(v) for v in lens[:4]])
    m, rc2 = M.measure(lm, int(w), int(h), None, ln, compute_resid=True)
    Rf = m["R_fit"] if np.isfinite(m["R_fit"]).all() else np.full((3, 3), np.nan)
    return Rm, Rf


# ------------------------------------------------------------------------------------------------ device path
def device_part(p, per_subject=250):
    out = {}
    pos_of = camera_positions()
    for s in ("sjtugaze", "mpiifacegaze", "columbia"):
        rows = []
        for s2, sub, _ in DC.plan(p):
            if s2 != s:
                continue
            c = np.load(DC.path(s, sub), allow_pickle=False)
            ok = (c["flags"].astype(int) & 2) > 0
            ok &= np.isfinite(c["head_R"]).all(1) & np.isfinite(c["head_R_truth"].reshape(-1, 9)).all(1)
            idx = np.flatnonzero(ok)
            if len(idx) > per_subject:
                idx = np.sort(np.random.default_rng([SEED, len(sub), sum(map(ord, sub))]).choice(idx, per_subject, replace=False))
            for i in idx:
                lm = c["lm"][i].astype(np.float64)
                lens = c["lens"][i].astype(np.float64)
                K_cv = (lens[0], lens[1], lens[2] - 0.5, lens[3] - 0.5)
                ray = c["ray"][i].astype(np.float64)
                Rm, Rf = fits_on(lm, 640, 480, K_cv, ray)
                rows.append(dict(sub=str(sub), cam=str(c["camera"][i]), Rd=c["head_R"][i].reshape(3, 3).astype(np.float64),
                                 Rm=Rm, Rf=Rf, Rt=c["head_R_truth"][i].astype(np.float64)))
        if not rows:
            continue
        sub = np.array([r["sub"] for r in rows])
        cam = np.array([r["cam"] for r in rows])
        Rt = np.stack([r["Rt"] for r in rows])
        C, conv = S.head_convention(Rt)
        Rt = Rt @ C
        src = {"device_matrix": np.stack([r["Rd"] for r in rows]), "device_matrix_recomputed": np.stack([r["Rm"] for r in rows]),
               "device_meshfit": np.stack([r["Rf"] for r in rows])}
        blk = dict(convention=conv, label="host device-path",
                   recompute_check_deg=float(np.nanmedian(rot_angle(src["device_matrix"], src["device_matrix_recomputed"]))))
        for k, Rk in src.items():
            if k == "device_matrix_recomputed":
                continue
            b = dict(all=stats(Rk, Rt, sub))
            if s == "sjtugaze":
                b["per_camera"] = {f"{u} ({pos_of.get(u, '?')})": stats(Rk[cam == u], Rt[cam == u], sub[cam == u]) for u in np.unique(cam)}
            blk[k] = b
        blk["device_matrix_vs_meshfit_angle"] = dict(median=float(np.nanmedian(rot_angle(src["device_matrix"], src["device_meshfit"]))),
                                                     p95=float(np.nanpercentile(rot_angle(src["device_matrix"], src["device_meshfit"]), 95)))
        out[s] = blk
        print(s, json.dumps({k: (blk[k]["all"] or {}).get("pitch") for k in src if k in blk}), flush=True)
    return out


def camera_positions():
    z = np.load(REC / "sjtugaze__g2rec.npz", allow_pickle=False, mmap_mode="r")
    cam, pos = z["camera"].astype(str), z["x_cam_position"].astype(str)
    return {c: str(pos[np.flatnonzero(cam == c)[0]]) for c in np.unique(cam)}


# ------------------------------------------------------------------------------------------------ float path
def float_part(per_subject_default=300):
    out = {}
    for s, (path, tkey, per_sub) in FLOAT_SETS.items():
        keys = ["lm", "w", "h", "detected", "K", "matrix", "camera", tkey] + (["x_camera_elevation"] if s == "gaze4hri_head" else [])
        rec, info = R.load_record(path, keys, roles=("open", "tune", "train"))
        sub_all = rec["subject"].astype(str)
        if s in ("sjtugaze", "mpiifacegaze"):
            pr = load_protocol()["sets"][s]["subjects"]
            sub_n = np.array([D.norm_id(s, x) for x in sub_all])
            assert not set(sub_n.tolist()) & set(pr["sealed"])
        if s == "gaze4hri_head":
            sealed = set(load_protocol()["sets"]["gaze4hri"]["subjects"]["sealed"])
            assert not set(sub_all.tolist()) & sealed, "gaze4hri sealed subject loaded"
        Rt_all = rec[tkey].astype(np.float64)
        ok = rec["detected"].astype(bool) & np.isfinite(Rt_all).all((1, 2)) & np.isfinite(rec["matrix"]).all((1, 2))
        rng = np.random.default_rng([SEED, len(s)])
        idx = []
        for u in np.unique(sub_all[ok]):
            m = np.flatnonzero(ok & (sub_all == u))
            idx.extend(np.sort(rng.choice(m, min(per_sub, len(m)), replace=False)).tolist())
        idx = np.array(idx)
        lm = rec["lm"][idx].astype(np.float64)
        w, h = rec["w"][idx].astype(np.float64), rec["h"][idx].astype(np.float64)
        K = rec["K"][idx].astype(np.float64)
        nom = ~np.isfinite(K).all(1)
        K[nom] = R.nominal_K(w[nom], h[nom])
        mid = 0.5 * (lm[:, 33, :2] + lm[:, 263, :2]) * np.stack([w, h], 1)
        ray = D.ray_from_px(mid, K)
        Rn = matrix_head_cam(rec["matrix"][idx], ray)
        Rp, Rf = [], []
        for i in range(len(idx)):
            a, b = fits_on(lm[i], w[i], h[i], K[i], ray[i])
            Rp.append(a)
            Rf.append(b)
        Rp, Rf = np.stack(Rp), np.stack(Rf)
        Rt = Rt_all[idx]
        C, conv = S.head_convention(Rt)
        Rt = Rt @ C
        sub = sub_all[idx]
        cam = rec["camera"][idx].astype(str)
        blk = dict(convention=conv, label="host float", rows_non_sealed=info["n_kept"],
                   port_vs_native_angle=dict(median=float(np.nanmedian(rot_angle(Rp, Rn))), p95=float(np.nanpercentile(rot_angle(Rp, Rn), 95))))
        for k, Rk in (("mp_native", Rn), ("port_float", Rp), ("meshfit_float", Rf)):
            b = dict(all=stats(Rk, Rt, sub))
            if s == "sjtugaze":
                b["per_camera"] = {u: stats(Rk[cam == u], Rt[cam == u], sub[cam == u]) for u in np.unique(cam)}
            if s == "gaze4hri_head":
                el = rec["x_camera_elevation"][idx].astype(np.float64)
                b["per_camera_elevation"] = {f"{lo}..{hi} deg": stats(Rk[(el >= lo) & (el < hi)], Rt[(el >= lo) & (el < hi)], sub[(el >= lo) & (el < hi)])
                                             for lo, hi in ((-90, -10), (-10, 10), (10, 25), (25, 90))}
            blk[k] = b
        out[s] = blk
        print(s, json.dumps({k: (blk[k]["all"] or {}).get("pitch") for k in ("mp_native", "port_float", "meshfit_float")}), flush=True)
    return out


def main():
    p = load_protocol()
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, device=device_part(p), float=float_part())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
