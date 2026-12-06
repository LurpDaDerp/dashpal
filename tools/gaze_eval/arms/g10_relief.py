"""G1.0 fix (e) (dashpal-2c): depth-relief scale of the rigid mesh fit, judged on head truth only.

Hypothesis: the canonical model's depth relief (nose and brow in front of the eye and mouth plane) is larger than real faces',
which would give the gain near 0.8 on both axes of the rigid fit. Test: the firmware's rigid fit (mpg_mesh_fit: the 200 rigid
vertices of mpg_rigid_mesh_mm, landmark rays rotated into the face-ray frame, perspective PnP) re-run in numpy / OpenCV with
the model's z multiplied by one scalar s about the model centroid, s in 0.6 .. 1.1. s = 1 is checked against the firmware's
own R_fit (angle). Rows (non-sealed, as g10_head.py): SJTUgaze device rows (host device-path, 250 per subject) and BIWI float
rows (host float, 400 per person; never used to choose s). Second line: s per subject chosen by the smallest mean rigid-fit
residual over that subject's own frames (no head truth). Reported per s: yaw / pitch gain, r, bias, MAE (camera frame,
g10_head.stats) per set and per SJTUgaze camera, and the mean residual. Writes tools/models/gaze/results/rt3/g10_relief.json.
"""
from __future__ import annotations

import json
import re

import cv2
import numpy as np

from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import g10_head as H

OUT = D.WT / "tools/models/gaze/results/rt3/g10_relief.json"
SCALES = (0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1)
SEED = 20261205


def tables():
    src = (D.WT / "firmware/we2/mpgraph/src/mpg_tables.c").read_text()

    def arr(name):
        body = re.search(name + r"\[[^\]]*\]\s*=\s*\{(.*?)\};", src, re.S).group(1)
        body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
        return np.array([float(x.rstrip("f")) for x in re.findall(r"-?[0-9.]+(?:e-?[0-9]+)?f?", body)])
    idx = arr("mpg_rigid_idx").astype(int)
    X = arr("mpg_rigid_mesh_mm").reshape(-1, 3)
    assert len(idx) == len(X) == 200
    return idx, X


IDX, XM = tables()


def ray_frame_points(lm, W, Hh, K_cv, ray):
    """Firmware mpg_mesh_fit inputs: rigid landmark pixels -> rays (lens K, mpgraph convention: K_cv + 0.5) rotated by Rn(ray)."""
    fx, fy, cx, cy = K_cv[0], K_cv[1], K_cv[2] + 0.5, K_cv[3] + 0.5
    u, v = lm[IDX, 0] * W, lm[IDX, 1] * Hh
    r = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], 1)
    q = r @ ray_rotation(ray).T
    m = q[:, :2] / q[:, 2:3]
    uo = np.array([lm[33, 0] * W, lm[263, 0] * W])
    vo = np.array([lm[33, 1] * Hh, lm[263, 1] * Hh])
    ro = np.stack([(uo - cx) / fx, (vo - cy) / fy, np.ones(2)], 1) @ ray_rotation(ray).T
    mo = ro[:, :2] / ro[:, 2:3]
    return m, float(np.linalg.norm(mo[0] - mo[1]))


def fit(m, iod, s, ray):
    X = XM.copy()
    X[:, 2] = X[:, 2].mean() + s * (X[:, 2] - X[:, 2].mean())
    ok, rv, tv = cv2.solvePnP(X, m.astype(np.float64), np.eye(3), None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return np.full((3, 3), np.nan), np.nan
    ok, rv, tv = cv2.solvePnP(X, m.astype(np.float64), np.eye(3), None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    R = cv2.Rodrigues(rv)[0]
    p = X @ R.T + tv.ravel()
    res = np.sqrt(np.mean(np.sum((p[:, :2] / p[:, 2:3] - m) ** 2, 1))) / iod
    return ray_rotation(ray).T @ R, float(res)


def rows_sjtu(p, per_subject=250):
    out = []
    for s, sub, _ in DC.plan(p):
        if s != "sjtugaze":
            continue
        c = np.load(DC.path(s, sub), allow_pickle=False)
        ok = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(c["head_R_truth"].reshape(-1, 9)).all(1) & np.isfinite(c["ray"]).all(1)
        idx = np.flatnonzero(ok)
        if len(idx) > per_subject:
            idx = np.sort(np.random.default_rng([SEED, len(sub), sum(map(ord, sub))]).choice(idx, per_subject, replace=False))
        for i in idx:
            lens = c["lens"][i].astype(np.float64)
            K = np.array([lens[0], lens[1], lens[2] - 0.5, lens[3] - 0.5])
            out.append(dict(sub=str(sub), cam=str(c["camera"][i]), lm=c["lm"][i].astype(np.float64), W=640, H=480, K=K,
                            ray=c["ray"][i].astype(np.float64), Rt=c["head_R_truth"][i].astype(np.float64)))
    return out


def rows_biwi(per_subject=400):
    rec, _ = D.R.load_record(H.FLOAT_SETS["biwi"][0], ["lm", "w", "h", "detected", "K", "head_R"], roles=("open", "tune", "train"))
    sub = rec["subject"].astype(str)
    ok = rec["detected"].astype(bool) & np.isfinite(rec["head_R"]).all((1, 2))
    rng = np.random.default_rng([SEED, 4])
    out = []
    for u in np.unique(sub[ok]):
        m = np.flatnonzero(ok & (sub == u))
        for i in np.sort(rng.choice(m, min(per_subject, len(m)), replace=False)):
            lm = rec["lm"][i].astype(np.float64)
            w, h = float(rec["w"][i]), float(rec["h"][i])
            K = rec["K"][i].astype(np.float64)
            ray = D.ray_from_px((0.5 * (lm[33, :2] + lm[263, :2]) * np.array([w, h]))[None], K[None])[0]
            out.append(dict(sub=u, cam="kinect", lm=lm, W=w, H=h, K=K, ray=ray, Rt=rec["head_R"][i].astype(np.float64)))
    return out


def run(rows, name, check_c=False):
    Rt = np.stack([r["Rt"] for r in rows])
    C, conv = S.head_convention(Rt)
    Rt = Rt @ C
    sub = np.array([r["sub"] for r in rows])
    cam = np.array([r["cam"] for r in rows])
    pts = [ray_frame_points(r["lm"], r["W"], r["H"], r["K"], r["ray"]) for r in rows]
    Rs, res = {}, {}
    for s in SCALES:
        out = [fit(m, iod, s, r["ray"]) for (m, iod), r in zip(pts, rows)]
        Rs[s] = np.stack([o[0] for o in out])
        res[s] = np.array([o[1] for o in out])
    blk = dict(convention=conv, rows=len(rows), per_scale={})
    if check_c:
        Rc = np.stack([H.fits_on(r["lm"], r["W"], r["H"], r["K"], r["ray"])[1] for r in rows[:300]])
        a = H.rot_angle(Rc, Rs[1.0][:300])
        blk["check_vs_firmware_R_fit_deg"] = dict(median=float(np.nanmedian(a)), p95=float(np.nanpercentile(a, 95)))
    for s in SCALES:
        b = dict(all=H.stats(Rs[s], Rt, sub), mean_residual=float(np.nanmean(res[s])))
        if len(np.unique(cam)) > 1:
            b["per_camera"] = {u: H.stats(Rs[s][cam == u], Rt[cam == u], sub[cam == u]) for u in np.unique(cam)}
        blk["per_scale"][str(s)] = b
    # per-subject relief: smallest mean residual over the subject's own frames, no head truth
    pick = {}
    Rsub = np.full_like(Rt, np.nan)
    for u in np.unique(sub):
        mm = sub == u
        sbest = min(SCALES, key=lambda s: np.nanmean(res[s][mm]))
        pick[u] = sbest
        Rsub[mm] = Rs[sbest][mm]
    blk["per_subject_residual_choice"] = dict(scales=pick, all=H.stats(Rsub, Rt, sub))
    if len(np.unique(cam)) > 1:
        blk["per_subject_residual_choice"]["per_camera"] = {u: H.stats(Rsub[cam == u], Rt[cam == u], sub[cam == u]) for u in np.unique(cam)}
    print(name, {s: (round(blk["per_scale"][str(s)]["all"]["yaw"]["gain"], 3), round(blk["per_scale"][str(s)]["all"]["pitch"]["gain"], 3),
                     round(blk["per_scale"][str(s)]["all"]["pitch"]["bias"], 2), round(blk["per_scale"][str(s)]["mean_residual"], 4)) for s in SCALES},
          "per-subject", pick, flush=True)
    return blk


def main():
    p = load_protocol()
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, labels=dict(sjtugaze="host device-path", biwi="host float"),
               sjtugaze=run(rows_sjtu(p), "sjtugaze", check_c=True), biwi=run(rows_biwi(), "biwi", check_c=True))
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
