"""G1.0 fix (d) of ADDENDUM_3B 1.1: a small learned correction of the head rotation, trained and judged on head truth only.

Rows (non-sealed only, as g10_head.py): SJTUgaze device rows (host device-path: every valid row of the 10 train_pool
subjects' amendment-6 caches) and BIWI float rows (host float: every detected open / tune / train row). No gaze label is read.
Base head: the device mesh fit with the real lens on the rigid points (g10_head 'device_meshfit' / 'meshfit_float'), and for
reference MediaPipe's matrix (device_matrix / mp_native). All angles are of the head forward axis in the RAY frame
(Rn(ray) R_cam (0, 0, -1)), so the camera position does not enter.
Correction: ridge from x = [base yaw, base pitch, the 36 non-eye tokens (face contour, nose, chin; gdref TOKEN_SIDE -1) in the
normalised virtual camera of the face ray (token pixel rays rotated by Rn(ray), projected), centred on the outer-corner midpoint
and divided by the outer-corner distance, 72 numbers] to the truth-minus-base yaw and pitch; inputs standardised on the training
rows, lambda by 3-group subject-grouped inner CV (grid 1e-4 .. 1e2 times the mean diagonal), design choice.
Judged: SJTUgaze leave-one-camera-out (train on the other three cameras of SJTUgaze plus BIWI; score the held-out camera),
BIWI held out (train on SJTUgaze only), each also with the subjects split so a scored subject is never in training (SJTUgaze:
LOCO folds also hold out half the subjects by sorted id parity). Reported: yaw / pitch gain, r, bias, MAE, offset-removed MAE.
Writes tools/models/gaze/results/rt3/g10_fix.json.
"""
from __future__ import annotations

import json

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import g10_head as H

OUT = D.WT / "tools/models/gaze/results/rt3/g10_fix.json"
RIGID_TOK = np.flatnonzero(np.asarray(D.SIDE) == -1)
TOK_IDS = D.TOK[RIGID_TOK]
LAMS = 10.0 ** np.arange(-4, 2.5, 1.0)


def virt_tokens(px, K_cv, ray):
    """(n, 478, 2) pixels (OpenCV), K (n, 4), face ray (n, 3) -> (n, 36, 2) normalised virtual-camera tokens / outer distance."""
    fx, fy, cx, cy = (K_cv[:, i][:, None] for i in range(4))
    d = np.stack([(px[..., 0] - cx) / fx, (px[..., 1] - cy) / fy, np.ones(px.shape[:2])], -1)
    q = np.einsum("nij,nkj->nki", ray_rotation(ray), d)
    q = q[..., :2] / q[..., 2:3]
    c = 0.5 * (q[:, 33] + q[:, 263])
    s = np.linalg.norm(q[:, 33] - q[:, 263], axis=-1)
    return (q[:, TOK_IDS] - c[:, None]) / s[:, None, None]


def ray_angles(Rc, ray):
    f = np.einsum("nij,nj->ni", ray_rotation(ray), Rc @ np.array([0.0, 0.0, -1.0]))
    return np.stack(G.yaw_pitch_deg(f), 1)


def sjtu_rows(p):
    pos = H.camera_positions()
    out = []
    for s, sub, _ in DC.plan(p):
        if s != "sjtugaze":
            continue
        c = np.load(DC.path(s, sub), allow_pickle=False)
        ok = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(c["head_R"]).all(1) & np.isfinite(c["head_R_truth"].reshape(-1, 9)).all(1)
        for i in np.flatnonzero(ok):
            lens = c["lens"][i].astype(np.float64)
            K = np.array([lens[0], lens[1], lens[2] - 0.5, lens[3] - 0.5])
            ray = c["ray"][i].astype(np.float64)
            lm = c["lm"][i].astype(np.float64)
            _, Rf = H.fits_on(lm, 640, 480, K, ray)
            px = lm[:, :2] * np.array([640.0, 480.0]) - 0.5
            out.append(dict(sub=str(sub), cam=f"{c['camera'][i]} ({pos.get(str(c['camera'][i]))})", Rb=Rf,
                            Rm=c["head_R"][i].reshape(3, 3).astype(np.float64), Rt=c["head_R_truth"][i].astype(np.float64), px=px, K=K, ray=ray))
    return out


def biwi_rows():
    path = H.FLOAT_SETS["biwi"][0]
    rec, _ = D.R.load_record(path, ["lm", "w", "h", "detected", "K", "matrix", "head_R"], roles=("open", "tune", "train"))
    ok = rec["detected"].astype(bool) & np.isfinite(rec["head_R"]).all((1, 2)) & np.isfinite(rec["matrix"]).all((1, 2))
    out = []
    for i in np.flatnonzero(ok):
        lm = rec["lm"][i].astype(np.float64)
        w, h = float(rec["w"][i]), float(rec["h"][i])
        K = rec["K"][i].astype(np.float64)
        ray = D.ray_from_px((0.5 * (lm[33, :2] + lm[263, :2]) * np.array([w, h]))[None], K[None])[0]
        _, Rf = H.fits_on(lm, w, h, K, ray)
        out.append(dict(sub=str(rec["subject"][i]), cam="kinect", Rb=Rf, Rm=H.matrix_head_cam(rec["matrix"][i], ray),
                        Rt=rec["head_R"][i].astype(np.float64), px=lm[:, :2] * np.array([w, h]), K=K, ray=ray))
    return out


def assemble(rows, set_name):
    Rt = np.stack([r["Rt"] for r in rows])
    C, conv = S.head_convention(Rt)
    Rt = Rt @ C
    ray = np.stack([r["ray"] for r in rows])
    Rb = np.stack([r["Rb"] for r in rows])
    Rm = np.stack([r["Rm"] for r in rows])
    tok = virt_tokens(np.stack([r["px"] for r in rows]), np.stack([r["K"] for r in rows]), ray)
    d = dict(base=ray_angles(Rb, ray), mp=ray_angles(Rm, ray), truth=ray_angles(Rt, ray), tok=tok.reshape(len(rows), -1),
             sub=np.array([f"{set_name}:{r['sub']}" for r in rows]), cam=np.array([r["cam"] for r in rows]),
             set=np.full(len(rows), set_name))
    ok = np.isfinite(d["base"]).all(1) & np.isfinite(d["truth"]).all(1) & np.isfinite(d["tok"]).all(1) & np.isfinite(d["mp"]).all(1)
    return {k: v[ok] for k, v in d.items()}, conv


def X_of(d):
    return np.concatenate([d["base"], d["tok"]], 1)


def fit(d, m, seed=20261205):
    X, Y = X_of(d)[m], (d["truth"] - d["base"])[m]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1)
    subs = np.random.default_rng(seed).permutation(np.unique(d["sub"][m]))
    grp = {s: i % 3 for i, s in enumerate(subs)}
    g = np.array([grp[s] for s in d["sub"][m]])

    def solve(Zt, Yt, lam):
        A = Zt.T @ Zt
        reg = lam * A.diagonal().mean() * np.eye(len(A))
        reg[-1, -1] = 0
        return np.linalg.solve(A + reg, Zt.T @ Yt)

    err = [sum(np.abs(Z[g == q] @ solve(Z[g != q], Y[g != q], lam) - Y[g == q]).mean() for q in range(3)) for lam in LAMS]
    lam = float(LAMS[int(np.argmin(err))])
    return dict(W=solve(Z, Y, lam), mu=mu, sd=sd, lam=lam)


def apply(model, d, m):
    X = X_of(d)[m]
    Z = np.concatenate([(X - model["mu"]) / model["sd"], np.ones((len(X), 1))], 1)
    return d["base"][m] + Z @ model["W"]


def stat(est, tru, sub):
    out = dict(rows=int(len(est)))
    for k, ax in enumerate(("yaw", "pitch")):
        e, t = est[:, k], tru[:, k]
        dd = e - t
        dc = dd.copy()
        for u in np.unique(sub):
            mm = sub == u
            dc[mm] -= dd[mm].mean()
        out[ax] = dict(gain=float(np.polyfit(t, e, 1)[0]), r=float(np.corrcoef(t, e)[0, 1]), bias=float(dd.mean()),
                       mae=float(np.abs(dd).mean()), mae_subject_offset_removed=float(np.abs(dc).mean()))
    return out


def main():
    p = load_protocol()
    sj, conv_s = assemble(sjtu_rows(p), "sjtugaze")
    bw, conv_b = assemble(biwi_rows(), "biwi")
    d = {k: np.concatenate([sj[k], bw[k]]) for k in sj}
    print("rows", len(sj["sub"]), len(bw["sub"]), flush=True)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, conventions=dict(sjtugaze=conv_s, biwi=conv_b), labels=dict(
        sjtugaze="host device-path", biwi="host float"), folds={})
    is_sj = d["set"] == "sjtugaze"
    sj_subs = sorted(set(d["sub"][is_sj].tolist()))
    half = {s: i % 2 for i, s in enumerate(sj_subs)}
    hv = np.array([half.get(s, -1) for s in d["sub"]])
    for cam in sorted(set(d["cam"][is_sj].tolist())):
        for hh in (0, 1):
            te = is_sj & (d["cam"] == cam) & (hv == hh)
            tr = ~(is_sj & (d["cam"] == cam)) & ~(is_sj & (hv == hh))
            mdl = fit(d, tr)
            key = f"loco {cam}"
            blk = res["folds"].setdefault(key, dict(est=[], base=[], mp=[], tru=[], sub=[], lam=[]))
            blk["est"].append(apply(mdl, d, te))
            for k, src in (("base", "base"), ("mp", "mp"), ("tru", "truth"), ("sub", "sub")):
                blk[k].append(d[src][te])
            blk["lam"].append(mdl["lam"])
    te = d["set"] == "biwi"
    mdl = fit(d, is_sj)
    res["folds"]["biwi held out (trained on SJTUgaze)"] = dict(est=[apply(mdl, d, te)], base=[d["base"][te]], mp=[d["mp"][te]],
                                                               tru=[d["truth"][te]], sub=[d["sub"][te]], lam=[mdl["lam"]])
    out = {}
    for key, blk in res["folds"].items():
        cat = {k: np.concatenate(v) if k != "lam" else v for k, v in blk.items()}
        out[key] = dict(lambdas=cat["lam"], corrected=stat(cat["est"], cat["tru"], cat["sub"]),
                        meshfit=stat(cat["base"], cat["tru"], cat["sub"]), mediapipe_matrix=stat(cat["mp"], cat["tru"], cat["sub"]))
        print(key, json.dumps({k: {a: round(v[a]["gain"], 2) for a in ("yaw", "pitch")} for k, v in out[key].items() if k != "lambdas"}), flush=True)
    loco = [k for k in out if k.startswith("loco")]
    allc = {}
    for kind in ("corrected", "meshfit", "mediapipe_matrix"):
        allc[kind] = {f"{ax}_{m}": float(np.mean([out[k][kind][ax][m] for k in loco])) for ax in ("yaw", "pitch")
                      for m in ("gain", "r", "bias", "mae", "mae_subject_offset_removed")}
    res["folds"] = out
    res["sjtugaze_loco_mean_over_cameras"] = allc
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
