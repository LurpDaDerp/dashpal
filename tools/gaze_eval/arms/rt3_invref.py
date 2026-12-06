"""Run-through 3, gaze-invariant reference check (dashpal-2c item after the F4a limbus finding: MediaPipe's eye corners, bridge and
brows move 40-80 % with vertical gaze, so iris-against-corners loses most of the vertical signal).

1. Rigid sets for the head fit (g10_relief's fit: 200 rigid vertices of mpg_rigid_mesh_mm, ray-frame PnP, relief s about the model's
   z centroid):
     current  all 200 (includes the four eye corners 33/133/263/362 and the nose bridge / dorsum 168, 6, 197, 195; no brow, lid, lip
              or chin vertex is in the table);
     clean    canonical y below the under-eye line (y > Y_CUT mm, the model's y points down; corners at y -26) or lateral contour
              (|x| > X_LAT mm and y > Y_LAT): nose lower half and base, cheeks, upper-lip area, jaw-side contour (design choice).
   Per-vertex check: image y (device principal point removed, i.e. undoing the render's per-row similarity) per degree of gaze pitch on head-still Columbia (host device-path, within subject x camera), as a
   fraction of geometric, sign so that the iris is positive.
   Head pitch per degree of gaze pitch on Columbia (head still, within subject x camera; 0 for a clean set), per set and front.
   Head-truth gains on SJTUgaze (device rows) and BIWI (float rows) with the s sweep, per set (g10_relief.run).
   Mouth opening (|lm13 - lm14| / |lm10 - lm152|): head-pitch error against it (SJTUgaze, head truth, within subject).
2. Iris references, per eye, vertical component in head-frame eye widths:
     corner   iris - observed corner midpoint, in-plane solve with the current fit, / observed corner distance (rt3_feats iris_plane);
     absolute iris y in the camera (device principal point removed) / image corner distance: the head-still floor (Columbia only
              meaningful; no head reference at all);
     global_lowT  as global, rotation from the current fit, translation re-solved from the lower-face vertices alone (low_set);
     global_<set>  iris - the canonical eyeball centre projected by that set's rigid fit (corner midpoint + 0.35 eye widths behind,
              rt3_feats' physiological default), in-plane solve, x depth, / canonical eye width (26.6 mm);
     local_sim / local_aff  per eye, a 2-D similarity / affine map from canonical (x, y) of the eye's LOCAL_N nearest clean vertices
              on its side (nose side and base, cheekbone, contour beside the eye; never brow, lid, corner or bridge) to the observed
              ray-frame points; the iris is mapped back to the canonical frame and taken against the canonical eyeball centre.
   Upper lid (mean of 5 upper-lid points) against the same references (corner line for 'corner').
   Response = within-group OLS (group = subject-eye x camera on Columbia, subject-eye on SJTUgaze) on eye-in-head pitch, split up /
   down; eye-in-head pitch = label pitch (Columbia, head still) or label in the head-truth frame (SJTUgaze). Reported: fraction of
   geometric (10.5 mm / 30 mm -> 0.0061 eye widths per deg, estimate), within-group noise in degrees (residual SD / slope; the
   per-person offset removed, i.e. what the no-label baseline sees), the per-group offset SD in degrees (the per-person bias the
   reference carries), and noise with a single offset per set.
   Point sources: shipped 256 front (mesh points; eye-net points), R192 front (R192 points; eye-net points on R192 corners); head fit
   on the front's mesh points. Eye-net points are absolute image positions (crop origin + output).
Writes tools/models/gaze/results/rt3/invref.json. Labels: host device-path (Columbia, SJTUgaze), host float (BIWI).

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_invref
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import g10_relief as RL
from tools.gaze_eval.arms import rt3_feats as F
from tools.gaze_eval.arms import rt3_g1 as G1

OUT = D.WT / "tools/models/gaze/results/rt3/invref.json"
PREP = D.WT / "build_models/gaze/rt3/g1b_prep.npz"
R192 = D.WT / "build_models/gaze/rt3/feats_r192.npz"
GEOM = 10.5 / 30.0 * np.pi / 180
RELIEF = 0.9
Y_CUT, X_LAT, Y_LAT = -12.0, 62.0, -40.0
LOCAL_N = 12
IDX, XM0 = RL.IDX.copy(), RL.XM.copy()
POS = {int(i): k for k, i in enumerate(IDX)}
ZC = XM0[:, 2].mean()
CORN = ((33, 133), (263, 362))
WE_C = float(np.linalg.norm(XM0[POS[33]] - XM0[POS[133]]))
CEN = [0.5 * (XM0[POS[a]] + XM0[POS[b]]) + np.array([0, 0, F.EYE_C * WE_C]) for a, b in CORN]   # model z points into the head


def sets():
    x, y = XM0[:, 0], XM0[:, 1]
    clean = (y > Y_CUT) | ((np.abs(x) > X_LAT) & (y > Y_LAT))
    return {"current": np.ones(len(IDX), bool), "clean": clean}


def model(s):
    X = XM0.copy()
    X[:, 2] = ZC + s * (X[:, 2] - ZC)
    return X


def low_set():
    """Lower-face vertices for the translation anchor: canonical y > 8 mm, |x| < 22 mm (nose tip and base, nostrils, upper-lip
    area; no chin or lower lip, which mouth opening moves; design choice)."""
    return (XM0[:, 1] > 8) & (np.abs(XM0[:, 0]) < 22)


def t_given_r(X, m, R):
    """Translation of the projection given R: (R X + t)_xy = m (R X + t)_z, linear least squares."""
    q = X @ R.T
    A = np.zeros((2 * len(X), 3))
    A[0::2, 0], A[1::2, 1] = 1, 1
    A[0::2, 2], A[1::2, 2] = -m[:, 0], -m[:, 1]
    b = np.empty(2 * len(X))
    b[0::2] = m[:, 0] * q[:, 2] - q[:, 0]
    b[1::2] = m[:, 1] * q[:, 2] - q[:, 1]
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_rt(lm, W, H, K, ray, sel, s=RELIEF, low=None):
    """Ray-frame PnP on the selected rigid vertices -> R (ray frame), t (model mm), as g10_relief.fit. With `low`, t is re-solved
    from the low vertices alone given that R (rotation from the full set, translation anchored on the lower face)."""
    X = model(s)
    n = len(lm)
    Rr, tt = np.full((n, 3, 3), np.nan), np.full((n, 3), np.nan)
    for i in range(n):
        if not (np.isfinite(lm[i]).all() and np.isfinite(ray[i]).all()):
            continue
        m, _ = RL.ray_frame_points(lm[i], W, H, K[i] - np.array([0, 0, 0.5, 0.5]), ray[i])
        m = m[sel]
        ok, rv, tv = cv2.solvePnP(X[sel], m.astype(np.float64), np.eye(3), None, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            continue
        ok, rv, tv = cv2.solvePnP(X[sel], m.astype(np.float64), np.eye(3), None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        Rr[i], tt[i] = cv2.Rodrigues(rv)[0], tv.ravel()
        if low is not None:
            mf, _ = RL.ray_frame_points(lm[i], W, H, K[i] - np.array([0, 0, 0.5, 0.5]), ray[i])
            tt[i] = t_given_r(X[low], mf[low], Rr[i])
    return Rr, tt


def head_pitch_yaw(Rr, ray):
    f = -np.einsum("nji,nj->ni", ray_rotation(ray), Rr[:, :, 2])        # face normal (towards the camera), camera frame
    return G.yaw_pitch_deg(f)


def demean(v, grp):
    out = v.astype(np.float64).copy()
    for u in np.unique(grp):
        m = grp == u
        out[m] -= out[m].mean(0)
    return out


def slope(y, x, grp):
    m = np.isfinite(y) & np.isfinite(x)
    yd, xd = demean(y[m], grp[m]), demean(x[m], grp[m])
    return float((xd * yd).sum() / (xd * xd).sum())


def response(y, th, grp, sign=1.0):
    """Within-group piecewise OLS of y on th (deg) -> fraction of geometric up / down / all, noise and offset SD in degrees."""
    m = np.isfinite(y) & np.isfinite(th)
    y, th, grp = y[m] * sign, th[m], grp[m]
    up, dn = np.maximum(th, 0), np.minimum(th, 0)
    Xd = np.stack([demean(up, grp), demean(dn, grp)], 1)
    yd = demean(y, grp)
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    b1 = float((demean(th, grp) * yd).sum() / (demean(th, grp) ** 2).sum())
    res = yd - Xd @ b
    off = np.array([(y[grp == u] - b1 * th[grp == u]).mean() for u in np.unique(grp)])
    res1 = (y - b1 * th) - (y - b1 * th).mean()
    return dict(rows=int(m.sum()), groups=int(len(off)), frac_up=round(b[0] / GEOM, 3), frac_down=round(b[1] / GEOM, 3),
                frac_all=round(b1 / GEOM, 3), noise_within_deg=round(float(res.std() / abs(b1)), 2),
                offset_sd_deg=round(float(off.std() / abs(b1)), 2), noise_single_offset_deg=round(float(res1.std() / abs(b1)), 2))


def sim_fit(src, dst, affine=False):
    """Least-squares 2-D similarity (or affine) src -> dst, per row: src (k, 2), dst (n, k, 2) -> A (n, 2, 2), b (n, 2)."""
    n = len(dst)
    A, b = np.full((n, 2, 2), np.nan), np.full((n, 2), np.nan)
    sc = src - src.mean(0)
    for i in range(n):
        d = dst[i]
        if not np.isfinite(d).all():
            continue
        dc = d - d.mean(0)
        if affine:
            M = np.linalg.lstsq(sc, dc, rcond=None)[0].T
        else:
            a = (sc * dc).sum() / (sc * sc).sum()
            c = (sc[:, 0] * dc[:, 1] - sc[:, 1] * dc[:, 0]).sum() / (sc * sc).sum()
            M = np.array([[a, -c], [c, a]])
        A[i], b[i] = M, d.mean(0) - M @ src.mean(0)
    return A, b


def local_sets(clean):
    out = []
    for k, (a, c) in enumerate(CORN):
        cx = 0.5 * (XM0[POS[a], :2] + XM0[POS[c], :2])
        side = np.sign(cx[0])
        cand = np.flatnonzero(clean & (side * XM0[:, 0] >= 0))
        dd = np.linalg.norm(XM0[cand, :2] - cx, axis=1)
        out.append(cand[np.argsort(dd)[:LOCAL_N]])
    return out


def measures(lm_pts, lm_mesh, K, ray, fits, loc):
    """Per eye (n, 2) vertical iris and upper-lid measures for each reference."""
    n = len(lm_pts)
    W = np.full(n, 640.0)
    H = np.full(n, 480.0)
    P = F.ray_points(lm_pts, W, H, K, ray)
    Pm = F.ray_points(lm_mesh, W, H, K, ray)
    out = {}
    Rc = fits["current"][0]
    for k, e in enumerate(F.EYES):
        iris = P[:, e["iris"][0], :2]
        lid = P[:, e["upper"], :2].mean(1)
        oq = 0.5 * (P[:, e["outer"], :2] + P[:, e["inner"], :2])
        A2 = Rc[:, :2, :2]
        wd = np.linalg.solve(A2, (P[:, e["outer"], :2] - P[:, e["inner"], :2])[..., None])[..., 0]
        we = np.linalg.norm(wd, axis=-1)
        sv = lambda d, A: np.linalg.solve(A, d[..., None])[..., 0]  # noqa: E731
        ci = sv(iris - oq, A2)[:, 1] / we
        # upper lid against the corner line (head-frame y at the lid's x)
        po, pi_ = sv(P[:, e["outer"], :2] - oq, A2), sv(P[:, e["inner"], :2] - oq, A2)
        pl = sv(lid - oq, A2)
        a = (pl[:, 0] - po[:, 0]) / (pi_[:, 0] - po[:, 0] + 1e-12)
        cl = (pl[:, 1] - (po[:, 1] + a * (pi_[:, 1] - po[:, 1]))) / we
        out.setdefault("corner|iris", []).append(ci)
        yabs = (lm_pts[:, e["iris"][0], 1] * 480 - K[:, 3]) / np.linalg.norm((lm_pts[:, e["outer"], :2] - lm_pts[:, e["inner"], :2]) * [640, 480], axis=1)
        out.setdefault("absolute|iris", []).append(yabs)
        out.setdefault("corner|lid", []).append(cl)
        for nm, (Rr, tt) in fits.items():
            Xc = CEN[k].copy()
            Xc[2] = ZC + RELIEF * (Xc[2] - ZC)
            p = np.einsum("nij,j->ni", Rr, Xc) + tt
            pc = p[:, :2] / p[:, 2:3]
            A2s = Rr[:, :2, :2]
            out.setdefault(f"global_{nm}|iris", []).append(sv(iris - pc, A2s)[:, 1] * p[:, 2] / WE_C)
            out.setdefault(f"global_{nm}|lid", []).append(sv(lid - pc, A2s)[:, 1] * p[:, 2] / WE_C)
        for nm, aff in (("local_sim", False), ("local_aff", True)):
            A, b = sim_fit(XM0[loc[k], :2], Pm[:, IDX[loc[k]], :2], aff)
            inv = np.linalg.inv(np.where(np.isfinite(A), A, np.eye(2)))
            c_i = np.einsum("nij,nj->ni", inv, iris - b)
            c_l = np.einsum("nij,nj->ni", inv, lid - b)
            bad = ~np.isfinite(A).all((1, 2))
            vi, vl = (c_i[:, 1] - CEN[k][1]) / WE_C, (c_l[:, 1] - CEN[k][1]) / WE_C
            vi[bad], vl[bad] = np.nan, np.nan
            out.setdefault(f"{nm}|iris", []).append(vi)
            out.setdefault(f"{nm}|lid", []).append(vl)
    return {k: np.stack(v, 1) for k, v in out.items()}


def main():
    p = load_protocol()
    rs = sets()
    t = G1.load("mesh")["device"]
    z = np.load(PREP, allow_pickle=False)
    r = np.load(R192, allow_pickle=False)
    assert (r["row_index"] == t["row_index"]).all() and (r["subject"].astype(str) == t["subject"].astype(str)).all()
    sets_ = t["set"].astype(str)
    sub = t["subject"].astype(str)
    cam = t["camera"].astype(str)
    lab = t["label"].astype(np.float64)
    K = z["K_dev"].astype(np.float64)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, labels=dict(columbia="host device-path", sjtugaze="host device-path", biwi="host float"),
               rigid_sets={k: dict(n=int(v.sum()), excluded=[int(i) for i in IDX[~v]]) for k, v in rs.items()},
               canonical_eye_width_mm=round(WE_C, 2), geometric_eye_widths_per_deg=round(GEOM, 5))
    loc = local_sets(rs["clean"])
    res["local_vertices"] = [[int(IDX[i]) for i in l] for l in loc]
    print("rigid", {k: int(v.sum()) for k, v in rs.items()}, "local", res["local_vertices"], flush=True)
    col = sets_ == "columbia"
    sj = sets_ == "sjtugaze"
    yl, pl = G.yaw_pitch_deg(lab)
    # --- per-vertex response, Columbia, shipped mesh (image y / image eye width per deg of gaze pitch)
    lm = z["lm_dev"].astype(np.float64)
    ic = np.flatnonzero(col & np.isfinite(lm).all((1, 2)))
    gc = np.char.add(sub[ic], cam[ic])
    ew = 0.5 * (np.linalg.norm((lm[ic, 33, :2] - lm[ic, 133, :2]) * [640, 480], axis=1)
                + np.linalg.norm((lm[ic, 263, :2] - lm[ic, 362, :2]) * [640, 480], axis=1))
    yv = lambda j: (lm[ic, j, 1] * 480 - K[ic, 3]) / ew  # noqa: E731  (device principal point removed: the render's per-row shift)
    s_iris = slope(0.5 * (yv(468) + yv(473)), pl[ic], gc)
    sg = np.sign(s_iris)
    named = {"iris_abs": [468, 473], "corner_mid": [33, 133, 263, 362], "bridge_168": [168], "brow_105_334": [105, 334], "nose_tip_1": [1],
             "subnasale_2": [2], "chin_152": [152], "cheek_50_280": [50, 280], "contour_234_454": [234, 454], "upper_lip_0": [0]}
    res["vertex_response_columbia_mesh"] = dict(
        named={k: round(sg * slope(np.mean([yv(j) for j in v], 0), pl[ic], gc) / GEOM, 3) for k, v in named.items()},
        rigid={int(i): round(sg * slope(yv(int(i)), pl[ic], gc) / GEOM, 3) for i in IDX})
    vr = np.array([res["vertex_response_columbia_mesh"]["rigid"][int(i)] for i in IDX])
    res["vertex_response_columbia_mesh"]["summary"] = {k: dict(mean=round(float(vr[v].mean()), 3), p90_abs=round(float(np.percentile(np.abs(vr[v]), 90)), 3))
                                                      for k, v in dict(current=rs["current"], clean=rs["clean"], excluded=~rs["clean"]).items()}
    print("vertex", res["vertex_response_columbia_mesh"]["named"], res["vertex_response_columbia_mesh"]["summary"], flush=True)
    # --- fits per front and set on Columbia + SJTUgaze rows
    rows = np.flatnonzero(col | sj)
    fronts = dict(shipped=dict(mesh=z["lm_dev"], eyenet=z["lm_en"], ray=t["ray_used"], ok=np.ones(len(sub), bool)),
                  r192=dict(mesh=r["lm_r"], eyenet=r["lm_e"], ray=r["ray_used"], ok=r["ok"].astype(bool)))
    Rt = t["Rt"].astype(np.float64)
    sj = sj & np.isfinite(Rt.reshape(-1, 9)).all(1)
    rows = np.flatnonzero(col | sj)
    C, conv = S.head_convention(Rt[sj])
    th = np.full(len(sub), np.nan)
    th[col] = pl[col]
    e_sj = np.einsum("nji,nj->ni", Rt[sj] @ C, lab[sj])
    th[sj] = G.yaw_pitch_deg(e_sj)[1]
    res["head_truth_convention_sjtugaze"] = str(conv)
    mo = np.linalg.norm((z["lm_dev"][:, 13, :2] - z["lm_dev"][:, 14, :2]) * [640, 480], axis=1) / \
        np.linalg.norm((z["lm_dev"][:, 10, :2] - z["lm_dev"][:, 152, :2]) * [640, 480], axis=1)
    res["fronts"] = {}
    for fn, f in fronts.items():
        ok = f["ok"][rows] & np.isfinite(f["mesh"][rows]).all((1, 2)) & np.isfinite(f["eyenet"][rows]).all((1, 2))
        ii = rows[ok]
        fits = {nm: fit_rt(f["mesh"][ii].astype(np.float64), 640.0, 480.0, K[ii], f["ray"][ii].astype(np.float64), sel) for nm, sel in rs.items()}
        fits["lowT"] = fit_rt(f["mesh"][ii].astype(np.float64), 640.0, 480.0, K[ii], f["ray"][ii].astype(np.float64), rs["current"], low=low_set())
        blk = dict(rows=int(len(ii)), head_vs_gaze_columbia={}, mouth={}, response={})
        c_ = col[ii]
        gcol = np.char.add(sub[ii][c_], cam[ii][c_])
        for nm, (Rr, tt) in fits.items():
            if nm == "lowT":
                continue
            hy, hp = head_pitch_yaw(Rr, f["ray"][ii].astype(np.float64))
            blk["head_vs_gaze_columbia"][nm] = dict(head_pitch_per_gaze_pitch=round(slope(hp[c_], pl[ii][c_], gcol), 3),
                                                   head_yaw_per_gaze_yaw=round(slope(hy[c_], yl[ii][c_], gcol), 3),
                                                   head_pitch_per_gaze_yaw=round(slope(hp[c_], yl[ii][c_], gcol), 3))
            # mouth opening: head pitch error vs truth (SJTUgaze, within subject) and head pitch (Columbia, within subject x camera)
            s_ = sj[ii]
            Rc_cam = np.einsum("nji,njk->nik", ray_rotation(f["ray"][ii][s_].astype(np.float64)), Rr[s_])
            ft = -(Rt[ii][s_] @ C)[:, :, 2]
            fh = -Rc_cam[:, :, 2]
            perr = G.yaw_pitch_deg(fh)[1] - G.yaw_pitch_deg(ft)[1]
            blk["mouth"][nm] = dict(sjtugaze_pitch_err_per_opening=round(slope(perr, mo[ii][s_], sub[ii][s_]), 2),
                                    columbia_head_pitch_per_opening=round(slope(hp[c_], mo[ii][c_], gcol), 2))
        blk["mouth"]["opening_share_gt_0.05"] = dict(sjtugaze=round(float((mo[ii][sj[ii]] > 0.05).mean()), 3),
                                                     columbia=round(float((mo[ii][c_] > 0.05).mean()), 3))
        for pn in ("mesh", "eyenet"):
            M = measures(f[pn][ii].astype(np.float64), f["mesh"][ii].astype(np.float64), K[ii], f["ray"][ii].astype(np.float64), fits, loc)
            for setn, msk in (("columbia", col[ii]), ("sjtugaze", sj[ii])):
                grp = np.char.add(sub[ii][msk], cam[ii][msk]) if setn == "columbia" else sub[ii][msk]
                out = {}
                for key, v in M.items():
                    y = v[msk].reshape(-1)
                    g2 = np.concatenate([np.char.add(grp, "|R"), np.char.add(grp, "|L")]).reshape(2, -1).T.reshape(-1)
                    thx = np.repeat(th[ii][msk], 2)
                    sgn = np.sign(slope(M["corner|iris"][msk].reshape(-1), thx, g2)) if key.endswith("iris") else 1.0
                    out[key] = response(y, thx, g2, sgn if key.endswith("iris") else np.sign(slope(y, thx, g2)))
                blk["response"][f"{pn}|{setn}"] = out
                print(fn, pn, setn, {k: (v["frac_up"], v["frac_down"], v["noise_within_deg"], v["offset_sd_deg"]) for k, v in out.items()}, flush=True)
        print(fn, "head", blk["head_vs_gaze_columbia"], "mouth", blk["mouth"], flush=True)
        res["fronts"][fn] = blk
    if "--reuse-head" in sys.argv and OUT.exists():
        res["head_truth"] = json.loads(OUT.read_text())["head_truth"]
        OUT.write_text(json.dumps(res, indent=1) + "\n")
        return
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    # --- head-truth gains, s sweep, per rigid set (shipped landmarks)
    RL.SCALES = (0.8, 0.9, 1.0)
    rsj, rbi = RL.rows_sjtu(p), RL.rows_biwi()
    res["head_truth"] = {}
    for nm, sel in rs.items():
        RL.IDX, RL.XM = IDX[sel], XM0[sel]
        res["head_truth"][nm] = dict(sjtugaze=RL.run(rsj, f"sjtugaze {nm}"), biwi=RL.run(rbi, f"biwi {nm}"))
    RL.IDX, RL.XM = IDX, XM0
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
