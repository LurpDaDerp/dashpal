"""Classical limbus fit on high-resolution originals: a truer iris target for the eye net.

Track S (rt3_irisresp, s_irisresp.json) found that the float FaceLandmarker's iris y follows only 0.1-0.4 of the geometric
eye-in-head pitch. This fits the limbus directly on the dataset originals, with the teacher's (float FaceLandmarker's) lid
contour as an occlusion mask and its iris as the starting point only:

  1. rectify the eye: grey, x along the teacher's corners, PXW crop px per eye width (Columbia read at half resolution,
     2592 px, eye width about 136 px)
  2. visible-eye mask = teacher's 16-point contour polygon, eroded by ERODE * eye width
  3. edge points: rays from the current centre every 3 deg, the largest outward dark -> bright step of the smoothed image in
     [0.6, 1.5] x the current radius, kept only inside the mask
  4. pass 1: free circle, RANSAC (3 points) + least squares -> per subject-eye median radius (radius in original px; the
     Columbia camera distance is fixed, 2 m)
  5. pass 2: circle with that fixed radius, RANSAC (2 points) + Gauss-Newton on the centre; 2 ray iterations
  6. failure: < MIN_IN inliers, inliers not on both the nasal and temporal side, centre moved > 0.6 radius from the
     teacher, or inlier RMS > 0.06 radius
Output per image and eye: centre and 4 edge points (centre +- r along the eye frame's x and y) in the record's normalised
landmark convention, i.e. drop-in replacements for landmarks 468-472 / 473-477.

Response check (Columbia: chin rest, head fixed, so eye-in-head pitch = the target's V, yaw = H): within subject-eye-camera
(P) OLS of iris y (eye widths, eye frame, image down = +) on V+ and V-, and of iris x on H; teacher and fit on the same
eyes; fraction of the geometric 0.00611 eye widths per deg (10.5 mm / 30 mm per rad, estimate).

    .venv-models/bin/python -B tools/models/eye/iris_fit.py --set columbia --role validation [--procs 10]
Writes build_models/eye/irisfit/<set>_<role>.npz and tools/models/eye/results/irisfit_<set>_<role>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools.gaze_eval import adapters as A  # noqa: E402
from build_data import EYE_R, EYE_L, CORNERS, iris_of, eye_frame, subjects_of  # noqa: E402

GEOM = 0.00611
PXW = 120.0           # rectified crop px per eye width
ERODE = 0.015         # mask erosion, eye widths
MIN_IN = 14
ANG = np.deg2rad(np.arange(0, 360, 3.0))
OUT = WT / "build_models/eye/irisfit"
RES = WT / "tools/models/eye/results"


def read_grey(set_name, src):
    """Grey image and its scale relative to the record's (w, h)."""
    if set_name == "columbia":
        g = cv2.imread(str(A.COLUMBIA_ROOT / src), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    else:
        g = cv2.cvtColor(A.read_src(set_name, src), cv2.COLOR_RGB2GRAY)
    if g is None:
        raise FileNotFoundError(src)
    return g


def rectify(g, c, ex, w):
    """Eye-frame crop: crop px (j, i) -> image c + ((j - cx) ex + (i - cy) ey) / PXW * w."""
    W, H = int(1.5 * PXW), int(1.0 * PXW)
    s = w / PXW
    ey = np.array([-ex[1], ex[0]])
    M = np.zeros((2, 3))
    M[:, 0], M[:, 1] = ex * s, ey * s
    M[:, 2] = c - (W / 2) * ex * s - (H / 2) * ey * s
    out = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return out.astype(np.float32), (W, H)


def to_crop(p, c, ex, w, WH):
    ey = np.array([-ex[1], ex[0]])
    d = (p - c) / w * PXW
    return np.stack([d @ ex + WH[0] / 2, d @ ey + WH[1] / 2], -1)


def from_crop(q, c, ex, w, WH):
    ey = np.array([-ex[1], ex[0]])
    u, v = (q[..., 0] - WH[0] / 2) / PXW * w, (q[..., 1] - WH[1] / 2) / PXW * w
    return c + u[..., None] * ex + v[..., None] * ey


def edges(img, mask, c0, r0):
    """Strongest outward dark -> bright step per ray inside the mask."""
    rs = np.linspace(0.6 * r0, 1.5 * r0, 46)
    dx, dy = np.cos(ANG)[:, None], np.sin(ANG)[:, None]
    X = (c0[0] + rs[None] * dx).astype(np.float32)
    Y = (c0[1] + rs[None] * dy).astype(np.float32)
    v = cv2.remap(img, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.remap(mask, X, Y, cv2.INTER_NEAREST, borderValue=0) > 0
    d = np.zeros_like(v)
    d[:, 1:-1] = v[:, 2:] - v[:, :-2]
    ok = m.copy()
    ok[:, 1:-1] &= m[:, 2:] & m[:, :-2]
    ok[:, [0, -1]] = False
    d[~ok] = -1e9
    k = d.argmax(1)
    best = d[np.arange(len(ANG)), k]
    keep = best > max(4.0, 0.25 * np.median(best[best > 0])) if (best > 0).any() else best > 1e9
    return np.stack([X[np.arange(len(ANG)), k], Y[np.arange(len(ANG)), k]], -1)[keep], ANG[keep]


def circ3(p):
    a, b, c = p
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-9:
        return None
    sa, sb, sc = (a ** 2).sum(), (b ** 2).sum(), (c ** 2).sum()
    ux = (sa * (b[1] - c[1]) + sb * (c[1] - a[1]) + sc * (a[1] - b[1])) / d
    uy = (sa * (c[0] - b[0]) + sb * (a[0] - c[0]) + sc * (b[0] - a[0])) / d
    u = np.array([ux, uy])
    return u, float(np.linalg.norm(a - u))


def ransac(P, r_fix, r0, rng, it=200):
    n = len(P)
    if n < MIN_IN:
        return None
    tol = max(1.0, 0.05 * r0)
    best, best_n = None, 0
    for _ in range(it):
        if r_fix is None:
            s = circ3(P[rng.choice(n, 3, replace=False)])
            if s is None or not (0.6 * r0 < s[1] < 1.5 * r0):
                continue
            u, r = s
        else:
            a, b = P[rng.choice(n, 2, replace=False)]
            h = np.linalg.norm(b - a)
            if h < 1e-6 or h > 2 * r_fix:
                continue
            mid, nrm = 0.5 * (a + b), np.array([-(b - a)[1], (b - a)[0]]) / h
            off = np.sqrt(max(r_fix ** 2 - (h / 2) ** 2, 0))
            cands = [mid + off * nrm, mid - off * nrm]
            u = min(cands, key=lambda q: np.linalg.norm(P - q, axis=1).var())
            r = r_fix
        k = (np.abs(np.linalg.norm(P - u, axis=1) - r) < tol).sum()
        if k > best_n:
            best, best_n = (u, r), k
    if best is None:
        return None
    u, r = best
    for _ in range(5):                      # refine on inliers
        dist = np.linalg.norm(P - u, axis=1)
        inl = np.abs(dist - r) < tol
        if inl.sum() < 3:
            return None
        Q = P[inl]
        if r_fix is None:
            Am = np.c_[2 * Q, np.ones(len(Q))]
            sol = np.linalg.lstsq(Am, (Q ** 2).sum(1), rcond=None)[0]
            u = sol[:2]
            r = float(np.sqrt(max(sol[2] + (u ** 2).sum(), 1e-6)))
        else:
            dq = np.linalg.norm(Q - u, axis=1)
            J = (u - Q) / dq[:, None]
            u = u - np.linalg.lstsq(J, dq - r, rcond=None)[0]
    dist = np.linalg.norm(P - u, axis=1)
    inl = np.abs(dist - r) < tol
    return u, r, inl, float(np.sqrt(((dist[inl] - r) ** 2).mean())) if inl.any() else 1e9


def fit_eye(g, lm_px, side, r_fix_px=None, seed=0):
    """-> dict(ok, centre_px, r_px, n_in, rms_r, reason) in image px of g."""
    rng = np.random.default_rng(seed)
    c, ex, w = eye_frame(lm_px, side)
    img, WH = rectify(g, c, ex, w)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    cont = lm_px[EYE_R if side == "R" else EYE_L]
    poly = to_crop(cont[list(range(9)) + list(range(15, 8, -1))], c, ex, w, WH)   # corner, lower lid, corner, upper lid back
    mask = np.zeros((WH[1], WH[0]), np.uint8)
    cv2.fillPoly(mask, [np.round(poly * 4).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
    e = max(1, int(round(ERODE * PXW)))
    mask = cv2.erode(mask, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
    ir = to_crop(iris_of(lm_px, side), c, ex, w, WH)
    c0, r_t = ir[0], float(np.linalg.norm(ir[1:] - ir[0], axis=1).mean())
    r_fix = None if r_fix_px is None else r_fix_px / w * PXW
    cur, r_cur = c0.copy(), (r_t if r_fix is None else r_fix)
    out = None
    for _ in range(2):
        P, ang = edges(img, mask, cur, r_cur)
        out = ransac(P, r_fix, r_cur, rng)
        if out is None:
            return dict(ok=False, reason="few_edges", n_in=int(len(P)))
        cur, r_cur = out[0], out[1]
    u, r, inl, rms = out
    res = dict(ok=True, reason="", n_in=int(inl.sum()), rms_r=rms / r,
               centre_px=from_crop(u, c, ex, w, WH), r_px=r / PXW * w, r_teacher_px=r_t / PXW * w, w_px=w)
    Pin = P[inl] - u
    sides = np.sign(Pin[:, 0])
    if inl.sum() < MIN_IN:
        res.update(ok=False, reason="few_inliers")
    elif (sides > 0).sum() < 3 or (sides < 0).sum() < 3:
        res.update(ok=False, reason="one_sided")
    elif np.linalg.norm(u - c0) > 0.6 * r:
        res.update(ok=False, reason="moved")
    elif rms / r > 0.06:
        res.update(ok=False, reason="rms")
    return res


# ------------------------------------------------------------------------------------------------ workers
_D = {}


def _init(set_name, subjects):
    _D["set"] = set_name
    _D["d"] = A.load(set_name, subjects)


def _work(args):
    i, rfix = args
    d, set_name = _D["d"], _D["set"]
    g = read_grey(set_name, str(d["src"][i]))
    H, W = g.shape
    lm = d["lm"][i]
    lm_px = lm[:, :2] * np.array([W, H])
    out = {}
    for side in ("R", "L"):
        key = f"{d['subject'][i]}:{side}"
        rf = None if rfix is None else rfix.get(key)
        if rfix is not None and rf is None:
            out[side] = dict(ok=False, reason="no_radius")
            continue
        try:
            out[side] = fit_eye(g, lm_px, side, rf, seed=i * 2 + (side == "L"))
        except Exception as ex:  # noqa: BLE001
            out[side] = dict(ok=False, reason=f"error:{type(ex).__name__}")
    return i, (W, H), out


def run_pass(set_name, subjects, rows, rfix, procs):
    with Pool(procs, initializer=_init, initargs=(set_name, subjects)) as pool:
        return list(pool.imap(_work, [(i, rfix) for i in rows], chunksize=8))


def ols_slopes(y, X, grp):
    """Within-group OLS of y on columns of X."""
    Xw, yw = X.copy(), y.copy()
    for gname in np.unique(grp):
        m = grp == gname
        Xw[m] -= Xw[m].mean(0)
        yw[m] -= yw[m].mean()
    return np.linalg.lstsq(Xw, yw, rcond=None)[0]


def response(rec, which, sel):
    """Iris response per degree (eye widths), fraction of geometric. rec: per (row, side) arrays."""
    y = rec[f"{which}_v"][sel]
    x = rec[f"{which}_u"][sel]
    V, Hh = rec["V"][sel], rec["H"][sel]
    grp = rec["grp"][sel]
    b = ols_slopes(y, np.c_[np.maximum(V, 0), np.minimum(V, 0)], grp)
    bx = ols_slopes(x, Hh[:, None], grp)
    return {"rows": int(sel.sum()),
            "iris_y|up (eye widths/deg)": float(b[0]), "iris_y|up frac_geom": float(-b[0] / GEOM),
            "iris_y|down (eye widths/deg)": float(b[1]), "iris_y|down frac_geom": float(-b[1] / GEOM),
            "iris_x|H (eye widths/deg)": float(bx[0]), "iris_x|H frac_geom": float(abs(bx[0]) / GEOM)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="columbia")
    ap.add_argument("--role", default="validation", choices=["validation", "train", "all"])
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="rows per subject (0 = all)")
    a = ap.parse_args()
    subs = (subjects_of(a.set, "validation") + subjects_of(a.set, "train")) if a.role == "all" else subjects_of(a.set, a.role)
    subs = sorted(str(s) for s in subs)
    d = A.load(a.set, subs)
    n = len(d["subject"])
    rows = np.arange(n)
    if a.limit:
        rng = np.random.default_rng(7)
        rows = np.sort(np.concatenate([rng.permutation(np.flatnonzero(d["subject"] == s))[:a.limit] for s in subs]))
    rows = rows[np.isfinite(d["lm"][rows]).all((1, 2)) & (np.abs(d["lm"][rows]).sum((1, 2)) > 0)]
    if a.set == "columbia":                    # chin rest: eye-in-head angles from the file name (..._0P_-10V_-10H.jpg)
        import re
        pvh = np.array([[float(v) for v in re.search(r"_(-?\d+)P_(-?\d+)V_(-?\d+)H", str(sv)).groups()] for sv in d["src"]])
        d["x_P"], d["x_V"], d["x_H"] = pvh[:, 0], pvh[:, 1], pvh[:, 2]
    # pass 1: free radius -> per subject-eye median radius (original-resolution px of the image read)
    p1 = run_pass(a.set, subs, rows, None, a.procs)
    rad = {}
    for i, _, out in p1:
        for side, r in out.items():
            if r["ok"]:
                rad.setdefault(f"{d['subject'][i]}:{side}", []).append(r["r_px"])
    rfix = {k: float(np.median(v)) for k, v in rad.items() if len(v) >= 5}
    p2 = run_pass(a.set, subs, rows, rfix, a.procs)

    nr = len(rows)
    ctr = np.full((nr, 2, 2), np.nan)          # normalised [0, 1] image coords, sides R, L
    rr = np.full((nr, 2), np.nan)
    ok = np.zeros((nr, 2), bool)
    reasons = {}
    for j, (i, (W, H), out) in enumerate(p2):
        for s, side in enumerate(("R", "L")):
            r = out[side]
            reasons[r["reason"] or "ok"] = reasons.get(r["reason"] or "ok", 0) + 1
            if r["ok"]:
                ok[j, s] = True
                ctr[j, s] = r["centre_px"] / np.array([W, H])
                rr[j, s] = r["r_px"] / W
    # response check in each eye's frame (record landmarks, normalised -> record px)
    wr, hr = np.asarray(d["w"])[rows].astype(float), np.asarray(d["h"])[rows].astype(float)
    rec = {k: [] for k in ("fit_u", "fit_v", "teach_u", "teach_v", "V", "H", "grp", "ok", "P", "w", "grp_abs",
                           "abs_fit", "abs_teach", "abs_corner_mid", "abs_nose_tip_1", "abs_bridge_168", "abs_chin_152",
                           "abs_brow_105_334")}
    lm_all = d["lm"][rows]
    for j in range(nr):
        lm_px = lm_all[j, :, :2] * np.array([wr[j], hr[j]])
        for s, side in enumerate(("R", "L")):
            c, ex, w = eye_frame(lm_px, side)
            ey = np.array([-ex[1], ex[0]])
            t = iris_of(lm_px, side)[0]
            f = ctr[j, s] * np.array([wr[j], hr[j]])
            rec["teach_u"].append((t - c) @ ex / w)
            rec["w"].append(w)
            rec["abs_fit"].append(f[1] if ok[j, s] else np.nan)
            rec["abs_teach"].append(t[1])
            rec["abs_corner_mid"].append(c[1])
            rec["abs_nose_tip_1"].append(lm_px[1, 1])
            rec["abs_bridge_168"].append(lm_px[168, 1])
            rec["abs_chin_152"].append(lm_px[152, 1])
            rec["abs_brow_105_334"].append(lm_px[105 if side == "R" else 334, 1])
            rec["grp_abs"].append(f"{d['subject'][rows[j]]}:{side}:{d['x_P'][rows[j]] if 'x_P' in d else ''}:"
                                  f"{d['x_H'][rows[j]] if 'x_H' in d else ''}")
            rec["teach_v"].append((t - c) @ ey / w)
            rec["fit_u"].append((f - c) @ ex / w if ok[j, s] else np.nan)
            rec["fit_v"].append((f - c) @ ey / w if ok[j, s] else np.nan)
            rec["ok"].append(ok[j, s])
            rec["V"].append(float(d["x_V"][rows[j]]) if "x_V" in d else np.nan)
            rec["H"].append(float(d["x_H"][rows[j]]) if "x_H" in d else np.nan)
            rec["P"].append(float(d["x_P"][rows[j]]) if "x_P" in d else np.nan)
            rec["grp"].append(f"{d['subject'][rows[j]]}:{side}:{d['x_P'][rows[j]] if 'x_P' in d else ''}")
    rec = {k: np.asarray(v) for k, v in rec.items()}
    res = {"what": "classical limbus fit (iris_fit.py), response check", "set": a.set, "role": a.role,
           "subjects": subs, "label": "host float (classical fit on dataset originals) vs host float (teacher)",
           "geometric_eye_widths_per_deg": GEOM, "eyes": int(2 * nr), "fit_ok_share": float(ok.mean()),
           "reasons": reasons, "radius_px_per_subject_eye": rfix,
           "radius_over_teacher_median": float(np.nanmedian([r["r_px"] / r["r_teacher_px"] for _, _, o in p1
                                                              for r in o.values() if r["ok"]] or [np.nan]))}
    if np.isfinite(rec["V"]).any():
        both = rec["ok"]
        res["response"] = {}
        for name, sel in (("all P", both), ("|P| <= 15", both & (np.abs(rec["P"]) <= 15))):
            res["response"][name] = {"teacher (host float)": response(rec, "teach", sel),
                                     "classical fit (host float)": response(rec, "fit", sel)}
        res["response"]["teacher on all eyes (host float)"] = response(rec, "teach", np.ones(len(both), bool))
        dv = (rec["fit_v"] - rec["teach_v"])[both]
        du = (rec["fit_u"] - rec["teach_u"])[both]
        # head on a chin rest: image y of each point (no eye frame), within subject-eye-P-H, in eye widths of the group
        absr = {}
        for k in [k for k in rec if k.startswith("abs_")]:
            y, X = rec[k][both].astype(float).copy(), np.c_[np.maximum(rec["V"], 0), np.minimum(rec["V"], 0)][both]
            g, ww = rec["grp_abs"][both], rec["w"][both]
            for gname in np.unique(g):
                m = g == gname
                y[m] = (y[m] - y[m].mean()) / np.median(ww[m])
                X[m] -= X[m].mean(0)
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            absr[k[4:]] = {"up frac_geom": float(-b[0] / GEOM), "down frac_geom": float(-b[1] / GEOM)}
        res["response"]["absolute image y, head on chin rest (host float)"] = absr
        res["fit_minus_teacher_eye_widths"] = {"v_median": float(np.median(dv)), "v_mad": float(np.median(np.abs(dv - np.median(dv)))),
                                               "u_median": float(np.median(du)), "u_mad": float(np.median(np.abs(du - np.median(du))))}
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{a.set}_{a.role}.npz", row_index=np.asarray(d["row_index"])[rows], rows=rows,
                        subject=np.asarray(d["subject"])[rows].astype(str), src=np.asarray(d["src"])[rows].astype(str),
                        centre=ctr, radius=rr, ok=ok)
    (RES / f"irisfit_{a.set}_{a.role}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "radius_px_per_subject_eye"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
