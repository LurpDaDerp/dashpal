"""Copied from gaze-deploy bench/deviation.py (deviation cells: half-axis gain, residual spread, MDD), bench/geom.py and bench/realeval.py (spherical median, Q, unit). Unchanged maths. Only open and tune rows reach this code."""
from __future__ import annotations

import numpy as np

from .geometry import ray_rotation, vec_to_angles

FWD = np.array([0.0, 0.0, -1.0])


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def ang_rad(a, b):
    """Angle (rad) between unit vectors, accurate near 0 (atan2 of |a x b| and a.b)."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))

def _smedian(X, init=None, tol=1e-9, maxit=200):
    """Spherical (geometric) median of unit vectors X (n, 3): Weiszfeld, start at the normalised mean (or init), c <- normalise(sum w_i x_i), w_i = 1 / max(angle(c, x_i), 1e-6 rad), until the change is below tol rad or maxit iterations. Returns (c, iterations)."""
    X = np.asarray(X, dtype=np.float64)
    c = unit(X.sum(0)) if init is None else unit(init)
    for it in range(1, maxit + 1):
        w = 1.0 / np.maximum(ang_rad(X, c[None]), 1e-6)
        cn = unit(w @ X)
        ch = 2.0 * np.arcsin(min(1.0, np.linalg.norm(cn - c) / 2.0))
        c = cn
        if ch < tol:
            break
    return c, it


def Q(c):
    """Roll-free rotation that takes c to (0, 0, -1): ray_rotation(-c)."""
    return ray_rotation(-np.asarray(c, dtype=np.float64))


def smedian(X) -> np.ndarray:
    """Spherical median (Weiszfeld, bench/realeval.smedian) of unit vectors X (n, 3) -> (3,)."""
    return _smedian(np.asarray(X, np.float64))[0]


def dev_angles(g, c):
    """(dyaw, dpitch) in degrees of d = Q(c) g. g (n, 3); c (3,) or (n, 3)."""
    g = unit(g)
    c = np.asarray(c, np.float64)
    if c.ndim == 1:
        d = g @ Q(c).T
    else:
        d = np.einsum("nij,nj->ni", Q(unit(c)), g)
    return vec_to_angles(d)


def unit_index(units):
    """(unique unit names, index of each row)."""
    names, idx = np.unique(np.asarray(units).astype(str), return_inverse=True)
    return names, idx


def unit_centres(X, valid, uidx, n_units):
    """Spherical median per unit over its valid rows -> (n_units, 3); NaN where a unit has no valid row."""
    C = np.full((n_units, 3), np.nan)
    order = np.argsort(uidx, kind="stable")
    sorted_u = uidx[order]
    starts = np.searchsorted(sorted_u, np.arange(n_units))
    ends = np.searchsorted(sorted_u, np.arange(n_units), side="right")
    for u in range(n_units):
        rows = order[starts[u]:ends[u]]
        rows = rows[valid[rows]]
        if len(rows):
            C[u] = smedian(X[rows])
    return C


def deviations_by_unit(X, valid, uidx, C):
    """(dyaw, dpitch) of every valid row against its unit's centre C[uidx]; NaN elsewhere (or where the centre is NaN)."""
    n = len(X)
    dy = np.full(n, np.nan)
    dp = np.full(n, np.nan)
    ok = valid & np.isfinite(C[uidx]).all(1)
    if ok.any():
        dy[ok], dp[ok] = dev_angles(X[ok], C[uidx[ok]])
    return dy, dp


SUPPORT_MIN_POS = 300
SUPPORT_MIN_SUBJ = 10
SIGMA_MIN_FRAMES = 200
SIGMA_MIN_SUBJ = 10
SIGMA_MIN_UNIT_FRAMES = 5
MDD_CAP = 90.0
Z_MDD = 2.93            # z_0.95 + z_0.90
COVERAGE_MIN = 0.5
POS_LO, POS_HI, OTHER_MAX = 10.0, 40.0, 10.0       # positive frames (support)
HALF_LO, HALF_HI, HALF_OTHER = 5.0, 40.0, 10.0      # half-axis gain frames
ANCHOR = 3.0                                        # near-centre anchor frames (both axes)
SIGMA_BOX = 10.0                                    # residual-spread frames (both axes)
MAD_K = 1.4826
DIRS = {"left": ("yaw", 1.0), "right": ("yaw", -1.0), "up": ("pitch", 1.0), "down": ("pitch", -1.0)}


# ----------------------------------------------------------------------------- within-unit statistics

def _compact(u):
    names, inv = np.unique(u, return_inverse=True)
    return inv, len(names)


def demean(x, u):
    """x minus its unit mean (u = compact unit index)."""
    n = np.bincount(u)
    s = np.bincount(u, weights=x, minlength=len(n))
    return x - (s / np.maximum(n, 1))[u]


def within_ols(x, y, u):
    """Pooled within-unit OLS slope of y on x (free intercept per unit) and pooled within-unit Pearson r."""
    if len(x) == 0:
        return dict(slope=None, r=None, n=0, n_units=0)
    uc, nu = _compact(u)
    xd, yd = demean(x, uc), demean(y, uc)
    sxx, sxy, syy = float(xd @ xd), float(xd @ yd), float(yd @ yd)
    cnt = np.bincount(uc)
    out = dict(n=int(len(x)), n_units=int((cnt >= 2).sum()))
    out["slope"] = sxy / sxx if sxx > 0 else None
    out["r"] = sxy / np.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None
    return out


def gain_matrix(dyl, dpl, dyp, dpp, u):
    """Pooled within-unit OLS of (dyaw_pred, dpitch_pred) on (dyaw_label, dpitch_label): G[i, j] = d pred_i / d label_j (i, j in yaw, pitch)."""
    if len(dyl) < 3:
        return dict(G=None, n=int(len(dyl)))
    uc, _ = _compact(u)
    X = np.stack([demean(dyl, uc), demean(dpl, uc)], 1)
    Y = np.stack([demean(dyp, uc), demean(dpp, uc)], 1)
    XtX = X.T @ X
    if np.linalg.matrix_rank(XtX) < 2:
        return dict(G=None, n=int(len(dyl)), note="label deviations span one axis only")
    B = np.linalg.solve(XtX, X.T @ Y)
    G = B.T
    ry = within_ols(dyl, dyp, u)["r"]
    rp = within_ols(dpl, dpp, u)["r"]
    return dict(G=G.tolist(), gain_yaw=float(G[0, 0]), gain_pitch=float(G[1, 1]), cross_yaw_from_pitch=float(G[0, 1]),
                cross_pitch_from_yaw=float(G[1, 0]), r_yaw=ry, r_pitch=rp, n=int(len(dyl)))


def unit_median(x, u):
    """Median of x per unit (u = compact index) -> array indexed by unit."""
    order = np.argsort(u, kind="stable")
    us = u[order]
    starts = np.r_[0, np.flatnonzero(np.diff(us)) + 1]
    meds = np.full(int(u.max()) + 1 if len(u) else 0, np.nan)
    for a, b in zip(starts, np.r_[starts[1:], len(us)]):
        meds[us[a]] = np.median(x[order[a:b]])
    return meds


def residual_spread(l, p, u, subj):
    """sigma = 1.4826 MAD of r = p - a_u - g l, g = within-unit OLS gain on these frames, a_u = unit median of p - g l; units with fewer than 5 frames dropped first."""
    uc, _ = _compact(u)
    cnt = np.bincount(uc)
    keep = cnt[uc] >= SIGMA_MIN_UNIT_FRAMES
    l, p, u, subj = l[keep], p[keep], u[keep], subj[keep]
    out = dict(n=int(len(l)), n_subjects=int(len(np.unique(subj))), n_units=int(len(np.unique(u))))
    if len(l) < 2:
        out.update(sigma=None, g_hat=None)
        return out
    w = within_ols(l, p, u)
    g = w["slope"] if w["slope"] is not None else 0.0
    uc, _ = _compact(u)
    a = unit_median(p - g * l, uc)
    r = p - a[uc] - g * l
    out.update(sigma=float(MAD_K * np.median(np.abs(r - np.median(r)))), g_hat=float(g))
    return out


def mdd(sigma, g):
    if sigma is None or g is None or not np.isfinite(g) or g <= 0:
        return MDD_CAP
    return float(min(MDD_CAP, Z_MDD * sigma / g))


def dprime_note():
    return "MDD_D = min(90, 2.93 sigma_axis / g_D) if g_D > 0 else 90"


# ----------------------------------------------------------------------------- support stage

def support_deviations(label, detected, uidx, n_units):
    """Label deviations for support counting: centre per unit on detected labelled frames; units with no detected labelled frame fall back to the median of all their labelled frames (so their frames still count, as undetected, in coverage)."""
    lab = np.isfinite(label).all(1)
    C = unit_centres(label, lab & detected, uidx, n_units)
    miss = ~np.isfinite(C).all(1)
    fallback_units = np.flatnonzero(miss)
    if miss.any():
        C2 = unit_centres(label, lab & miss[uidx], uidx, n_units)
        C[miss] = C2[miss]
    dy, dp = deviations_by_unit(label, lab, uidx, C)
    return dy, dp, lab, fallback_units


def positives(dy, dp, lab, D):
    ax, sg = DIRS[D]
    a, o = (dy, dp) if ax == "yaw" else (dp, dy)
    with np.errstate(invalid="ignore"):
        return lab & (sg * a >= POS_LO) & (sg * a <= POS_HI) & (np.abs(o) < OTHER_MAX)


def sigma_frames(dy, dp, ok):
    with np.errstate(invalid="ignore"):
        return ok & (np.abs(dy) < SIGMA_BOX) & (np.abs(dp) < SIGMA_BOX)


def sigma_support_counts(dy, dp, ok, u, subj):
    m = sigma_frames(dy, dp, ok)
    if not m.any():
        return dict(frames=0, subjects=0, ok=False)
    uc, _ = _compact(u[m])
    cnt = np.bincount(uc)
    keep = cnt[uc] >= SIGMA_MIN_UNIT_FRAMES
    fr = int(keep.sum())
    ns = int(len(np.unique(subj[m][keep])))
    return dict(frames=fr, subjects=ns, ok=bool(fr >= SIGMA_MIN_FRAMES and ns >= SIGMA_MIN_SUBJ))


# ----------------------------------------------------------------------------- scoring

def half_axis(dyl, dpl, dyp, dpp, u, D):
    """Half-axis gain g_D: within-unit OLS slope (free intercept per unit) of the predicted on the label deviation along D's axis, over frames on D's side between 5 and 40 degrees plus the unit's frames under 3 degrees on both axes; other axis under 10 degrees in both groups. Also half-axis r and the through-origin slope (diagnostic)."""
    ax, sg = DIRS[D]
    l, o, p = (dyl, dpl, dyp) if ax == "yaw" else (dpl, dyl, dpp)
    side = (sg * l >= HALF_LO) & (sg * l <= HALF_HI) & (np.abs(o) < HALF_OTHER)
    anchor = (np.abs(dyl) < ANCHOR) & (np.abs(dpl) < ANCHOR)
    m = side | anchor
    w = within_ols(l[m], p[m], u[m])
    lo, po = l[m], p[m]
    so = float(lo @ po / (lo @ lo)) if len(lo) and (lo @ lo) > 0 else None
    return dict(g=w["slope"], r=w["r"], n=w["n"], n_side=int(side.sum()), n_anchor=int(anchor.sum()), n_units=w["n_units"], slope_through_origin=so)


def score_deviation(set_name, label, pred, detected, units, subject, group, reported_only=None, part="gaze", force_pooled=False):
    """All deviation cells of one set (open or tune rows only, already filtered).

    label (n, 3) unit gaze truth or NaN; pred (n, 3) camera-frame prediction or NaN; detected (n,) bool (control front end);
    units, subject, group (n,) str. reported_only: callable(set, group, direction) -> reason or None.
    Returns a dict with per-group gain matrices, sigma, every cell (support counts, coverage, status, values) and the pooled cells used when no camera group has support for a direction."""
    label = np.asarray(label, np.float64)
    pred = np.asarray(pred, np.float64)
    detected = np.asarray(detected, bool)
    names, uidx = unit_index(units)
    nU = len(names)
    subject = np.asarray(subject).astype(str)
    group = np.asarray(group).astype(str)

    # support stage
    dy0, dp0, lab, fb_units = support_deviations(label, detected, uidx, nU)
    # scoring stage
    has_pred = np.isfinite(pred).all(1)
    sc = detected & lab & has_pred
    CL = unit_centres(label, sc, uidx, nU)
    CP = unit_centres(pred, sc, uidx, nU)
    dyl, dpl = deviations_by_unit(label, sc, uidx, CL)
    dyp, dpp = deviations_by_unit(pred, sc, uidx, CP)

    res = dict(set=set_name, part=part, n_rows=int(len(label)), n_labelled=int(lab.sum()), n_detected=int(detected.sum()),
               n_detected_labelled=int((detected & lab).sum()), n_scored=int(sc.sum()),
               pred_missing_on_detected_labelled=int((detected & lab & ~has_pred).sum()),
               n_units=int(nU), units_without_detected_label=int(len(fb_units)), groups={}, cells=[], pooled_cells_used=[])
    group_names = sorted(np.unique(group).tolist())
    sup_by_group = {}

    def eval_group(gname, gm, pooled=False):
        out = dict(n_rows=int(gm.sum()), n_scored=int((gm & sc).sum()))
        m = gm & sc
        out["gain_matrix"] = gain_matrix(dyl[m], dpl[m], dyp[m], dpp[m], uidx[m])
        ss = sigma_support_counts(dy0, dp0, gm & detected & lab, uidx, subject)
        out["sigma_support"] = ss
        sig = {}
        if ss["ok"]:
            mm = sigma_frames(dyl, dpl, m)
            sig["yaw"] = residual_spread(dyl[mm], dyp[mm], uidx[mm], subject[mm])
            sig["pitch"] = residual_spread(dpl[mm], dpp[mm], uidx[mm], subject[mm])
        out["sigma"] = sig
        cells = {}
        for D, (ax, _) in DIRS.items():
            pm = positives(dy0, dp0, lab, D) & gm
            npos = int(pm.sum())
            nsub = int(len(np.unique(subject[pm])))
            cov = float((pm & detected).sum() / npos) if npos else None
            cid = f"{set_name}/{'all' if pooled else gname}/{D}" + ("" if part == "gaze" else f"/{part}")
            c = dict(id=cid, set=set_name, group="all" if pooled else gname, direction=D, axis=ax, part=part,
                     n_pos=npos, n_pos_subjects=nsub, n_pos_detected=int((pm & detected).sum()), coverage=cov,
                     sigma_support=ss, pooled=pooled)
            pos_ok = npos >= SUPPORT_MIN_POS and nsub >= SUPPORT_MIN_SUBJ
            c["supported"] = bool(pos_ok and ss["ok"])
            if not pos_ok:
                c["status"], c["reason"] = "not measurable", f"positives {npos} from {nsub} subjects (need {SUPPORT_MIN_POS} from {SUPPORT_MIN_SUBJ})"
            elif not ss["ok"]:
                c["status"], c["reason"] = "not measurable", f"sigma support {ss['frames']} frames from {ss['subjects']} subjects (need {SIGMA_MIN_FRAMES} from {SIGMA_MIN_SUBJ})"
            else:
                h = half_axis(dyl[m], dpl[m], dyp[m], dpp[m], uidx[m], D)
                s_ax = sig[ax]["sigma"]
                c.update(g=h["g"], r=h["r"], n_half=h["n"], n_half_side=h["n_side"], n_half_anchor=h["n_anchor"], n_half_units=h["n_units"],
                         slope_through_origin_diagnostic=h["slope_through_origin"], sigma=s_ax, mdd=mdd(s_ax, h["g"]))
                c["mdd_capped"] = bool(c["mdd"] >= MDD_CAP)
                if cov is not None and cov < COVERAGE_MIN:
                    c["status"] = f"FAIL (coverage {cov:.3f})"
                else:
                    c["status"] = "measured"
            ro = reported_only(set_name, c["group"], D) if reported_only else None
            if part != "gaze":
                ro = ro or f"{part} part: reported only"
            c["reported_only"] = ro
            cells[D] = c
        out["cells"] = cells
        return out

    for gname in group_names:
        gm = group == gname
        res["groups"][gname] = eval_group(gname, gm)
        sup_by_group[gname] = {D: res["groups"][gname]["cells"][D]["supported"] for D in DIRS}
        res["cells"].extend(res["groups"][gname]["cells"].values())
    if len(group_names) > 1:
        need = [D for D in DIRS if force_pooled or not any(sup_by_group[g][D] for g in group_names)]
        if need:
            pooled = eval_group("all", np.ones(len(group), bool), pooled=True)
            res["groups"]["all"] = dict(pooled, cells={D: pooled["cells"][D] for D in need})
            for D in need:
                res["cells"].append(pooled["cells"][D])
                res["pooled_cells_used"].append(D)
    res["cameras_without_support"] = {D: [g for g in group_names if not sup_by_group[g][D]] for D in DIRS}
    return res


def reported_only_rule(set_name, config):
    """gaze-deploy bench/scorecard.py reported_only_rule."""
    def rule(s, g, D):
        if s == "columbia":
            return "Columbia: 8 tune people, below the support rule; reported only"
        if s == "ivgaze_norm":
            return "IVGaze Norm crops: reported only"
        if s == "ivgaze" and D in ("up", "down"):
            return "IVGaze pitch cell: reported only"
        if s == "lbw" and D in ("up", "down"):
            return "LBW pitch / down cell: reported only"
        return None
    return rule
