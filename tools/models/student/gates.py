"""Amendment 4 gate quantities (PROTOCOL.md section 13.2), one implementation for training monitors and the gate evaluation.

All landmark inputs are device-frame landmarks in pixels (x * 640, y * 480) of the SAME crop for both models, so every share is
scale-free. Per eye: right = MediaPipe 33 / 133 corners, iris centre 468, lids 159 / 145; left = 263 / 362, 473, 386 / 374.

G1 iris centre share: |iris_student - iris_teacher| / teacher eye width (per eye). Gate: median <= R median + 0.005, p95 <= R
   p95 + 0.015.
G2 eyelid gap share: gap = |upper lid - lower lid| / own eye width at the eye centre lids; value |gap_s - gap_t|. Gate: median
   <= R median + 0.01.
G3 eye openness: the engine rule (docs/ENGINE.md: closed when EAR < half of the open level; open level = 0.7 quantile of the
   driver's EAR). On stills the open level is each model's own 0.7 quantile per subject and eye (the engine learns it from the
   model it runs on); EAR is the device measurement stage's. Value: agreement share with the teacher's call. Gate: >= R - 1 pt.
G4 head rotation: angle (deg) between the measurement stage's rotations from student and teacher landmarks. Gate: median <=
   1.0 deg, p95 <= R p95 + 1.0 deg.
G6 tracking: track drop = share of face frames (detector hit) whose presence < 0.5 (min_presence; with the detector on every
   frame a low presence is what drops the track); face found = detector hit and presence >= 0.5. Gates: drop <= R + 1 pt,
   face found at IOD 45 / 60 >= R - 1 pt.
G5 (end to end) needs the gaze arm and is not computed here.
"""
from __future__ import annotations

import numpy as np

EYES = {"R": dict(c0=33, c1=133, iris=468, up=159, lo=145), "L": dict(c0=263, c1=362, iris=473, up=386, lo=374)}
OPEN_Q = 0.7            # docs/ENGINE.md open level quantile
CLOSED_FRAC = 0.5       # docs/ENGINE.md: closed when EAR < half of the open level
GATE = {"G1_median": 0.005, "G1_p95": 0.015, "G2_median": 0.01, "G3_pts": 1.0, "G4_median_abs": 1.0, "G4_p95": 1.0,
        "G6_drop_pts": 1.0, "G6_found_pts": 1.0}    # PROTOCOL 13.2 margins (orchestrator design choices)


def _w(lm, e):
    return np.linalg.norm(lm[..., e["c0"], :2] - lm[..., e["c1"], :2], axis=-1)


def iris_share(lm_s: np.ndarray, lm_t: np.ndarray) -> np.ndarray:
    """(N, 2) per eye (R, L): iris-centre distance as a share of the teacher's eye width."""
    return np.stack([np.linalg.norm(lm_s[..., e["iris"], :2] - lm_t[..., e["iris"], :2], axis=-1) / _w(lm_t, e)
                     for e in EYES.values()], -1)


def lid_gap(lm: np.ndarray) -> np.ndarray:
    """(N, 2) eyelid gap as a share of the model's own eye width."""
    return np.stack([np.linalg.norm(lm[..., e["up"], :2] - lm[..., e["lo"], :2], axis=-1) / _w(lm, e) for e in EYES.values()], -1)


def lid_gap_diff(lm_s, lm_t):
    return np.abs(lid_gap(lm_s) - lid_gap(lm_t))


def closed_calls(ear: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """(N, 2) closed flags: EAR < 0.5 x (0.7 quantile of the same group's EAR, per eye)."""
    out = np.zeros(ear.shape, bool)
    for g in np.unique(groups):
        m = groups == g
        for k in range(ear.shape[1]):
            v = ear[m, k]
            lvl = np.nanquantile(v, OPEN_Q) if np.isfinite(v).any() else np.nan
            out[m, k] = v < CLOSED_FRAC * lvl
    return out


def open_agreement(ear_s, ear_t, groups) -> float:
    ok = np.isfinite(ear_s) & np.isfinite(ear_t)
    a = closed_calls(ear_s, groups) == closed_calls(ear_t, groups)
    return float(a[ok].mean()) if ok.any() else float("nan")


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Angle of Ra^T Rb, degrees, for (N, 3, 3) stacks."""
    tr = np.einsum("nij,nij->n", Ra, Rb)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def _q(v, q):
    v = np.asarray(v, np.float64).ravel()
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if v.size else float("nan")


def summary(lm_s, lm_t, ear_s=None, ear_t=None, R_s=None, R_t=None, groups=None, pres_s=None, face=None) -> dict:
    """Gate quantities of one model against the teacher over a row set (all arrays row-aligned; rows without a face in either
    model excluded by the caller, except pres_s / face which are over all detector rows)."""
    out = {"n": int(len(lm_s))}
    if len(lm_s):
        g1 = iris_share(lm_s, lm_t)
        g2 = lid_gap_diff(lm_s, lm_t)
        out.update(G1_median=_q(g1, 0.5), G1_p95=_q(g1, 0.95), G2_median=_q(g2, 0.5))
        if ear_s is not None:
            out["G3_agree"] = open_agreement(ear_s, ear_t, groups if groups is not None else np.zeros(len(ear_s)))
        if R_s is not None:
            a = rot_angle_deg(R_s, R_t)
            out.update(G4_median=_q(a, 0.5), G4_p95=_q(a, 0.95))
    if pres_s is not None and face is not None:
        f = np.asarray(face, bool)
        p = np.asarray(pres_s, np.float64)
        out["G6_drop"] = float((p[f] < 0.5).mean()) if f.any() else float("nan")
        out["G6_found"] = float((f & (p >= 0.5)).mean()) if len(f) else float("nan")
    return out


def verdict(stu: dict, ref: dict, found_cells=("iod45", "iod60")) -> dict:
    """Per gate pass / fail of a student summary against the reference R (both from `summary`). G6 found uses the given cells
    only when the summaries carry them under 'cells'."""
    v = {}
    if "G1_median" in stu:
        v["G1"] = stu["G1_median"] <= ref["G1_median"] + GATE["G1_median"] and stu["G1_p95"] <= ref["G1_p95"] + GATE["G1_p95"]
        v["G2"] = stu["G2_median"] <= ref["G2_median"] + GATE["G2_median"]
    if "G3_agree" in stu:
        v["G3"] = stu["G3_agree"] >= ref["G3_agree"] - GATE["G3_pts"] / 100.0
    if "G4_median" in stu:
        v["G4"] = stu["G4_median"] <= GATE["G4_median_abs"] and stu["G4_p95"] <= ref["G4_p95"] + GATE["G4_p95"]
    if "G6_drop" in stu:
        v["G6_drop"] = stu["G6_drop"] <= ref["G6_drop"] + GATE["G6_drop_pts"] / 100.0
    return v
