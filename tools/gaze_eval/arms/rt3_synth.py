"""Run-through 3, Track S: landmark synthesis for the single-stream per-eye gaze model (rt3_g2 pereye / pereye_bins), fitted to
the device on non-sealed real rows, and the real-only against real-plus-synthetic table on rt3_g1 / rt3_g2's rows and folds.

What one synthetic row is (stage gen; build_models/gaze/rt3/synth.npz):
  source  a real face: the float FaceLandmarker landmarks (478, MediaPipe z) of a float row of rt3_feats (non-sealed train_pool
          subjects of the seven training sets, at most NSRC rows per subject with eye-in-head and head-to-ray within SRC_MAX deg).
          Lifted to 3-D in the face-ray frame (perspective, depth 1 + z_lm W / fx in units of the face distance), taken into the
          source's head frame with its own rigid mesh fit (relief 0.9; rt3_feats float__Hr_fit) and scaled to unit IOD.
  eyes    a new eye-in-head direction (yaw, pitch); each eye's 16 contour points (3-D) and 5 iris points (x, y) move in the head
          frame by A @ [u(yaw), u(pitch)+, u(pitch)-] minus the same at the source's own eye-in-head, times the eye's 3-D corner
          distance (u(a) = degrees(sin a); eye 1 mirrored in x as rt3_feats); A = the device eye net's measured response (stage
          fit); upper lid kept >= LID_GAP eye widths above its paired lower-lid point. Corners keep their place (A's corner rows
          cancel by construction).
  scene   head pose in a person frame, camera position (azimuth / elevation / distance from the eye midpoint, roll), lens fx and
          the face's place in the 640 x 480 image are drawn uniformly over RANGES (wider than every real set); pinhole projection;
          label = the true gaze in the camera frame, Rt = the true head (camera frame).
  points  lm        478 landmarks (x / W, y / H, z / W, MediaPipe convention), clean;
          lm_mesh   lm with one board-minus-twin residual (v9.board_residuals, 98 tokens, x row IOD in px) = the mesh's points
                    (rigid points for the head fit and the mesh's eye points);
          eye-net points = lm's 16 contour + 5 iris points per eye plus one device-minus-float residual of a real device row
                    (eye-net raw features minus the float landmarks' raw features of the same frame, head frame / eye width;
                    rt3_g1b's transplant moved into point space), donor drawn among the KNN device rows nearest in face size
                    (log outer-corner IOD px); eye-net-unseen subjects only while the eye-net points are in-sample ('single'),
                    every row with cross-fitted points ('cf'). In run() the donors come from the fold's training rows only.
  head    Rfit0 = mpg_mesh_fit with relief 0.9 (rt3_feats.fits = g10_relief.fit) on lm_mesh, ray from lm_mesh's corner
          midpoint; Rfit = Rfit0 with its ray-frame yaw / pitch moved to the device's measured response (stage fit, SJTUgaze head
          truth): gain_dev x truth + the synthetic fit's own residual + extra row noise sqrt(max(sd_dev^2 - sd_syn^2, 0)) + extra
          per-source offset sqrt(max(off_dev^2 - off_syn^2, 0)) (minimal rotation in the ray frame, as rt3_g1b.correct). The
          head-zero bias of the mocap truth is a convention and is not copied.
  features rt3_feats.features(eye-net lm, 640, 480, K, ray, Rfit) unchanged -> eng (2, 15), raw (2, 58), vis (2); target
          e = Hr^T Rn(ray) label, exactly rt3_g1 / rt3_g2.
Stages:
  fit    device-matching numbers (non-sealed device rows of rt3_feats / rt3_eyenet, host device-path): the eye net's raw-feature
         response A (within subject-eye, set-equal weights, against the model's eye-in-head target), the same against SJTUgaze
         head truth (check), per-set slopes of the key engineered features; the head fit's response on SJTUgaze; the donor noise
         by face size and the F4a eye-net error figures -> tools/models/gaze/results/rt3/s_fit.json, build_models/gaze/rt3/s_fit.npz
  gen    the synthetic rows + closure checks (synthetic response and head-fit response against the device's) (CPU)
  run    pereye_base / pereye_bins: real only, real + synthetic at SHARES of the training weight, synthetic only; rt3_g2's
         training, rows, folds and scoring (G1.report); synthetic rows enter a fold only if their source subject is on the
         training side (never a test subject's face) -> tools/models/gaze/results/rt3/s_table.json, build_models/gaze/rt3/preds_s.npz
Eye-net points: --points single (build_models/gaze/rt3/feats_eyenet.npz, rt3_g1 --eyes eyenet today) or cf
(feats_eyenet_cf.npz, rt3_eyenet_cf.py, when present); every stage takes the flag.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_synth fit  [--points single|cf]
    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_synth gen  [--points single|cf] [--n 60000]
    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_synth run [--points ...] [--lines bins,bins_both] [--shares 0.25,0.5,0.75]
                                                                    [--no-synth-only] [--procs 4]
run takes GPU_LOCK per fold, only around the fold's trainings (the synthetic features are made outside the lock). Each fold's
predictions go to build_models/gaze/rt3/s_folds_<points><tag>/<fold>.npz (temp name, then rename); a rerun skips every fold whose
file loads and holds every line asked for, so a crash loses at most one fold. The table is written only when every fold is in.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation, unit
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import g10_fix as FX
from tools.gaze_eval.arms import rt3_feats as F
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g1b as B

POINTS = {"single": D.WT / "build_models/gaze/rt3/feats_eyenet.npz", "cf": D.WT / "build_models/gaze/rt3/feats_eyenet_cf.npz"}
RES = D.WT / "tools/models/gaze/results/rt3"
BLD = D.WT / "build_models/gaze/rt3"
SEED = 20261209
NSRC, SRC_MAX = 4, (10.0, 20.0)            # sources per subject; |eye-in-head| and |head to ray| limits (deg), design choices
LID_GAP = 0.02                              # eye widths (gaze-2 LID_GAP)
KNN = 150                                   # donor pool size by face size (design choice)
CW, CH = 640.0, 480.0
RANGES = dict(eye_yaw=(-40.0, 40.0), eye_pitch=(-32.0, 32.0),            # eye-in-head (deg)
              head_yaw=(-50.0, 50.0), head_pitch=(-25.0, 20.0), head_roll=(-12.0, 12.0),   # head in the person frame
              cam_az=(-60.0, 60.0), cam_el=(-35.0, 25.0), cam_roll=(-10.0, 10.0),          # camera direction seen from the face
              cam_dist_m=(0.45, 1.10), fx_over_w=(0.45, 2.0), iod_m=(0.056, 0.070),
              iod_px=(18.0, 170.0), head_ray_max=(65.0, 45.0), gaze_cam_max=75.0, margin_iod=1.6)
SHARES = (0.1, 0.25, 0.5)
# Eye depths used for the 2-D projection, relative to the corner midpoint (stage 'twin' on SJTUgaze: real iris parallax is half of
# what MediaPipe's iris z implies, real lower-lid points behave as flat, upper-lid points as 3-D); reported z unchanged
DEPTH = dict(iris=0.5, lower=0.0, upper=1.0)
LINES = (("base", False), ("bins", True), ("bins_both", True), ("bins_gate", True))
TAG = ""
GPU_LOCK = "/home/lurpd/DevelopmentWSL2/gaze-deploy/runs/gpu.lock"
FACE_MOVES = True          # corners, bridge, brows follow the gaze by Columbia's measured fraction (stage fit face_response)


def set_points(name):
    G1.EYENET = POINTS[name]
    assert G1.EYENET.exists(), f"{G1.EYENET} missing"
    return name


def u_deg(a):
    return np.degrees(np.sin(np.radians(a)))


def regressors(yaw, pitch, eye):
    """[u(yaw), u(pitch)+, u(pitch)-] of one eye (eye 1 yaw mirrored as its x features)."""
    uy = u_deg(-yaw if eye == 1 else yaw)
    up = u_deg(pitch)
    return np.stack([uy, np.maximum(up, 0), np.minimum(up, 0)], -1)


def rot_ypr(yaw, pitch, roll):
    """R = Ry Rx Rz with forward R (0, 0, -1) = vec_from_yaw_pitch(yaw, pitch) (gaze2.geometry.head_rotation convention)."""
    y, p, r = (np.radians(np.asarray(a, np.float64)) for a in (yaw, pitch, roll))
    n = y.shape
    o, z = np.ones(n), np.zeros(n)
    Ry = np.stack([np.stack([np.cos(y), z, -np.sin(y)], -1), np.stack([z, o, z], -1), np.stack([np.sin(y), z, np.cos(y)], -1)], -2)
    Rx = np.stack([np.stack([o, z, z], -1), np.stack([z, np.cos(p), np.sin(p)], -1), np.stack([z, -np.sin(p), np.cos(p)], -1)], -2)
    Rz = np.stack([np.stack([np.cos(r), -np.sin(r), z], -1), np.stack([np.sin(r), np.cos(r), z], -1), np.stack([z, z, o], -1)], -2)
    return Ry @ Rx @ Rz


def eye_target(Hr, ray, label):
    return np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray), label))


def within(x, groups, w=None):
    x = x.astype(np.float64).copy()
    for g in np.unique(groups):
        k = groups == g
        x[k] -= x[k].mean(0)
    return x


def wols(X, Y, w):
    Xw = X * w[:, None]
    return np.linalg.solve(Xw.T @ X + 1e-9 * np.eye(X.shape[1]), Xw.T @ Y)


# ------------------------------------------------------------------------------------------------ fit
def eye_response(raw, eng, e, sets, subs, rows=None):
    """Within subject-eye OLS of the 73 per-eye inputs (raw 58 then eng 15) on the eye's regressors, set-equal weights.
    -> A (73, 3), rows used."""
    yaw, pitch = G.yaw_pitch_deg(e)
    Xs, Ys, ws = [], [], []
    m0 = np.isfinite(raw).all((1, 2)) & np.isfinite(eng).all((1, 2)) & np.isfinite(e).all(1)
    if rows is not None:
        m0 &= rows
    for k in (0, 1):
        X = regressors(yaw, pitch, k)
        Yk = np.concatenate([raw[:, k], eng[:, k]], 1)
        grp = np.char.add(np.char.add(sets.astype(str), ":"), subs.astype(str))
        m = m0
        Xs.append(within(X[m], grp[m]))
        Ys.append(within(Yk[m], grp[m]))
        w = np.zeros(m.sum())
        for s in np.unique(sets[m]):
            q = sets[m] == s
            w[q] = 1.0 / q.sum()
        ws.append(w)
    X, Y, w = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(ws)
    A = wols(X, Y, w).T
    resid = Y - X @ A.T
    r2 = 1 - (w[:, None] * resid ** 2).sum(0) / np.maximum((w[:, None] * Y ** 2).sum(0), 1e-12)
    return A, r2, int(m0.sum())


KEY = {"iris_plane_x|yaw": (58 + 0, 0), "iris_plane_y|pitch_up": (58 + 1, 1), "iris_plane_y|pitch_down": (58 + 1, 2),
       "eyeball_y|pitch_up": (58 + 3, 1), "eyeball_y|pitch_down": (58 + 3, 2),
       "upper_lid_mean|pitch_up": ("up", 1), "upper_lid_mean|pitch_down": ("up", 2),
       "lower_lid_mean|pitch_up": ("lo", 1), "lower_lid_mean|pitch_down": ("lo", 2), "iris_ratio|pitch_down": (58 + 14, 2)}


def key_slopes(A):
    out = {}
    for name, (j, c) in KEY.items():
        if j == "up":
            v = A[58 + 4:58 + 9, c].mean()
        elif j == "lo":
            v = A[58 + 9:58 + 14, c].mean()
        else:
            v = A[j, c]
        out[name] = round(float(v), 5)
    return out


def head_stats(Rfit, Rt, ray, subs):
    """Ray-frame yaw / pitch of the fit against truth: within-subject gain, within-subject residual SD, SD of the subject offsets,
    bias (mean fit - truth)."""
    a, b = FX.ray_angles(Rfit, ray), FX.ray_angles(Rt, ray)
    out = {}
    for ax, name in ((0, "yaw"), (1, "pitch")):
        x, y = within(b[:, ax:ax + 1], subs)[:, 0], within(a[:, ax:ax + 1], subs)[:, 0]
        g = float((x * y).sum() / (x * x).sum())
        r = y - g * x
        off = np.array([np.mean(a[subs == u, ax] - g * b[subs == u, ax]) for u in np.unique(subs)])
        out[name] = dict(gain_within=g, resid_sd_within=float(r.std()), offset_sd=float(off.std()), bias=float(np.mean(a[:, ax] - b[:, ax])),
                         truth_sd_within=float(x.std()))
    return out


FACE_PTS = dict(corner_mid=[33, 133, 263, 362], bridge_168=[168], brows=[70, 63, 105, 66, 107, 300, 293, 334, 296, 336],
                nose_tip_1=[1], chin_152=[152])


def face_response():
    """Absolute response of every landmark to gaze with the head still: Columbia float rows of the frontal camera (P+0, chin rest,
    non-sealed train_pool subjects; host float, quarter-resolution FaceLandmarker), pixel x, y / the subject's mean outer-corner
    IOD, within subject, on [u(yaw), u(pitch)+, u(pitch)-] of the label (= eye-in-head: head on the chin rest facing the camera).
    -> B (478, 2, 3) in IOD per sin-degree (image axes = head axes for the frontal head) and a summary for key points as a fraction
    of geometric (iris 10.5 mm from the rotation centre, IOD 63 mm: 0.00291 IOD per degree, estimate)."""
    from tools.gaze_eval.arms import rt3_g1b as B_
    z = np.load(F.OUT, allow_pickle=False)
    P = np.load(B_.PREP, allow_pickle=False)
    m = np.flatnonzero((z["float__set"] == "columbia") & (z["float__camera"] == "P+0"))
    lm = P["lm_fl"][m][..., :2].astype(np.float64) * np.stack([P["W_fl"][m], P["H_fl"][m]], 1)[:, None]
    subs = z["float__subject"][m].astype(str)
    yaw, pitch = G.yaw_pitch_deg(z["float__label"][m])
    ok = np.isfinite(lm).all((1, 2))
    lm, subs, yaw, pitch = lm[ok], subs[ok], yaw[ok], pitch[ok]
    iod = np.linalg.norm(lm[:, 33] - lm[:, 263], axis=-1)
    for u in np.unique(subs):
        k = subs == u
        lm[k] /= iod[k].mean()
    X = within(regressors(yaw, pitch, 0), subs)
    Y = within(lm.reshape(len(lm), -1), subs)
    Bc = np.linalg.lstsq(X, Y, rcond=None)[0]                       # (3, 956)
    Bf = Bc.T.reshape(478, 2, 3)
    geom = 10.5 / 63.0 * np.pi / 180
    summ = {}
    for name, ids in FACE_PTS.items():
        b = Bf[ids].mean(0)
        summ[name] = dict(y_up_frac=round(float(-b[1, 1] / geom), 3), y_down_frac=round(float(-b[1, 2] / geom), 3),
                          x_frac=round(float(b[0, 0] / geom), 3))
    for k, nm in ((0, "iris_468"), (1, "iris_473")):
        b = Bf[468 if k == 0 else 473]
        summ[nm] = dict(y_up_frac=round(float(-b[1, 1] / geom), 3), y_down_frac=round(float(-b[1, 2] / geom), 3), x_frac=round(float(b[0, 0] / geom), 3))
    Hr = z["float__Hr_fit"][m][ok]
    ray = z["float__ray_used"][m][ok]
    ah = FX.ray_angles(np.einsum("nji,njk->nik", ray_rotation(ray), Hr), ray)
    hc = np.linalg.lstsq(X, within(ah, subs), rcond=None)[0]                 # (3 regressors, yaw / pitch of the fitted head)
    summ["head_fit_vs_gaze"] = dict(note="fitted head (relief 0.9) ray-frame angle per degree of gaze, head still", yaw_per_deg_yaw=round(float(hc[0, 0]), 3),
                                    pitch_per_deg_pitch_up=round(float(hc[1, 1]), 3), pitch_per_deg_pitch_down=round(float(hc[2, 1]), 3))
    return Bf, dict(label="host float, Columbia P+0 float rows (chin rest)", rows=int(len(lm)), subjects=int(len(np.unique(subs))),
                    geometric_iod_per_deg=round(geom, 5), fraction_of_geometric=summ)


def person_gain(eng, e, sets, subs):
    """Between-subject spread of the iris response: per subject OLS slope of the eye-mean iris_plane x on u(yaw) and y on u(pitch)
    (subjects with target SD > 4 deg on that axis, >= 50 rows); log-SD of the gain = sqrt(max(var(slope) - mean(se^2), 0)) / |median
    slope| (sampling error removed), capped at 0.5."""
    yaw, pitch = G.yaw_pitch_deg(e)
    out = {}
    for name, j, ang, sg in (("h", 0, yaw, np.array([1.0, -1.0])), ("v", 1, pitch, np.array([1.0, 1.0]))):
        f = (eng[:, :, j] * sg).mean(1)
        sl, se = [], []
        for s in np.unique(sets):
            for u in np.unique(subs[sets == s]):
                m = (sets == s) & (subs == u) & np.isfinite(f) & np.isfinite(ang)
                x = u_deg(ang[m])
                if m.sum() < 50 or x.std() < 4:
                    continue
                c = np.polyfit(x, f[m], 1)
                r = f[m] - np.polyval(c, x)
                sl.append(c[0])
                se.append(r.std() / (x.std() * np.sqrt(m.sum())))
        sl, se = np.array(sl), np.array(se)
        med = float(np.median(sl))
        lsd = float(min(np.sqrt(max(sl.var() - (se ** 2).mean(), 0)) / max(abs(med), 1e-9), 0.5))
        out[f"log_sd_{name}"] = lsd
        out[f"subjects_{name}"] = int(len(sl))
        out[f"median_slope_{name}"] = med
        out[f"slope_sd_raw_{name}"] = float(sl.std())
    out["label"] = "host device-path, eye-net points, per-subject iris slopes"
    return out


def donor_table(t, blk, nd, points):
    """Device rows usable as noise donors: eye-net raw minus float raw of the same frame (pair block), log face size."""
    pair = blk["pair"]
    dR = (t["raw_fit"][:nd] - pair["raw_fit"]).astype(np.float64)
    ok = np.isfinite(dR).all((1, 2))
    P = np.load(B.PREP, allow_pickle=False)
    px = P["lm_dev"][:, [33, 263], :2].astype(np.float64) * [CW, CH]
    iod = np.linalg.norm(px[:, 0] - px[:, 1], axis=-1)
    if points == "single":
        ok &= t["eyenet_unseen"][:nd]
    return dR, ok, np.log(iod)


def prepare_table(points):
    p = load_protocol()
    blk = G1.load("eyenet")
    t = G1.table(blk)
    n = len(t["label"])
    for s in np.unique(t["set"]):
        assert not set(t["subject"][t["set"] == s].tolist()) & set(p["sets"][s]["subjects"]["sealed"]), f"{s}: sealed row"
    t["eyenet_unseen"] = np.zeros(n, bool)
    for s_ in G1.DEVSETS:
        t["eyenet_unseen"] |= (t["set"] == s_) & np.isin(t["subject"].astype(str), p["sets"][s_]["subjects"]["validation"])
    return p, blk, t, int((t["kind"] == 1).sum())


def fit(points):
    p, blk, t, nd = prepare_table(points)
    dv = blk["device"]
    e = eye_target(dv["Hr_fit"], dv["ray_used"], dv["label"])
    raw, eng = dv["raw_fit"].astype(np.float64), dv["eng_fit"].astype(np.float64)
    A, r2, nrows = eye_response(raw, eng, e, dv["set"], dv["subject"])
    out = dict(what="Track S device-matching numbers (rt3_synth.py fit)", points=points,
               label="host device-path (device rows of rt3_feats with the eye net's points), non-sealed rows only",
               eye_response=dict(units="per-eye input units (eye widths, head frame) per sin-degree of eye-in-head rotation; within "
                                       "subject-eye OLS, set-equal weights; regressors u(yaw) (eye 1 mirrored), u(pitch)+, u(pitch)-",
                                 rows=nrows, pooled_vs_model_target=key_slopes(A), per_set_vs_model_target={},
                                 r2_raw_median=float(np.median(r2[:58]))))
    for s in G1.DEVSETS:
        As, _, ns = eye_response(raw, eng, e, dv["set"], dv["subject"], rows=dv["set"] == s)
        out["eye_response"]["per_set_vs_model_target"][s] = dict(rows=ns, **key_slopes(As))
    # SJTUgaze head truth: the eye's true rotation in the truth head frame (check of the attenuation by head-fit noise)
    sj = (dv["set"] == "sjtugaze") & np.isfinite(dv["Rt"]).all((1, 2))
    C, conv = S.head_convention(dv["Rt"][sj])
    Rt = np.full_like(dv["Rt"], np.nan)
    Rt[sj] = dv["Rt"][sj] @ C
    e_t = np.full_like(e, np.nan)
    e_t[sj] = np.einsum("nji,nj->ni", Rt[sj], dv["label"][sj])
    At, _, nt = eye_response(raw, eng, e_t, dv["set"], dv["subject"], rows=sj)
    Af, _, _ = eye_response(raw, eng, e, dv["set"], dv["subject"], rows=sj)
    out["eye_response"]["sjtugaze_vs_head_truth"] = dict(rows=nt, **key_slopes(At))
    out["eye_response"]["sjtugaze_vs_model_target"] = key_slopes(Af)
    # the float landmarks of the same device frames (pair block): the response without the eye net / device
    pr = blk["pair"]
    ep = eye_target(pr["Hr_fit"], pr["ray_used"], dv["label"])
    Ap, _, npr = eye_response(pr["raw_fit"].astype(np.float64), pr["eng_fit"].astype(np.float64), ep, dv["set"], dv["subject"])
    out["eye_response"]["float_pair_vs_model_target"] = dict(rows=npr, **key_slopes(Ap))
    # head fit response (SJTUgaze, relief 0.9)
    Rcam = np.einsum("nji,njk->nik", ray_rotation(dv["ray_used"]), dv["Hr_fit"])
    m = sj & np.isfinite(Rcam).all((1, 2))
    out["head_fit"] = dict(label="host device-path, SJTUgaze device rows with head truth (convention " + json.dumps(conv) + ")",
                           rows=int(m.sum()), **head_stats(Rcam[m], Rt[m], dv["ray_used"][m], dv["subject"][m].astype(str)))
    out["person_gain"] = person_gain(eng, e, dv["set"], dv["subject"])
    # noise donors by face size
    dR, okd, liod = donor_table(t, blk, nd, points)
    bins = [0, 30, 36, 45, 80, 110, 1e9]
    nz = {}
    for a, b in zip(bins[:-1], bins[1:]):
        q = okd & (np.exp(liod) >= a) & (np.exp(liod) < b)
        if q.sum() < 20:
            continue
        d = dR[q]
        nz[f"{a}-{b if b < 1e8 else 'inf'}px"] = dict(rows=int(q.sum()),
                                                     iris_centre_rms=round(float(np.sqrt((d[:, :, 48:50] ** 2).sum(-1).mean())), 4),
                                                     upper_lid_y_sd=round(float(d[:, :, [3 * j + 1 for j in range(9, 16)]].std()), 4),
                                                     lower_lid_y_sd=round(float(d[:, :, [3 * j + 1 for j in range(1, 8)]].std()), 4),
                                                     corner_rms=round(float(np.sqrt((d[:, :, [0, 1, 24, 25]] ** 2).mean() * 2)), 4))
    from tools.gaze_eval.arms.v9 import board_residuals
    res = board_residuals()
    out["noise"] = dict(label="host device-path; donor = eye-net raw features minus the float landmarks' raw features of the same "
                              "frame, eye widths, head frame (rt3_g1b transplant); " + ("eye-net-unseen subjects only" if points == "single"
                                                                                      else "all rows (cross-fitted points)"),
                        donors=int(okd.sum()), by_face_size=nz, board_stills=int(len(res)),
                        board_rms_iod=round(float(np.sqrt((res ** 2).sum(-1).mean())), 4),
                        f4a_eyenet_vs_float_labels=dict(source="tools/models/eye/README.md (E64m a16w8 placed by shipped 256, validation "
                                                               "subjects, true eye widths, median / p95)",
                                                        iris_centre=[0.0334, 0.110], iris_edge=[0.0356, 0.112], upper_lid=[0.0360, 0.109],
                                                        lower_lid=[0.0350, 0.105], corners=[0.0404, 0.116]))
    Bf, fr = face_response()
    out["face_response"] = fr
    np.savez(BLD / f"s_fit_{points}.npz", A=A, A_sjtu_truth=At, A_float_pair=Ap, B_face=Bf)
    (RES / f"s_fit_{points}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:5000])


# ------------------------------------------------------------------------------------------------ gen
def sources(points):
    """Source faces: float rows with small eye-in-head and head-to-ray angles, at most NSRC per subject."""
    z = np.load(F.OUT, allow_pickle=False)
    P = np.load(B.PREP, allow_pickle=False)
    Hr, ray, lab = z["float__Hr_fit"], z["float__ray_used"], z["float__label"]
    sets, subs = z["float__set"].astype(str), z["float__subject"].astype(str)
    e = eye_target(Hr, ray, lab)
    ok = np.isfinite(e).all(1) & np.isfinite(Hr).all((1, 2)) & np.isfinite(P["lm_fl"]).all((1, 2))
    ye, pe = G.yaw_pitch_deg(np.where(ok[:, None], e, [[0, 0, -1.0]]))
    Rc = np.einsum("nji,njk->nik", ray_rotation(ray), np.where(ok[:, None, None], Hr, np.eye(3)))
    ah = FX.ray_angles(Rc, ray)
    ok &= (np.abs(ye) < SRC_MAX[0]) & (np.abs(pe) < SRC_MAX[0]) & (np.abs(ah) < SRC_MAX[1]).all(1)
    key = np.char.add(np.char.add(sets, ":"), subs)
    sel = []
    for k in np.unique(key[ok]):
        r = np.flatnonzero(ok & (key == k))
        rng = np.random.default_rng([SEED, zlib.crc32(k.encode())])
        sel.append(np.sort(rng.choice(r, min(NSRC, len(r)), replace=False)))
    i = np.concatenate(sel)
    lm = P["lm_fl"][i].astype(np.float64)
    face = lift(lm, P["W_fl"][i], P["H_fl"][i], P["K_fl"][i], ray[i], Hr[i])
    return dict(face=face, e_src=np.stack([ye[i], pe[i]], 1), key=key[i], set=sets[i], subject=subs[i], row=i)


def lift(lm, W, H, K, ray, Hr):
    """Landmarks -> 3-D face in the head frame, unit IOD, origin at the outer-corner midpoint."""
    P = F.ray_points(lm, W, H, K, ray)
    d = 1.0 + P[..., 2]
    X = np.stack([P[..., 0] * d, P[..., 1] * d, d], -1)
    c = 0.5 * (X[:, 33] + X[:, 263])
    Ph = np.einsum("nji,nkj->nki", Hr, X - c[:, None])
    return Ph / np.linalg.norm(Ph[:, 33] - Ph[:, 263], axis=-1)[:, None, None]


def eye_ids(k):
    e = F.EYES[k]
    return np.array(e["contour"]), np.array(e["iris"])


def move_eyes(face, e_src, e_new, A, gain=None, Bf=None):
    """Head-frame eye points moved by the response A (73, 3; rows 0..57 = raw layout) from e_src to e_new (n, 2 yaw / pitch).
    Bf (478, 2, 3): the whole face's absolute x, y response (IOD per sin-degree, stage fit face_response): every landmark first moves
    by Bf du (corners, bridge, brows follow the gaze as MediaPipe's do); the eye points' motion relative to their corner midpoint stays
    A's (Bf's relative part is taken out again)."""
    face = face.copy()
    if Bf is not None:
        du0 = regressors(e_new[:, 0], e_new[:, 1], 0) - regressors(e_src[:, 0], e_src[:, 1], 0)
        dB = np.einsum("pac,nc->npa", Bf, du0)                                   # (n, 478, 2)
        face[..., :2] += dB
        for k in (0, 1):
            cont, iris = eye_ids(k)
            ids = np.concatenate([cont, iris])
            dBo = 0.5 * (dB[:, cont[0]] + dB[:, cont[8]])
            face[:, ids, :2] -= dB[:, ids] - dBo[:, None]
    for k in (0, 1):
        cont, iris = eye_ids(k)
        o = 0.5 * (face[:, cont[0]] + face[:, cont[8]])
        We = np.linalg.norm(face[:, cont[0]] - face[:, cont[8]], axis=-1)
        du = regressors(e_new[:, 0], e_new[:, 1], k) - regressors(e_src[:, 0], e_src[:, 1], k)
        if gain is not None:                                 # per-person gain: horizontal on u(yaw), vertical on both pitch terms
            du = du * np.stack([gain[:, 0], gain[:, 1], gain[:, 1]], 1)
        d = du @ A[:58].T * We[:, None]                    # (n, 58)
        dc = d[:, :48].reshape(-1, 16, 3)
        di = np.concatenate([d[:, 48:].reshape(-1, 5, 2), np.zeros((len(d), 5, 1))], -1)
        sx = -1.0 if k == 1 else 1.0
        dc[..., 0] *= sx
        di[..., 0] *= sx
        face[:, cont] += dc
        face[:, iris] += di
        for i in range(1, 8):                               # lid gap: upper 16 - i above lower i (+y down)
            lo, up = cont[i], cont[16 - i]
            face[:, up, 1] = np.minimum(face[:, up, 1], face[:, lo, 1] - LID_GAP * We)
        del o
    return face


def sample_scene(rng, n):
    R = RANGES
    U = lambda key: rng.uniform(*R[key], n)  # noqa: E731
    s = dict(eye_yaw=U("eye_yaw"), eye_pitch=U("eye_pitch"), head_yaw=U("head_yaw"), head_pitch=U("head_pitch"),
             head_roll=U("head_roll"), cam_az=U("cam_az"), cam_el=U("cam_el"), cam_roll=U("cam_roll"), dist=U("cam_dist_m"),
             fx=CW * np.exp(rng.uniform(np.log(R["fx_over_w"][0]), np.log(R["fx_over_w"][1]), n)), iod_m=U("iod_m"))
    s["iod_px"] = s["fx"] * s["iod_m"] / s["dist"]
    m = R["margin_iod"] * s["iod_px"]
    s["u"] = rng.uniform(0, 1, n) * np.maximum(CW - 2 * m, 0) + m
    s["v"] = rng.uniform(0, 1, n) * np.maximum(CH - 2 * m, 0) + m
    return s


def render(face, s):
    """Head-frame faces (unit IOD) + scene -> lm (n, 478, 3) normalised, K (mpgraph), true head R and label (camera frame)."""
    n = len(face)
    Rh = rot_ypr(s["head_yaw"], s["head_pitch"], s["head_roll"])
    udir = G.vec_from_yaw_pitch(s["cam_az"], s["cam_el"])               # face -> camera, person frame
    K = np.stack([s["fx"], s["fx"], np.full(n, CW / 2), np.full(n, CH / 2)], 1)
    rc = unit(np.stack([(s["u"] - K[:, 2]) / K[:, 0], (s["v"] - K[:, 3]) / K[:, 1], np.ones(n)], 1))
    Rpc = np.einsum("nji,njk,nkl->nil", ray_rotation(rc), rot_ypr(np.zeros(n), np.zeros(n), s["cam_roll"]), ray_rotation(-udir))
    Rcam = Rpc @ Rh
    X = np.einsum("nij,nkj->nki", Rcam, face * s["iod_m"][:, None, None]) + (s["dist"][:, None] * rc)[:, None]
    Xp = np.einsum("nij,nkj->nki", Rcam, flatten_eyes(face) * s["iod_m"][:, None, None]) + (s["dist"][:, None] * rc)[:, None]
    u = K[:, None, 0] * Xp[..., 0] / Xp[..., 2] + K[:, None, 2]
    v = K[:, None, 1] * Xp[..., 1] / Xp[..., 2] + K[:, None, 3]
    zl = (X[..., 2] - s["dist"][:, None]) * K[:, None, 0] / s["dist"][:, None] / CW
    lm = np.stack([u / CW, v / CH, zl], -1)
    e = G.vec_from_yaw_pitch(s["eye_yaw"], s["eye_pitch"])
    label = np.einsum("nij,nj->ni", Rcam, e)
    return lm, K, Rcam, label, rc, X, Xp


def flatten_eyes(face):
    """The 2-D projection's eye depths (DEPTH): iris and lower-lid points at a fraction of their head-frame depth relative to the
    corner midpoint; the reported z (lm[..., 2]) keeps the full depth."""
    face = face.copy()
    for k in (0, 1):
        cont, iris = eye_ids(k)
        zo = 0.5 * (face[:, cont[0], 2] + face[:, cont[8], 2])[:, None]
        for ids, kap in ((iris, DEPTH["iris"]), (cont[1:8], DEPTH["lower"]), (cont[9:16], DEPTH["upper"])):
            face[:, ids, 2] = zo + kap * (face[:, ids, 2] - zo)
    return face


def _fit_chunk(args):
    lm, Kfit, ray = args
    n = len(lm)
    return F.fits(lm, np.full(n, CW), np.full(n, CH), Kfit, ray)


def fits_parallel(lm, K, ray, procs=12):
    Kfit = K - np.array([0, 0, 0.5, 0.5])
    parts = np.array_split(np.arange(len(lm)), max(1, len(lm) // 2000))
    cuts = [slice(int(j[0]), int(j[-1]) + 1) for j in parts if len(j)]    # contiguous ranges: views, no parent-side copies
    with ProcessPoolExecutor(procs, mp_context=get_context("fork")) as ex:
        res = list(ex.map(_fit_chunk, ((lm[c], Kfit[c], ray[c]) for c in cuts)))
    return np.concatenate(res)


def ray_of(lm, K):
    mid = 0.5 * (lm[:, 33, :2] + lm[:, 263, :2]) * [CW, CH]
    return D.ray_from_px(mid, K)


def head_response(Rfit0, Rt, ray, src, dev, rng):
    """Move the synthetic fit's ray-frame yaw / pitch to the device's measured response (module doc)."""
    a0, at = FX.ray_angles(Rfit0, ray), FX.ray_angles(Rt, ray)
    syn = head_stats(Rfit0, Rt, ray, src)
    a1 = a0.copy()
    usrc, inv = np.unique(src, return_inverse=True)
    for ax, name in ((0, "yaw"), (1, "pitch")):
        gs, gd = syn[name]["gain_within"], dev[name]["gain_within"]
        a1[:, ax] = a0[:, ax] + (gd - gs) * at[:, ax]
        a1[:, ax] += rng.normal(0, np.sqrt(max(dev[name]["resid_sd_within"] ** 2 - syn[name]["resid_sd_within"] ** 2, 0)), len(a0))
        a1[:, ax] += rng.normal(0, np.sqrt(max(dev[name]["offset_sd"] ** 2 - syn[name]["offset_sd"] ** 2, 0)), len(usrc))[inv]
    Rn = ray_rotation(ray)
    f0 = unit(np.einsum("nij,njk,k->ni", Rn, Rfit0, np.array([0.0, 0.0, -1.0])))
    f1 = G.vec_from_yaw_pitch(a1[:, 0], a1[:, 1])
    Q = B.rot_between(f0, unit(f1))
    return np.einsum("nji,njk,nkl,nlm->nim", Rn, Q, Rn, Rfit0), syn


def eye_points_noisy(Sz, idx, dR, donors, liod_d, rng, pick=None):
    """Eye-net points of synthetic rows idx: clean eye points + one donor's head-frame residual (x eye width, IOD units),
    donor among the KNN donors nearest in log face size. -> lm (len(idx), 478, 3)."""
    lm = Sz["lm"][idx].astype(np.float64, copy=False)        # idx is an index array: already a private copy
    if np.may_share_memory(lm, Sz["lm"]):
        lm = lm.copy()
    order = donors[np.argsort(liod_d[donors])]
    ls = liod_d[order]
    pos = np.searchsorted(ls, np.log(Sz["iod_px"][idx]))
    lo = np.clip(pos - KNN // 2, 0, max(len(order) - KNN, 0))
    if pick is None:
        pick = order[np.clip(lo + rng.integers(0, min(KNN, len(order)), len(idx)), 0, len(order) - 1)]
    Rm = Sz["Rt"][idx] * Sz["iod_m"][idx][:, None, None]
    K = Sz["K"][idx]
    dist = Sz["dist"][idx]
    for k in (0, 1):
        cont, iris = eye_ids(k)
        d = dR[pick, k]                                       # (m, 58), eye 1 mirrored
        dc = d[:, :48].reshape(-1, 16, 3).copy()
        di = np.concatenate([d[:, 48:].reshape(-1, 5, 2), np.zeros((len(d), 5, 1))], -1)
        if k == 1:
            dc[..., 0] *= -1
            di[..., 0] *= -1
        We = Sz["We"][idx, k]
        ids = np.concatenate([cont, iris])
        dh = np.concatenate([dc, di], 1) * We[:, None, None]
        X = Sz["Xeye"][idx, k] + np.einsum("nij,nkj->nki", Rm, dh)                  # projected (DEPTH) positions
        Xr = Sz["Xeye_rep"][idx, k] + np.einsum("nij,nkj->nki", Rm, dh)              # reported depth
        lm[:, ids, 0] = (K[:, None, 0] * X[..., 0] / X[..., 2] + K[:, None, 2]) / CW
        lm[:, ids, 1] = (K[:, None, 1] * X[..., 1] / X[..., 2] + K[:, None, 3]) / CH
        lm[:, ids, 2] = (Xr[..., 2] - dist[:, None]) * K[:, None, 0] / dist[:, None] / CW
    return lm, pick


def synth_features(Sz, idx, dR, donors, liod_d, rng, dR_mesh=None, keep_lm=True):
    """Eye-net features (73 per eye) of synthetic rows; with dR_mesh also the mesh slot (same donor row, its mesh-minus-float
    residual; rt3_g2 run_both layout: [eye net 73, mesh 73, log outer-corner distance px] = 147 per eye). keep_lm=False returns
    None for lm and frees it before the mesh pass (memory; the features are the same)."""
    lm, pick = eye_points_noisy(Sz, idx, dR, donors, liod_d, rng)
    n = len(idx)
    K, ray, Rfit = Sz["K"][idx], Sz["ray"][idx], Sz["Rfit"][idx]
    eng, raw, vis, Hr = B.featurize(lm, np.full(n, CW), np.full(n, CH), K, ray, Rfit)
    Y = eye_target(Hr, ray, Sz["label"][idx])
    X = np.concatenate([eng, raw], 2).astype(np.float64)
    del eng, raw
    if dR_mesh is not None:
        px = lm[:, [33, 263], :2] * [CW, CH]
        size = np.log(np.linalg.norm(px[:, 0] - px[:, 1], axis=-1))
        if not keep_lm:
            lm = None
        lmm, _ = eye_points_noisy(Sz, idx, dR_mesh, donors, liod_d, rng, pick=pick)
        em, rm, _, _ = B.featurize(lmm, np.full(n, CW), np.full(n, CH), K, ray, Rfit)
        del lmm
        X = np.concatenate([X, np.concatenate([em, rm], 2), np.repeat(size[:, None, None], 2, 1)], 2)
    if not keep_lm:
        lm = None
    return X, vis.astype(np.float64), Y, Hr, lm, pick


def gen(points, n_target):
    fz = np.load(BLD / f"s_fit_{points}.npz")
    fj = json.loads((RES / f"s_fit_{points}.json").read_text())
    A = fz["A"]
    Bf = fz["B_face"] if FACE_MOVES else None
    src = sources(points)
    rng = np.random.default_rng(SEED)
    # lift / project closure on the sources themselves (camera of the source row): pixel error must be ~0
    from tools.gaze_eval.arms.v9 import board_residuals
    res = board_residuals()
    keep = {k: [] for k in ("face_i", "lm", "K", "Rt", "label", "rc", "Xeye", "Xeye_rep", "e_new", "gain", "scene")}
    # per-person response gains (horizontal, vertical), one pair per source face, log-normal with the measured spread
    pg = np.exp(rng.normal(0, 1, (len(src["face"]), 2)) * np.array([fj["person_gain"]["log_sd_h"], fj["person_gain"]["log_sd_v"]]))
    subj_keys, first, cnt = np.unique(src["key"], return_index=True, return_counts=True)
    assert (np.diff(np.searchsorted(src["key"], subj_keys)) >= 0).all() and (src["key"][:-1] <= src["key"][1:]).all()
    got = 0
    while got < n_target:
        m = 20000
        q = rng.integers(0, len(subj_keys), m)                 # subject uniform, then one of its source faces
        fi = first[q] + (rng.random(m) * cnt[q]).astype(int)
        s = sample_scene(rng, m)
        e_new = np.stack([s["eye_yaw"], s["eye_pitch"]], 1)
        gain = pg[fi]
        face = move_eyes(src["face"][fi], src["e_src"][fi], e_new, A, gain, Bf)
        lm, K, Rcam, label, rc, X, Xp = render(face, s)
        ah = FX.ray_angles(Rcam, rc)
        gc = np.degrees(np.arccos(np.clip(-(label * rc).sum(-1), -1, 1)))
        px = lm[..., :2] * [CW, CH]
        ok = (np.abs(ah[:, 0]) <= RANGES["head_ray_max"][0]) & (np.abs(ah[:, 1]) <= RANGES["head_ray_max"][1]) \
            & (gc <= RANGES["gaze_cam_max"]) & (s["iod_px"] >= RANGES["iod_px"][0]) & (s["iod_px"] <= RANGES["iod_px"][1]) \
            & (px[..., 0] > 0).all(1) & (px[..., 0] < CW).all(1) & (px[..., 1] > 0).all(1) & (px[..., 1] < CH).all(1) \
            & (X[..., 2] > 0.05).all(1)
        j = np.flatnonzero(ok)[:n_target - got]
        Xe = np.stack([Xp[:, np.concatenate(eye_ids(k))] for k in (0, 1)], 1)
        Xr = np.stack([X[:, np.concatenate(eye_ids(k))] for k in (0, 1)], 1)
        for k_, v_ in (("face_i", fi), ("lm", lm), ("K", K), ("Rt", Rcam), ("label", label), ("rc", rc), ("Xeye", Xe), ("Xeye_rep", Xr),
                       ("e_new", e_new), ("gain", gain)):
            keep[k_].append(v_[j])
        keep["scene"].append({k_: v_[j] for k_, v_ in s.items()})
        got += len(j)
        print("gen", got, "accept", round(float(ok.mean()), 3), flush=True)
    Sz = {k: np.concatenate(v) for k, v in keep.items() if k != "scene"}
    for k_ in keep["scene"][0]:
        Sz[k_] = np.concatenate([q[k_] for q in keep["scene"]])
    n = len(Sz["lm"])
    fi = Sz["face_i"]
    cw = [src["face"][:, eye_ids(k)[0][[0, 8]]][fi] for k in (0, 1)]   # corner points only (not all 478 points of every row)
    Sz["We"] = np.stack([np.linalg.norm(c[:, 0] - c[:, 1], axis=-1) for c in cw], 1)
    del cw
    # mesh points: one board-minus-twin residual on the 98 tokens (pixels x row IOD px), as rt3_g1b
    pick = rng.integers(len(res), size=n)
    lm_mesh = Sz["lm"].copy()
    lm_mesh[:, D.TOK, 0] += res[pick, :, 0] * Sz["iod_px"][:, None] / CW
    lm_mesh[:, D.TOK, 1] += res[pick, :, 1] * Sz["iod_px"][:, None] / CH
    ray = ray_of(lm_mesh, Sz["K"])
    Rfit0 = fits_parallel(lm_mesh, Sz["K"], ray)
    okf = np.isfinite(Rfit0).all((1, 2))
    print("fits finite", int(okf.sum()), "of", n, flush=True)
    Rfit = np.full_like(Rfit0, np.nan)
    Rfit[okf], syn_head = head_response(Rfit0[okf], Sz["Rt"][okf], ray[okf], src["key"][fi][okf], fj["head_fit"], rng)
    Sz.update(lm_mesh=lm_mesh, ray=ray, Rfit0=Rfit0, Rfit=Rfit, board_pick=pick, src_key=src["key"][fi], src_set=src["set"][fi],
              src_subject=src["subject"][fi], src_row=src["row"][fi], e_src=src["e_src"][fi])
    after = head_stats(Rfit[okf], Sz["Rt"][okf], ray[okf], src["key"][fi][okf])
    d_ = FX.ray_angles(Rfit0[okf], ray[okf]) - FX.ray_angles(Sz["Rt"][okf], ray[okf])
    g_ = src["key"][fi][okf]
    hc = np.linalg.lstsq(within(regressors(Sz["e_new"][okf, 0], Sz["e_new"][okf, 1], 0), g_), within(d_, g_), rcond=None)[0]
    head_vs_gaze = dict(note="synthetic: raw fit minus true head, ray-frame angle per degree of eye-in-head", yaw_per_deg_yaw=round(float(hc[0, 0]), 3),
                        pitch_per_deg_pitch_up=round(float(hc[1, 1]), 3), pitch_per_deg_pitch_down=round(float(hc[2, 1]), 3),
                        device_columbia=fj.get("face_response", {}).get("fraction_of_geometric", {}).get("head_fit_vs_gaze"))
    # default eye-net points (donors: the whole donor pool) and closure: synthetic response against the device's
    p, blk, t, nd = prepare_table(points)
    dR, okd, liod = donor_table(t, blk, nd, points)
    donors = np.flatnonzero(okd)
    idx = np.flatnonzero(okf)
    X, V, Y, Hr, lm_en, dpick = synth_features(Sz, idx, dR, donors, liod, np.random.default_rng(SEED + 1))
    Sz["lm_en"] = np.full_like(Sz["lm"], np.nan)
    Sz["lm_en"][idx] = lm_en
    yaw, pitch = G.yaw_pitch_deg(Y)
    near = (np.abs(yaw) < 20) & (np.abs(pitch) < 15) & np.isfinite(X).all((1, 2))
    A_syn, _, nsyn = eye_response(X[:, :, 15:], X[:, :, :15], Y, np.full(len(idx), "synth"), Sz["src_key"][idx], rows=near)
    et = np.einsum("nji,nj->ni", Sz["Rt"][idx], Sz["label"][idx])
    A_syn_t, _, _ = eye_response(X[:, :, 15:], X[:, :, :15], et, np.full(len(idx), "synth"), Sz["src_key"][idx], rows=near)
    rng_info = {k: [float(np.min(Sz[k])), float(np.max(Sz[k]))] for k in ("eye_yaw", "eye_pitch", "head_yaw", "head_pitch", "cam_az",
                                                                             "cam_el", "dist", "fx", "iod_px")}
    gy, gp = G.yaw_pitch_deg(Sz["label"])
    rng_info["gaze_cam_yaw_p5_p95"] = np.percentile(gy, [5, 95]).tolist()
    rng_info["gaze_cam_pitch_p5_p95"] = np.percentile(gp, [5, 95]).tolist()
    _, pt_ = G.yaw_pitch_deg(Y)
    rng_info["target_pitch_p5_p95"] = np.percentile(pt_, [5, 95]).tolist()
    info = dict(what="Track S synthetic rows (rt3_synth.py gen)", points=points, label="synthetic", rows=int(n), fits_finite=int(okf.sum()),
                sources=dict(faces=int(len(src["key"])), subjects=int(len(subj_keys)),
                             per_set={s_: int(len(np.unique(src["key"][src["set"] == s_]))) for s_ in np.unique(src["set"])}),
                ranges=RANGES, drawn=rng_info,
                head_fit=dict(device=fj["head_fit"], synthetic_raw_fit=syn_head, synthetic_after_response=after, vs_gaze=head_vs_gaze),
                face_moves=FACE_MOVES, depth=DEPTH,
                closure=dict(note="within-source slopes on synthetic rows with |target yaw| < 20 and |pitch| < 15 deg (synthetic), against "
                                  "the device's (host device-path) slopes against the model's target",
                             rows=nsyn, synthetic_vs_model_target=key_slopes(A_syn), synthetic_vs_true_eye=key_slopes(A_syn_t),
                             device_vs_model_target=fj["eye_response"]["pooled_vs_model_target"]))
    np.savez(BLD / f"synth_{points}.npz", **{k: v for k, v in Sz.items()}, info=np.array(json.dumps(info)))
    (RES / f"s_gen_{points}.json").write_text(json.dumps(info, indent=1, default=float) + "\n")
    print(json.dumps(info, indent=1, default=float)[:6000])


def twin(points, depths=None):
    """Per-camera geometry closure on SJTUgaze: a synthetic twin of each real device row (every 2nd-3rd row, ~8,000) with the real
    row's lens, face position and size, head R (its R_fit) and eye-in-head (its target), a random source face, clean eye points (no
    donor noise, no per-person gain). Reports per camera the mean per-eye features (synthetic / float pair / eye net) and the
    parallax leakage: within-subject slope of each feature on u(head-to-ray angle) next to u(eye-in-head), for each DEPTH setting."""
    from tools.gaze_eval.arms import rt3_g1b as B_
    A = np.load(BLD / f"s_fit_{points}.npz")["A"]
    Bf = np.load(BLD / f"s_fit_{points}.npz")["B_face"] if FACE_MOVES else None
    blk = G1.load("eyenet")
    mesh = G1.load("mesh")["device"]
    dv, pr = blk["device"], blk["pair"]
    P = np.load(B_.PREP)
    src = sources(points)
    rng = np.random.default_rng(1)
    sj = np.flatnonzero((dv["set"] == "sjtugaze") & np.isfinite(dv["eng_fit"]).all((1, 2)) & np.isfinite(pr["eng_fit"]).all((1, 2)))
    sj = sj[:: max(1, len(sj) // 8000)]
    n = len(sj)
    K, ray = P["K_dev"][sj], dv["ray_used"][sj]
    Rc = np.einsum("nji,njk->nik", ray_rotation(ray), dv["Hr_fit"][sj])
    e = eye_target(dv["Hr_fit"][sj], ray, dv["label"][sj])
    ye, pe = G.yaw_pitch_deg(e)
    ah = FX.ray_angles(Rc, ray)
    px = P["lm_dev"][sj][:, [33, 263], :2].astype(float) * [CW, CH]
    iod_px = np.linalg.norm(px[:, 0] - px[:, 1], axis=-1)
    subs, cams = dv["subject"][sj].astype(str), dv["camera"][sj].astype(str)
    fi = rng.integers(0, len(src["face"]), n)
    face0 = move_eyes(src["face"][fi], src["e_src"][fi], np.stack([ye, pe], 1), A, None, Bf)
    iod_m = np.full(n, 0.063)
    dist = K[:, 0] * iod_m / iod_px

    def feats(dep):
        global DEPTH
        keep = DEPTH
        DEPTH = dep
        fp = flatten_eyes(face0)
        DEPTH = keep
        Xp = np.einsum("nij,nkj->nki", Rc, fp * iod_m[:, None, None]) + (dist[:, None] * ray)[:, None]
        X = np.einsum("nij,nkj->nki", Rc, face0 * iod_m[:, None, None]) + (dist[:, None] * ray)[:, None]
        lm = np.stack([(K[:, None, 0] * Xp[..., 0] / Xp[..., 2] + K[:, None, 2]) / CW, (K[:, None, 1] * Xp[..., 1] / Xp[..., 2] + K[:, None, 3]) / CH,
                       (X[..., 2] - dist[:, None]) * K[:, None, 0] / dist[:, None] / CW], -1)
        eng, _, vis, _ = F.features(lm, np.full(n, CW), np.full(n, CH), K, ray_of(lm, K), Rc)
        return eng, vis

    def leak(E):
        out = {}
        for nm, j, ax in (("iris_plane_x", [0], 0), ("eyeball_x", [2], 0), ("iris_plane_y", [1], 1), ("eyeball_y", [3], 1),
                          ("upper_lid", list(range(4, 9)), 1), ("lower_lid", list(range(9, 14)), 1)):
            co = []
            for k in (0, 1):
                sg = -1 if (k == 1 and ax == 0) else 1
                X_ = within(np.stack([u_deg(sg * (ye if ax == 0 else pe)), u_deg(sg * ah[:, ax])], 1), subs)
                co.append(np.linalg.lstsq(X_, within(E[:, k, j].mean(-1).astype(float)[:, None], subs)[:, 0], rcond=None)[0])
            c = np.mean(co, 0)
            out[nm] = dict(per_deg_eye=round(float(c[0]), 4), per_deg_head_to_ray=round(float(c[1]), 4))
        return out

    def means(E, V):
        S_ = np.concatenate([E[..., [0, 1, 2, 3]], E[..., 4:9].mean(-1, keepdims=True), E[..., 9:14].mean(-1, keepdims=True),
                             E[..., 14:15], V[..., None]], -1)
        return {c: np.round(S_[cams == c].mean(0), 3).tolist() for c in D.SJTU_CAMS}

    res = dict(label="real: host device-path (eye net, mesh) / host float (pair) on SJTUgaze device rows; twins: synthetic",
               rows=int(n), mean_columns=["iris_plane_x", "iris_plane_y", "eyeball_x", "eyeball_y", "upper_lid", "lower_lid", "iris_ratio", "vis"],
               real=dict(eyenet=dict(leak=leak(dv["eng_fit"][sj]), means=means(dv["eng_fit"][sj], dv["vis_fit"][sj])),
                         float_pair=dict(leak=leak(pr["eng_fit"][sj]), means=means(pr["eng_fit"][sj], pr["vis_fit"][sj])),
                         mesh=dict(leak=leak(mesh["eng_fit"][sj]))), synthetic={})
    for dep in depths or (dict(iris=1.0, lower=1.0, upper=1.0), DEPTH):
        E, V = feats(dep)
        res["synthetic"][json.dumps(dep)] = dict(leak=leak(E), means=means(E, V))
    (RES / f"s_twin_{points}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1)[:8000])


def check_lift(points="single", n=200):
    """Lift a few source rows and re-project them with their own camera: pixel error of every landmark (should be ~1e-9 px)."""
    z = np.load(F.OUT, allow_pickle=False)
    P = np.load(B.PREP, allow_pickle=False)
    i = np.flatnonzero(np.isfinite(z["float__Hr_fit"]).all((1, 2)) & np.isfinite(P["lm_fl"]).all((1, 2)))[:n]
    lm, W, H, K, ray, Hr = P["lm_fl"][i].astype(np.float64), P["W_fl"][i], P["H_fl"][i], P["K_fl"][i], z["float__ray_used"][i], z["float__Hr_fit"][i]
    Pp = F.ray_points(lm, W, H, K, ray)
    d = 1.0 + Pp[..., 2]
    X = np.stack([Pp[..., 0] * d, Pp[..., 1] * d, d], -1)
    c = 0.5 * (X[:, 33] + X[:, 263])
    face = lift(lm, W, H, K, ray, Hr)
    iod = np.linalg.norm(np.einsum("nji,nkj->nki", Hr, X - c[:, None])[:, 33] - np.einsum("nji,nkj->nki", Hr, X - c[:, None])[:, 263], axis=-1)
    Xr = np.einsum("nij,nkj->nki", Hr, face * iod[:, None, None]) + c[:, None]
    Xc = np.einsum("nji,nkj->nki", ray_rotation(ray), Xr)
    u = K[:, None, 0] * Xc[..., 0] / Xc[..., 2] + K[:, None, 2]
    v = K[:, None, 1] * Xc[..., 1] / Xc[..., 2] + K[:, None, 3]
    err = np.hypot(u - lm[..., 0] * W[:, None], v - lm[..., 1] * H[:, None])
    print("lift/project max px error", float(err.max()))
    # rot_ypr convention
    f = rot_ypr(np.array([20.0]), np.array([-10.0]), np.array([5.0])) @ np.array([0, 0, -1.0])
    print("rot_ypr forward yaw/pitch", G.yaw_pitch_deg(f[0]))
    return float(err.max())


# ------------------------------------------------------------------------------------------------ run
def glance(pred, lab, sub, m):
    """Glance separation (no-label baseline frame): per-subject median yaw / pitch removed from prediction and label; negatives =
    rows whose relative label is within 5 deg of the median; positives = relative label offset > T (15, 25 deg) whose dominant axis is
    down (pitch < 0), up or sideways (|yaw|); score = the prediction's relative pitch (sign by direction) or |relative yaw|. AUC and
    detection rate at the score threshold giving 1 % false alarms on the negatives."""
    yp, pp = G.yaw_pitch_deg(pred[m])
    yl, pl = G.yaw_pitch_deg(lab[m])
    su = sub[m]
    for u in np.unique(su):
        k = su == u
        yp[k] -= np.median(yp[k]); pp[k] -= np.median(pp[k])
        yl[k] -= np.median(yl[k]); pl[k] -= np.median(pl[k])
    off = np.hypot(yl, pl)
    neg = off < 5
    out = {}
    for T in (15, 25):
        for name, pos, score in (("down", (off > T) & (-pl >= np.abs(yl)), -pp), ("up", (off > T) & (pl >= np.abs(yl)), pp),
                                 ("sideways", (off > T) & (np.abs(yl) > np.abs(pl)), np.abs(yp))):
            sn = score if name != "sideways" else score
            if pos.sum() < 20 or neg.sum() < 100:
                out[f"{name}>{T}"] = dict(n_pos=int(pos.sum()))
                continue
            a, b = sn[pos], sn[neg]
            auc = float((np.searchsorted(np.sort(b), a, side="left").sum() + 0.5 * (np.searchsorted(np.sort(b), a, side="right")
                                                                                - np.searchsorted(np.sort(b), a, side="left")).sum()) / (len(a) * len(b)))
            thr = np.quantile(b if name != "sideways" else b, 0.99)
            out[f"{name}>{T}"] = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), auc=round(auc, 3), det_at_1pct_fa=round(float((a > thr).mean()), 3))
    return out


def _fold_load(path, names):
    """A saved fold -> (idx, {name: preds}, synth rows, donors), or None when the file is missing, unreadable or lacks a line."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if not set(names) <= set(z["names"].tolist()):
                return None
            return z["idx"], {a: z[a] for a in names}, int(z["synth_rows"]), int(z["donors"])
    except Exception:
        return None


def _fold_save(path, idx, fp, nsyn, ndon, meta):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, idx=idx, names=np.array(sorted(fp)), synth_rows=nsyn, donors=ndon, meta=json.dumps(meta), **fp)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)


R192CF = D.WT / "build_models/gaze/rt3/feats_r192_cf.npz"   # cross-fitted eye-net points on R192 crops (rt3_r192cf)
GLANCE_R192CF = D.WT / "build_models/gaze/rt3/preds_glance_r192cf.npz"   # Track G's real-only lines on that front


def r192cf_inputs(t, blk, nd):
    """The cross-fitted R192 front, exactly as rt3_glance.setup('r192cf'): device rows take R192's eye-net features (en), mesh
    features, visibility, head fit Hr and ray; rows where R192 found no face are NaN. Float rows unchanged. Also the noise donors
    on this front: R192 eye-net raw minus the same frame's float raw (and R192 mesh raw minus float raw), log outer-corner
    distance of R192's landmarks. Each archive array read once. -> (Xp 147 per eye, dR, dRm, ok donors, log IOD)"""
    with np.load(R192CF, allow_pickle=False) as r:
        assert (r["row_index"] == t["row_index"][:nd]).all() and (r["subject"] == t["subject"][:nd]).all()
        en_e, en_r, me_e, me_r = r["en__eng_fit"], r["en__raw_fit"], r["mesh__eng_fit"], r["mesh__raw_fit"]
        bad = ~(r["ok"] & np.isfinite(en_e).all((1, 2)) & np.isfinite(me_e).all((1, 2)))
        vis, Hr_, ray_ = r["en__vis_fit"], r["en__Hr_fit"], r["ray_used"]
        px_d = r["lm_r"][:, [33, 263], :2].astype(np.float64) * [CW, CH]
    Xe = np.concatenate([t["eng_fit"], t["raw_fit"]], 2).astype(np.float64)
    Xme = Xe.copy()
    Xe[:nd] = np.concatenate([en_e, en_r], 2)
    Xme[:nd] = np.concatenate([me_e, me_r], 2)
    Xe[:nd][bad] = np.nan
    for k, v in (("vis_fit", vis), ("Hr_fit", Hr_), ("ray_used", ray_)):
        t[k] = t[k].copy()
        t[k][:nd] = v
    with np.load(B.PREP, allow_pickle=False) as P:
        lm_fl, W_fl, H_fl = P["lm_fl"][:, [33, 263], :2].astype(np.float64), P["W_fl"], P["H_fl"]
    px_f = lm_fl * np.stack([W_fl, H_fl], 1)[:, None]
    liod = np.log(np.linalg.norm(px_d[:, 0] - px_d[:, 1], axis=-1))
    size = np.concatenate([liod, np.log(np.linalg.norm(px_f[:, 0] - px_f[:, 1], axis=-1))])
    Xp = np.concatenate([Xe, Xme, np.repeat(size[:, None, None], 2, 1)], 2)
    pair = blk["pair"]["raw_fit"]
    dR = (en_r - pair).astype(np.float64)
    dRm = (me_r - pair).astype(np.float64)
    okd = np.isfinite(dR).all((1, 2)) & np.isfinite(dRm).all((1, 2)) & ~bad & np.isfinite(liod)
    return Xp, dR, dRm, okd, liod


def _mem(tag):
    """RT3_MEMLOG=1: print this process's current and peak RSS (GB) at a stage (memory measurement only)."""
    if os.environ.get("RT3_MEMLOG"):
        import resource
        cur = [x for x in open("/proc/self/status").read().splitlines() if x.startswith("VmRSS")][0].split()[1]
        print("mem", tag, "rss", round(int(cur) / 1e6, 2), "peak", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
              "GB", flush=True)


def _trim():
    """Give freed heap back to the system between folds (glibc keeps it otherwise: RSS grew 2.3 -> 4.1 GB after one fold)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def synth_features_chunked(Sz, idx, dR, donors, liod_d, rng, dR_mesh=None, chunk=5000):
    """synth_features over idx in chunks (bounded memory; the rng is drawn chunk by chunk in row order) -> X, V, Y."""
    Xs, Vs, Ys = [], [], []
    for a in range(0, len(idx), chunk):
        X, V, Y, _, _, _ = synth_features(Sz, idx[a:a + chunk], dR, donors, liod_d, rng, dR_mesh=dR_mesh, keep_lm=False)
        Xs.append(X); Vs.append(V); Ys.append(Y)
    if not Xs:
        return np.zeros((0, 2, 147 if dR_mesh is not None else 73)), np.zeros((0, 2)), np.zeros((0, 3))
    return np.concatenate(Xs), np.concatenate(Vs), np.concatenate(Ys)


def run(points, shares, steps, lines=LINES, only=None, synth_only=True, procs=4, front="256", synth_subset=0, glance=True):
    import torch
    from tools.gaze_eval.arms import rt3_g2 as G2
    from tools.gaze_eval.arms.run import folds
    torch.set_num_threads(procs)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p, blk, t, nd = prepare_table(points)
    n = len(t["label"])
    both = any(v in ("bins_both", "bins_gate") for v, _ in lines)
    if front == "r192cf":
        assert points == "cf", "the R192 front exists with cross-fitted eye-net points only"
        Xp, dR, dRm, okd, liod = r192cf_inputs(t, blk, nd)
        if not both:
            Xp = Xp[..., :73]
            dRm = None
        both = False                                       # inputs already built
    else:
        Xp = np.concatenate([t["eng_fit"], t["raw_fit"]], 2).astype(np.float64)
    ray, Hr = t["ray_used"], t["Hr_fit"]
    if both:                                               # rt3_g2 run_both inputs: [eye net, mesh, log outer-corner distance px]
        from tools.gaze_eval.arms import rt3_g1b as B_
        mesh = {"device": {k: v for k, v in G1.load("mesh")["device"].items() if k in ("eng_fit", "raw_fit")}}   # only these are used
        P = np.load(B_.PREP, allow_pickle=False)
        px_d = P["lm_dev"][:, [33, 263], :2].astype(np.float64) * [CW, CH]
        px_f = P["lm_fl"][:, [33, 263], :2].astype(np.float64) * np.stack([P["W_fl"], P["H_fl"]], 1)[:, None]
        size = np.log(np.concatenate([np.linalg.norm(px_d[:, 0] - px_d[:, 1], axis=-1), np.linalg.norm(px_f[:, 0] - px_f[:, 1], axis=-1)]))
        Xme = Xp.copy()
        Xme[:nd] = np.concatenate([mesh["device"]["eng_fit"], mesh["device"]["raw_fit"]], 2)
        Xp = np.concatenate([Xp, Xme, np.repeat(size[:, None, None], 2, 1)], 2)
    Vv = t["vis_fit"].astype(np.float64)
    Y = eye_target(Hr, ray, t["label"])
    ok = np.isfinite(Xp).all((1, 2)) & np.isfinite(Vv).all(1) & np.isfinite(Y).all(1)
    with np.load(BLD / f"synth_{points}.npz", allow_pickle=False) as z:      # only the arrays run() uses (not lm_mesh, lm_en, Rfit0)
        Sz = {k: z[k] for k in ("lm", "iod_px", "Rt", "iod_m", "K", "dist", "We", "Xeye", "Xeye_rep", "ray", "Rfit", "label", "src_key")}
    okS = np.isfinite(Sz["Rfit"]).all((1, 2))
    if front != "r192cf":
        dR, okd, liod = donor_table(t, blk, nd, points)
        dRm = None
        if both:
            dRm = (mesh["device"]["raw_fit"] - blk["pair"]["raw_fit"]).astype(np.float64)
            okd &= np.isfinite(dRm).all((1, 2))
    del blk
    keys = np.char.add(np.char.add(t["set"].astype(str), ":"), t["subject"].astype(str))
    fl = folds(t)
    fl["lodo_lbw"] = (t["set"] != "lbw", t["set"] == "lbw")
    if only:                                               # smoke tests only; the table needs every fold
        fl = {k: v for k, v in fl.items() if k in only}
    names = [f"pereye_{v}_s{int(round(100 * s))}" for v, _ in lines for s in (0.0,) + tuple(shares)]
    names += [f"pereye_{v}_synth_only" for v, _ in lines] if synth_only else []
    preds = {a: {k: np.full((n, 3), np.nan) for k in ("cv", "loco", "lodo", "lbw_held_out")} for a in names}
    info = dict(synth_rows_per_fold={}, donors_per_fold={})
    fsuf = ("" if front == "256" else f"_{front}") + TAG + (f"_sub{synth_subset}" if synth_subset else "")
    fdir = BLD / f"s_folds_{points}{fsuf}"
    fdir.mkdir(exist_ok=True)
    meta = dict(points=points, front=front, steps=steps, seed=SEED, depth=DEPTH, share="synthetic fraction of the total training weight")
    for fname, (tr, te) in fl.items():
        kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
        got = _fold_load(fdir / f"{fname}.npz", names)
        if got is not None:
            idx_, fp_, info["synth_rows_per_fold"][fname], info["donors_per_fold"][fname] = got
            for a in names:
                preds[a][kd][idx_] = fp_[a]
            print(fname, "loaded", flush=True)
            continue
        trm = tr & ok
        w = G1.weights(t, trm)
        idx_tr = np.flatnonzero(trm)
        X_tr, V_tr, Y_tr, w_tr = Xp[idx_tr], Vv[idx_tr], Y[idx_tr], w[idx_tr] / w[idx_tr].sum()
        trk, tek = set(keys[tr].tolist()), set(keys[te].tolist())
        allow = okS & np.array([k in trk and k not in tek for k in Sz["src_key"]])
        donors = np.flatnonzero(okd & tr[:nd])
        sidx = np.flatnonzero(allow)
        rng = np.random.default_rng([SEED, zlib.crc32(fname.encode())])
        if synth_subset:                                   # memory / time measurement only
            sidx = np.sort(rng.choice(sidx, min(synth_subset, len(sidx)), replace=False))
        if not shares and not synth_only:                  # real-only replicate: no synthetic rows needed
            sidx = sidx[:0]
        _trim()
        _mem(f"{fname} before synth")
        Xs, Vs, Ys = synth_features_chunked(Sz, sidx, dR, donors, liod, rng, dR_mesh=dRm)
        _mem(f"{fname} synth {len(sidx)}")
        good = np.isfinite(Xs).all((1, 2)) & np.isfinite(Vs).all(1) & np.isfinite(Ys).all(1)
        Xs, Vs, Ys = Xs[good], Vs[good], Ys[good]
        info["synth_rows_per_fold"][fname] = int(len(Xs))
        info["donors_per_fold"][fname] = int(len(donors))
        nf = Xp.shape[-1]
        mu, sd = X_tr.reshape(-1, nf).mean(0), X_tr.reshape(-1, nf).std(0) + 1e-9
        mus, sds = Xs.reshape(-1, nf).mean(0), Xs.reshape(-1, nf).std(0) + 1e-9
        idx = np.flatnonzero(te & ok)
        Xn_tr = ((X_tr - mu) / sd).astype(np.float32)
        Xn_s = ((Xs - mu) / sd).astype(np.float32)
        del X_tr
        fp = {}
        lk = open(GPU_LOCK, "a") if dev == "cuda" else None
        if lk is not None:
            fcntl.flock(lk, fcntl.LOCK_EX)                 # per fold, trainings only
        for v, nb in lines:
            cols = slice(0, 73) if v == "bins" or v == "base" else slice(0, nf)
            for s in (0.0,) + tuple(shares) + ((1.0,) if synth_only else ()):
                # standardised inputs made once per fold, in float64 then rounded to float32: the same values G2.train's
                # float32 tensor held when it was given the float64 array (memory: no float64 copies per training)
                if s == 0.0:
                    XX, VV, YY, ww, m_, s_ = Xn_tr, V_tr, Y_tr, w_tr, mu, sd
                    name = f"pereye_{v}_s0"
                elif s == 1.0:
                    XX, VV, YY, ww, m_, s_ = ((Xs - mus) / sds).astype(np.float32), Vs, Ys, np.full(len(Xs), 1.0 / len(Xs)), mus, sds
                    name = f"pereye_{v}_synth_only"
                else:
                    XX = np.concatenate([Xn_tr, Xn_s])
                    VV = np.concatenate([V_tr, Vs])
                    YY = np.concatenate([Y_tr, Ys])
                    ww = np.concatenate([(1 - s) * w_tr, np.full(len(Xs), s / len(Xs))])
                    m_, s_ = mu, sd
                    name = f"pereye_{v}_s{int(round(100 * s))}"
                m = G2.train(XX[..., cols], YY, ww, VV, nb, steps=steps, dev=dev, gate=v == "bins_gate")
                del XX
                e = G2.predict(m, ((Xp[idx] - m_) / s_)[..., cols], Vv[idx], nb, dev=dev)
                fp[name] = G1.to_cam(e, Hr[idx], ray[idx])
                _mem(f"{fname} {name}")
                preds[name][kd][idx] = fp[name]
        if lk is not None:
            torch.cuda.empty_cache()
            fcntl.flock(lk, fcntl.LOCK_UN)
            lk.close()
        _fold_save(fdir / f"{fname}.npz", idx, fp, len(Xs), len(donors), dict(meta, fold=fname, shares=list(shares)))
        print(fname, "done", "synth", len(Xs), "donors", len(donors), flush=True)
        del Xs, Vs, Ys, Xn_tr, Xn_s, V_tr, Y_tr, w_tr
    KD = ("cv", "loco", "lodo", "lbw_held_out")
    if only:
        if front == "r192cf":                              # the real-only line must reproduce Track G's line on the same front
            with np.load(GLANCE_R192CF, allow_pickle=False) as zg:
                for v, _ in lines:
                    for kd in KD:
                        a_ = preds[f"pereye_{v}_s0"][kd]
                        m_ = np.isfinite(a_).all(1)
                        if m_.any():
                            g_ = zg[f"{v}__{kd}"][m_].astype(np.float64)
                            c_ = np.clip(np.sum(unit(a_[m_]) * unit(g_), 1), -1, 1)
                            d_ = np.degrees(np.arccos(c_))
                            print("s0 vs Track G", v, kd, int(m_.sum()), "rows; angle deg median", round(float(np.nanmedian(d_)), 4),
                                  "max", round(float(np.nanmax(d_)), 4), flush=True)
        return
    if front == "r192cf":                                  # Track G's real-only lines on this front (b1f83eb), its common rows
        with np.load(GLANCE_R192CF, allow_pickle=False) as zg:
            for v in ("bins", "bins_both", "bins_gate"):
                preds[f"trackG_r192cf_{v}"] = {k: zg[f"{v}__{k}"].astype(np.float64) for k in KD}
        cm = np.ones(n, bool)
    else:
        g2 = np.load(BLD / "preds_g2.npz", allow_pickle=False)
        for a in ("pereye_bins", "pereye_base", "V9", "shipped"):
            preds[f"g2_{a}" if a.startswith("pereye") else a] = {k: g2[f"{a}__{k}"].astype(np.float64) for k in KD}
        cm = g2["common"].copy()
    for a, Pp in preds.items():
        cm &= np.isfinite(Pp["cv"]).all(1)
    res = dict(what="Track S: real only vs real + synthetic (rt3_synth.py run)", points=points, shares=list(shares), steps=steps,
               labels=dict(device="host device-path", float="host float", synthetic_training_rows="synthetic"),
               rows=dict(common=int(cm.sum())), info=info, table=G1.report(preds, t, cm), depth=DEPTH,
               front=front, share_definition="s = synthetic rows' fraction of the total training weight (real rows keep 1 - s); "
               "synthetic : real weight ratio = s / (1 - s)", synth_subset=synth_subset)
    from tools.gaze_eval.arms.rt3_glance import glance_block
    sets, sub, cam, kind = t["set"].astype(str), t["subject"].astype(str), t["camera"].astype(str), t["kind"]
    grp = np.array([f"{a}|{b}|{c}" for a, b, c in zip(sets, sub, cam)])
    drv = np.array([f"{a}|{b}" for a, b in zip(sets, sub)])
    dvm = cm & (kind == 1)
    sj, un = dvm & (sets == "sjtugaze"), dvm & t["eyenet_unseen"]
    lo = cm & np.isin(sets, D.LODO_SETS) & np.where(np.isin(sets, G1.FLOAT_ONLY), kind == 0, kind == 1)
    res["glance"] = {} if not glance else {a: dict(loco_sjtugaze=glance_block(Pp["loco"][sj], t["label"][sj], grp[sj], drv[sj]),
                             eyenet_unseen_cv=glance_block(Pp["cv"][un], t["label"][un], grp[un], drv[un]),
                             lodo_all_sets=glance_block(Pp["lodo"][lo], t["label"][lo], grp[lo], drv[lo])) for a, Pp in preds.items()}
    res["glance_doc"] = "tools/gaze_eval/arms/rt3_glance.py glance_block (Track G's definition), same blocks as glance.json"
    out = RES / f"s_table_{points}{fsuf}.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=float) + "\n")
    os.replace(tmp, out)
    outp = BLD / f"preds_s_{points}{fsuf}.npz"
    tmpp = outp.with_name(outp.stem + ".tmp.npz")
    np.savez(tmpp, **{f"{a}__{k}": v.astype(np.float32) for a, Pp in preds.items() for k, v in Pp.items()}, common=cm)
    os.replace(tmpp, outp)
    for a, r in res["table"].items():
        print(a, {s: round(r["cv"][s]["subject_mean"], 2) for s in ("lbw", "mpiifacegaze", "sjtugaze", "columbia")},
              "loco", round(r["loco_aggregate"], 2), round(r["loco_pooled_pitch"]["pitch_gain"], 2),
              {c: round(r["loco"][c]["pitch_gain"], 2) for c in D.SJTU_CAMS}, "lodo", round(r["lodo_aggregate"], 2),
              "lbwheld", round(r["lbw_held_out"]["subject_mean"], 2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fit", "gen", "run", "check", "twin"))
    ap.add_argument("--points", choices=tuple(POINTS), default="single")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--shares", default=",".join(str(s) for s in SHARES), help="'none': real-only line only (replicate runs)")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lines", default="base,bins")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--only", default="", help="comma-separated folds (smoke test)")
    ap.add_argument("--no-synth-only", action="store_true", help="skip the synthetic-only line")
    ap.add_argument("--procs", type=int, default=4, help="torch CPU threads")
    ap.add_argument("--front", choices=("256", "r192cf"), default="256", help="r192cf: device rows on the cross-fitted R192 front")
    ap.add_argument("--no-glance", action="store_true", help="skip the glance block (slow; rt3_synth_cmp scores down > 15 deg)")
    ap.add_argument("--synth-subset", type=int, default=0, help="synthetic rows per fold (memory / time measurement only)")
    a = ap.parse_args()
    pts = set_points(a.points)
    if a.stage == "fit":
        fit(pts)
    elif a.stage == "gen":
        gen(pts, a.n)
    elif a.stage == "twin":
        twin(pts)
    elif a.stage == "check":
        check_lift(pts)
    else:
        global TAG
        TAG = a.tag
        run(pts, () if a.shares == "none" else tuple(float(x) for x in a.shares.split(",")), a.steps, tuple(x for x in LINES if x[0] in a.lines.split(",")),
            [x for x in a.only.split(",") if x], synth_only=not a.no_synth_only, procs=a.procs, front=a.front,
            synth_subset=a.synth_subset, glance=not a.no_glance)


if __name__ == "__main__":
    sys.exit(main())
