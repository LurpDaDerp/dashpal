"""Augmentation variants of the pooled ridge arm (b), selected under PROTOCOL 12.1 CV (orchestrator request after the pooling
diagnostic). Every variant keeps the IOD 40-120 px face-size residuals (12.4). Lambda by inner subject-grouped CV inside every
outer fold (3 inner groups, grid 10^-5..10^0 times the mean diagonal), as A1 did.

Variants (each counted; the count is printed with the result because the same folds carry the 6.3 test):
  V0 a3_setting      : face size + paired sweep head residual dH + 3 deg head noise on every row + focal jitter +-15 % (first table)
  V1 focal_fixed     : V0 without focal jitter. Fix, not removal: the inputs (pixel features normalised by the IOD, matrix head in
                       the ray frame) carry no focal information, so jittering only the labels' ray frame is label noise the model
                       cannot undo; focal robustness is measured by the focal sweep instead
  V2 focal_head_fixed: V1 with the head noise scaled to each row's own residual: a row that gets the measured sweep dH gets no
                       extra 3 deg; rows without one keep 3 deg
  V3 focal_fixed_noDH: V1 without the sweep dH (keeps 3 deg on every row)
  V4 scale_only      : face-size landmark residual dF only (no head noise, no dH, no focal jitter)
Reported per variant: CV LBW / MPII (subject mean), LOCO / LODO aggregates and pooled held-out-camera pitch gain, LBW pitch-to-mean,
the focal sweep (test-time ray from f x 0.8, 0.9, 1.1, 1.2: the device lens uncalibrated) on LBW and MPII CV rows, and far-seat
lines (face-size sweep caches at IOD 45 and 60 px: error and face-found share, LBW and MPII, each subject predicted by its CV
fold's model). Label: host float. Writes tools/models/gaze/results/a3/ablation.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import models as M
from tools.gaze_eval.arms import score as AS
from tools.gaze_eval.arms.run import folds

RES = D.WT / "tools/models/gaze/results/a3/ablation.json"
LAMS = 10.0 ** np.arange(-5, 0.5, 1.0)
FOCAL = (0.8, 0.9, 1.1, 1.2)
VARIANTS = {
    "V0_a3_setting": dict(FOCAL_JITTER=0.15, ROT_SIGMA_DEG=1.75, USE_DH=True, HEAD_NOISE_MODE="add"),
    "V1_focal_fixed": dict(FOCAL_JITTER=0.0, ROT_SIGMA_DEG=1.75, USE_DH=True, HEAD_NOISE_MODE="add"),
    "V2_focal_head_fixed": dict(FOCAL_JITTER=0.0, ROT_SIGMA_DEG=1.75, USE_DH=True, HEAD_NOISE_MODE="either"),
    "V3_focal_fixed_noDH": dict(FOCAL_JITTER=0.0, ROT_SIGMA_DEG=1.75, USE_DH=False, HEAD_NOISE_MODE="add"),
    "V4_scale_only": dict(FOCAL_JITTER=0.0, ROT_SIGMA_DEG=0.0, USE_DH=False, HEAD_NOISE_MODE="add"),
    # variant 6 (orchestrator, one extension only): V1 with the lambda grid extended down to 1e-8 plus plain least squares (0)
    "V6_V1_lambda_ext": dict(FOCAL_JITTER=0.0, ROT_SIGMA_DEG=1.75, USE_DH=True, HEAD_NOISE_MODE="add",
                             _lams=[0.0] + list(10.0 ** np.arange(-8, 0.5, 1.0))),
    # variant 7 (orchestrator, interim): V6 recipe with lambda FIXED at 1e-1 by design choice. Reason: the float-CV lambda (1e-7)
    # gives |W| ~ 20 and fails on the device landmarks (LBW 12.73 device vs 7.83 float, results/a3/v6_device.json); at 1e-1 the
    # device error is within 0.1-0.7 deg of float (build_orch/scratch/arms/v6_lambda_device.py)
    "V7_V6_lambda_fixed_0.1": dict(FOCAL_JITTER=0.0, ROT_SIGMA_DEG=1.75, USE_DH=True, HEAD_NOISE_MODE="add", _lams=[0.1]),
}


# variants whose per-row predictions and per-fold weights are kept: V6 is the frozen base of hybrid v2 (arm_d --v2) and a ranked
# candidate (score.py picks up preds_ridge_v6.npz; Vela graph "linear")
SAVE = {"V6_V1_lambda_ext": "ridge_v6", "V7_V6_lambda_fixed_0.1": "ridge_v7"}


def set_variant(v):
    for k, x in v.items():
        if not k.startswith("_"):
            setattr(M, k, x)


def _X(pool, x):
    return torch.cat([x, torch.ones(len(x), 1)], 1).double()


def _solve(A, b, lam):
    """Ridge solve; lam = 0 is plain least squares, minimum-norm via the pseudo-inverse (the token features hold exactly
    constant columns, e.g. the outer corners after normalisation, so A is singular)."""
    if lam == 0:
        return torch.linalg.pinv(A, hermitian=True) @ b
    reg = lam * A.diagonal().mean() * torch.eye(len(A), dtype=A.dtype)
    reg[-1, -1] = 0
    return torch.linalg.solve(A + reg, b)


def fit_inner(pool, d, tr, seed=D.SEED, lams=LAMS):
    """Augmented normal equations per inner group, lambda by inner CV, final solve on all training rows."""
    keys = np.char.add(np.char.add(d["set"].astype(str), ":"), d["subject"].astype(str))
    subs = np.random.default_rng(seed).permutation(sorted(set(keys[tr].tolist())))
    grp_of = {s: i % 3 for i, s in enumerate(subs)}
    grp = np.array([grp_of.get(k, -1) for k in keys])
    smp = M.Sampler(pool, tr, seed, "cpu")
    A = torch.zeros(3, 402, 402, dtype=torch.float64)
    b = torch.zeros(3, 402, 3, dtype=torch.float64)
    n = int(tr.sum())
    gt = torch.as_tensor(grp)
    for i in range(0, n, 65536):
        x, H, y = smp.batch(min(65536, n - i))
        X = _X(pool, x)
        g = gt[smp.last[0]]
        for q in range(3):
            m = g == q
            A[q] += X[m].T @ X[m]
            b[q] += X[m].T @ y[m].double()
    tot_A, tot_b = A.sum(0), b.sum(0)
    rng = np.random.default_rng(seed)
    err = np.zeros(len(lams))
    for q in range(3):
        Aq, bq = tot_A - A[q], tot_b - b[q]
        idx = np.flatnonzero(tr & (grp == q))
        idx = rng.choice(idx, min(len(idx), 30000), replace=False)
        j = torch.as_tensor(idx)
        X = _X(pool, pool.inputs(pool.F[j], pool.H[j]))
        y = (M.ray_rot_t(pool.ray[j]) @ pool.label[j][..., None])[..., 0].double()
        for li, lam in enumerate(lams):
            W = _solve(Aq, bq, lam)
            p = torch.nn.functional.normalize(X @ W, dim=-1)
            err[li] += torch.rad2deg(torch.arccos((p * y).sum(1).clamp(-1, 1))).mean().item()
    lam = float(lams[int(np.argmin(err))])
    return _solve(tot_A, tot_b, lam).float(), lam


@torch.no_grad()
def g_ray(pool, W, F, H):
    x = pool.inputs(torch.as_tensor(F, dtype=torch.float32), torch.as_tensor(H, dtype=torch.float32))
    return torch.nn.functional.normalize(torch.cat([x, torch.ones(len(x), 1)], 1) @ W, dim=-1).numpy().astype(np.float64)


def to_cam(gr, ray, focal=1.0):
    ray = np.asarray(ray, np.float64)
    r = np.concatenate([ray[:, :2] / ray[:, 2:3] / focal, np.ones((len(ray), 1))], 1)
    return G.cam_from_ray(gr, G.unit(r))


def far_seat(pool, Ws, ft):
    """Face-size sweep caches (IOD 45 / 60 px, LBW and MPIIFaceGaze, all pool subjects): each subject by its CV fold's model."""
    out = {}
    for iod in (45, 60):
        for s in ("lbw", "mpiifacegaze"):
            errs, subs, found, total = [], [], 0, 0
            for f in sorted((D.WT / f"build_models/gaze/sweep/iod{iod}/{s}").glob("*.npz")):
                z = np.load(f)
                sub = str(z["subject"][0]) if len(z["subject"]) else None
                total += int(z["rows_total"])
                if sub is None:
                    continue
                lm = z["lm"][:, D.TOK, :2].astype(np.float64) * np.array([640.0, 480.0])
                F, iodp = D.face_coords(lm)
                H = D.head_ray_from_matrix(z["matrix"]).reshape(-1, 9)
                K = z["K_dev"]
                ray = D.ray_from_px(0.5 * (lm[:, D.I33] + lm[:, D.I263]), K)
                ok = np.isfinite(F).all((1, 2)) & np.isfinite(H).all(1) & np.isfinite(ray).all(1) & np.isfinite(z["label"]).all(1)
                found += int(ok.sum())
                if not ok.any():
                    continue
                gr = g_ray(pool, Ws[ft[s][sub]], F[ok], H[ok])
                errs.append(G.ang_err(to_cam(gr, ray[ok]), z["label"][ok]))
                subs.append(np.full(int(ok.sum()), sub))
            e, sb = np.concatenate(errs), np.concatenate(subs)
            out[f"{s}_iod{iod}"] = dict(subject_mean=S.error_block(e, sb)["subject_mean"], face_found_share=found / max(total, 1),
                                        rows_total=total)
    return out


def main(only=None):
    torch.set_num_threads(8)
    p = load_protocol()
    d, _ = D.load_pool()
    D.check_pool(d, p)
    pool = M.Pool(d, "cpu")
    ft = D.fold_table(p)
    ship = np.full((len(d["F"]), 3), np.nan)
    for s in D.TRAIN_SETS:
        m = d["set"] == s
        ship[m] = D.shipped_float(s, d["row_index"][m])
    fl = folds(d)
    res = json.loads(RES.read_text()) if RES.exists() else dict(
        what=__doc__.split("\n")[0], label="host float", variants={},
        variant_count_note="every variant tried on the CV folds is listed here; the same folds carry the 6.3 test")
    lab = d["label"].astype(np.float64)
    for name, v in VARIANTS.items():
        if only and name not in only:
            continue
        set_variant(v)
        n = len(lab)
        pred = {k: np.full((n, 3), np.nan) for k in ("cv", "loco", "lodo")}
        gr_cv = np.full((n, 3), np.nan)
        Ws, lams, Wall = {}, {}, {}
        for fname, (tr, te) in fl.items():
            W, lam = fit_inner(pool, d, tr, lams=v.get("_lams", LAMS))
            lams[fname] = lam
            Wall[fname] = W
            kind = "cv" if fname.startswith("cv") else fname.split("_")[0]
            idx = np.flatnonzero(te)
            gr = g_ray(pool, W, d["F"][idx], d["H"][idx])
            pred[kind][idx] = to_cam(gr, d["ray"][idx])
            if kind == "cv":
                Ws[int(fname[2:])] = W
                gr_cv[idx] = gr
        if name in SAVE:
            np.savez(D.WT / f"build_models/gaze/arms/preds_{SAVE[name]}.npz", **{k: x.astype(np.float32) for k, x in pred.items()})
            np.savez(D.WT / f"build_models/gaze/arms/W_{SAVE[name]}.npz", **{f: Wf.numpy() for f, Wf in Wall.items()},
                     lambdas=json.dumps(lams))
        a, sh = AS.score_arm({k: v.astype(np.float32) for k, v in pred.items()}, d, ship)
        sweep = {}
        for s in ("lbw", "mpiifacegaze"):
            m = (d["set"] == s) & np.isfinite(gr_cv).all(1)
            sweep[s] = {f"f_x{f}": S.error_block(G.ang_err(to_cam(gr_cv[m], d["ray"][m], f), lab[m]), d["subject"][m])["subject_mean"]
                        for f in FOCAL}
        res["variants"][name] = dict(
            settings={k: x for k, x in v.items() if not k.startswith("_")}, lambda_grid=list(v.get("_lams", LAMS)), lambdas=lams, lbw=a["cv"]["lbw"]["subject_mean"], mpii=a["cv"]["mpiifacegaze"]["subject_mean"],
            loco=a.get("loco_aggregate"), lodo=a.get("lodo_aggregate"), loco_pooled_pitch_gain=a["loco_pooled_pitch"]["pitch_gain"],
            lbw_pitch_gain=a["cv"]["lbw"]["pitch_gain"], lbw_pitch_set_to_mean=a["cv"]["lbw"]["subject_mean_with_pitch_set_to_training_mean"],
            mpii_pitch_gain=a["cv"]["mpiifacegaze"]["pitch_gain"], focal_sweep=sweep, far_seat=far_seat(pool, Ws, ft),
            cv_all_sets={s: x["subject_mean"] for s, x in a["cv"].items()})
        res["shipped_same_rows"] = dict(lbw=sh["cv"]["lbw"]["subject_mean"], mpii=sh["cv"]["mpiifacegaze"]["subject_mean"],
                                        loco=sh["loco_aggregate"], lodo=sh["lodo_aggregate"])
        res["variant_count"] = len(res["variants"])
        RES.write_text(json.dumps(res, indent=1) + "\n")
        r = res["variants"][name]
        print(name, f"count={res['variant_count']}", {k: round(r[k], 3) for k in ("lbw", "mpii", "loco", "lodo", "loco_pooled_pitch_gain",
                                                                                   "lbw_pitch_gain", "lbw_pitch_set_to_mean")},
              {s: {k: round(x, 2) for k, x in v2.items()} for s, v2 in sweep.items()},
              {k: round(x["subject_mean"], 2) for k, x in r["far_seat"].items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
