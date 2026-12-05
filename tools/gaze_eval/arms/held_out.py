"""'Same rig, new driver' against 'new rig' (orchestrator request). Host float.

1. Ridge V6 (ablate.VARIANTS['V6_V1_lambda_ext'], same settings and inner-CV lambda) fitted with every LBW subject held out and
   scored on LBW. Not a variant and outside the LODO aggregate. Saved as build_models/gaze/arms/preds_ridge_v6_lodo_lbw.npz (key cv).
2. Per set: the CV figure (subject-grouped CV, PROTOCOL 12.1) and the held-out-set figure (LODO fold of that set; LBW from the
   LBW-held-out folds of V6 and hybrid v1) for shipped, ridge V6 and hybrid v1, each as subject-mean error, pitch gain and LBW
   pitch-to-mean. Shipped is the same model in both columns (it is not refitted), scored on the same rows as each arm.
   LBW pitch-to-mean with LBW held out uses the mean label pitch of that fold's training rows (no LBW row exists there).
3. Decomposition of each CV and held-out figure (no fitting):
   - offset: per subject, the mean signed yaw and pitch error; reported as the mean over subjects of its magnitude
     sqrt(dyaw^2 + dpitch^2), plus yaw and pitch separately;
   - spread: subject-mean angular error after removing that subject's own mean signed yaw / pitch error (uses labels; an oracle,
     for decomposition only);
   - relative ("after the device's own calibration, no labels"): predicted yaw / pitch relative to the subject's median
     prediction against label yaw / pitch relative to the subject's median label, both turned back into directions; subject-mean
     angular error. No label enters the device side; the label side is centred on its own median only to define relative truth.
     Kept apart from the headline. LBW's narrow pitch range (about +-6 deg within a driver) limits what it shows there.
Writes tools/models/gaze/results/a3/held_out.json.
"""
from __future__ import annotations

import json

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.arms import data as D

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/held_out.json"


def _block(pred, lab, sub, tpm=None):
    ok = np.isfinite(pred).all(1) & np.isfinite(lab).all(1)
    out = dict(subject_mean=S.error_block(G.ang_err(pred[ok], lab[ok]), sub[ok])["subject_mean"],
               pitch_gain=S.pitch_gain_r(pred[ok], lab[ok])["pitch_gain"], rows=int(ok.sum()))
    if tpm is not None:
        y, _ = G.yaw_pitch_deg(pred[ok])
        out["pitch_to_mean"] = S.error_block(G.ang_err(G.vec_from_yaw_pitch(y, np.full_like(y, tpm)), lab[ok]), sub[ok])["subject_mean"]
    return out


def decompose(pred, lab, sub):
    ok = np.isfinite(pred).all(1) & np.isfinite(lab).all(1)
    pred, lab, sub = pred[ok], lab[ok], np.asarray(sub)[ok].astype(str)
    yp, pp = G.yaw_pitch_deg(pred)
    yl, pl = G.yaw_pitch_deg(lab)
    dy, dp = yp - yl, pp - pl
    ycor, pcor = yp.copy(), pp.copy()
    yr_p, pr_p, yr_l, pr_l = (np.zeros_like(yp) for _ in range(4))
    offs = []
    for u in np.unique(sub):
        m = sub == u
        oy, op = dy[m].mean(), dp[m].mean()
        offs.append((oy, op))
        ycor[m] -= oy
        pcor[m] -= op
        yr_p[m], pr_p[m] = yp[m] - np.median(yp[m]), pp[m] - np.median(pp[m])
        yr_l[m], pr_l[m] = yl[m] - np.median(yl[m]), pl[m] - np.median(pl[m])
    offs = np.array(offs)
    eb = lambda e: S.error_block(e, sub)["subject_mean"]  # noqa: E731
    return dict(headline=eb(G.ang_err(pred, lab)),
                offset_magnitude=float(np.hypot(offs[:, 0], offs[:, 1]).mean()),
                offset_yaw_abs=float(np.abs(offs[:, 0]).mean()), offset_pitch_abs=float(np.abs(offs[:, 1]).mean()),
                spread_oracle=eb(G.ang_err(G.vec_from_yaw_pitch(ycor, pcor), lab)),
                relative_no_labels=eb(G.ang_err(G.vec_from_yaw_pitch(yr_p, pr_p), G.vec_from_yaw_pitch(yr_l, pr_l))),
                rows=int(ok.sum()), subjects=int(len(offs)))


def main():
    from tools.gaze_eval.arms import ablate as AB      # torch only here: decompose() stays importable without torch
    from tools.gaze_eval.arms import models as M
    import torch
    torch.set_num_threads(8)
    p = load_protocol()
    d, _ = D.load_pool()
    D.check_pool(d, p)
    lab = d["label"].astype(np.float64)
    lbw = d["set"] == "lbw"
    f = OUT / "preds_ridge_v6_lodo_lbw.npz"
    if not f.exists():
        v = AB.VARIANTS["V6_V1_lambda_ext"]
        AB.set_variant(v)
        pool = M.Pool(d, "cpu")
        W, lam = AB.fit_inner(pool, d, ~lbw, lams=v["_lams"])
        idx = np.flatnonzero(lbw)
        pr = np.full((len(lab), 3), np.nan, np.float32)
        pr[idx] = AB.to_cam(AB.g_ray(pool, W, d["F"][idx], d["H"][idx]), d["ray"][idx])
        np.savez(f, cv=pr, lam=lam)
    raw = json.loads((D.WT / "tools/models/gaze/results/a3/arms_raw.json").read_text())
    ship = np.full((len(lab), 3), np.nan)
    for s in D.TRAIN_SETS:
        m = d["set"] == s
        ship[m] = D.shipped_float(s, d["row_index"][m])
    tpm_out = float(G.yaw_pitch_deg(lab[~lbw & np.isfinite(lab).all(1)])[1].mean())
    lbw_out = {}
    for nm, fn in (("ridge_v6", "preds_ridge_v6_lodo_lbw.npz"), ("hybrid_v1", "preds_arm_d_lodo_lbw.npz")):
        z = np.load(OUT / fn)["cv"].astype(np.float64)
        m = lbw & np.isfinite(z).all(1)
        lbw_out[nm] = _block(z[m], lab[m], d["subject"][m], tpm_out)
        lbw_out[f"shipped_same_rows_as_{nm}"] = _block(ship[m], lab[m], d["subject"][m], tpm_out)
    table = {}
    for s in D.TRAIN_SETS:
        row = {}
        for nm, key in (("ridge_v6", "ridge_v6"), ("hybrid_v1", "arm_d")):
            a, sh = raw["arms"][key], raw["shipped_same_rows"][key]
            row[nm] = dict(cv=a["cv"][s]["subject_mean"], cv_pitch_gain=a["cv"][s]["pitch_gain"])
            row[f"shipped_cv_rows_{nm}"] = sh["cv"][s]["subject_mean"]
            if s == "lbw":
                row[nm].update(held_out=lbw_out[nm]["subject_mean"], held_out_pitch_gain=lbw_out[nm]["pitch_gain"])
                row[f"shipped_held_out_rows_{nm}"] = lbw_out[f"shipped_same_rows_as_{nm}"]["subject_mean"]
            elif s in a.get("lodo", {}):
                row[nm].update(held_out=a["lodo"][s]["subject_mean"], held_out_pitch_gain=a["lodo"][s]["pitch_gain"])
                row[f"shipped_held_out_rows_{nm}"] = sh["lodo"][s]["subject_mean"]
        table[s] = row
    dec = {}
    files = {"ridge_v6": ("preds_ridge_v6.npz", "preds_ridge_v6_lodo_lbw.npz"), "hybrid_v1": ("preds_arm_d.npz", "preds_arm_d_lodo_lbw.npz")}
    for nm, (fcv, flbw) in files.items():
        zc, zl = np.load(OUT / fcv), np.load(OUT / flbw)
        for s in D.TRAIN_SETS:
            m = d["set"] == s
            row = dec.setdefault(s, {})
            row[f"{nm}_cv"] = decompose(zc["cv"][m].astype(np.float64), lab[m], d["subject"][m])
            ho = zl["cv"] if s == "lbw" else (zc["lodo"] if np.isfinite(zc["lodo"][m]).any() else None)
            if ho is not None:
                row[f"{nm}_held_out"] = decompose(ho[m].astype(np.float64), lab[m], d["subject"][m])
    for s in D.TRAIN_SETS:
        m = d["set"] == s
        dec[s]["shipped"] = decompose(ship[m], lab[m], d["subject"][m])
    res = dict(what=__doc__.split("\n")[0], label="host float", lbw_held_out=lbw_out,
               calibration_decomposition=dict(
                   label="host float; 'relative_no_labels' = after the device's own calibration, no labels (kept apart from the "
                         "headline); 'spread_oracle' uses labels (decomposition only)",
                   note="shipped is not refitted, so its single line serves both CV and held out; LBW's within-driver pitch range is "
                        "about +-6 deg, which limits what the relative line shows there",
                   sets=dec),
               lbw_held_out_pitch_to_mean_reference=f"mean label pitch of the training rows (no LBW): {tpm_out:.2f} deg",
               lbw_cv_pitch_to_mean=dict(ridge_v6=raw["arms"]["ridge_v6"]["cv"]["lbw"]["subject_mean_with_pitch_set_to_training_mean"],
                                         hybrid_v1=raw["arms"]["arm_d"]["cv"]["lbw"]["subject_mean_with_pitch_set_to_training_mean"],
                                         shipped=raw["shipped_same_rows"]["ridge_v6"]["cv"]["lbw"]["subject_mean_with_pitch_set_to_training_mean"]),
               per_set=table, note="Columbia is in no LODO fold (splits.json lodo_sets), so it has a CV figure only")
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
