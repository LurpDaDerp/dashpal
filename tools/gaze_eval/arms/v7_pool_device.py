"""V7 on the amendment-6 device-path rows (assoc_rf pool subsample, all 94 subjects), each subject by its own CV fold's model,
plus SJTUgaze LOCO and the LODO folds with device rows; next to V8 (preds_v8.npz) and the shipped model on the same rows, so that
section 11 compares the three on one set of device rows. Label: host device-path. Writes results/a3/v7_pool_device.json.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.arms import ablate as AB
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import models as M
from tools.gaze_eval.arms import v8 as V8

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/v7_pool_device.json"


def _blk(pred, lab, sub, m):
    m = m & np.isfinite(pred).all(1) & np.isfinite(lab).all(1)
    if not m.any():
        return None
    return dict(subject_mean=S.error_block(G.ang_err(pred[m], lab[m]), sub[m])["subject_mean"], frames=int(m.sum()),
                subjects=int(len(np.unique(sub[m]))), pitch_gain=S.pitch_gain_r(pred[m], lab[m])["pitch_gain"])


def main():
    p = load_protocol()
    d, _ = D.load_pool()
    fpool = M.Pool(d, "cpu")
    dv, _ = V8.device_pool(p)
    z7 = np.load(OUT / "W_ridge_v7.npz")
    nf = len(d["F"])
    p8 = np.load(OUT / "preds_v8.npz")
    lab, sub, st, cam, fold = dv["label"].astype(np.float64), dv["subject"].astype(str), dv["set"], dv["camera"], dv["fold"]
    n = len(lab)

    def run(W, m):
        out = np.full((n, 3), np.nan)
        if m.any():
            out[m] = AB.to_cam(AB.g_ray(fpool, torch.as_tensor(W, dtype=torch.float32), dv["F"][m], dv["H"][m]), dv["ray"][m])
        return out

    cv = np.full((n, 3), np.nan)
    for f in np.unique(fold):
        if f >= 0:
            m = fold == f
            cv[m] = run(z7[f"cv{f}"], m)[m]
    loco = np.full((n, 3), np.nan)
    for c in D.SJTU_CAMS:
        for h in (0, 1):
            m = (st == "sjtugaze") & (cam == c) & (fold % 2 == h)
            loco[m] = run(z7[f"loco_{c}_{h}"], m)[m]
    lodo = np.full((n, 3), np.nan)
    for s in ("mpiifacegaze", "sjtugaze"):
        m = st == s
        lodo[m] = run(z7[f"lodo_{s}"], m)[m]
    v8 = {k: p8[k][nf:].astype(np.float64) for k in ("cv", "loco", "lodo")}
    ship, sv = dv["shipped"], dv["shipped_valid"]
    res = dict(what=__doc__.split("\n")[0], label="host device-path", cv={}, loco={}, lodo={})
    for s in V8.DC.K:
        m = st == s
        res["cv"][s] = dict(v7=_blk(cv, lab, sub, m), v8=_blk(v8["cv"], lab, sub, m), shipped=_blk(ship, lab, sub, m & sv),
                            shipped_on_scored_subjects=_blk(ship, lab, sub, m & sv & np.isfinite(cv).all(1)))
    for c in D.SJTU_CAMS:
        m = (st == "sjtugaze") & (cam == c)
        res["loco"][c] = dict(v7=_blk(loco, lab, sub, m), v8=_blk(v8["loco"], lab, sub, m), shipped=_blk(ship, lab, sub, m & sv))
    for s in ("mpiifacegaze", "sjtugaze"):
        m = st == s
        res["lodo"][s] = dict(v7=_blk(lodo, lab, sub, m), v8=_blk(v8["lodo"], lab, sub, m), shipped=_blk(ship, lab, sub, m & sv))
    for key in ("loco", "lodo"):
        res[key]["aggregate"] = {a: float(np.mean([x[a]["subject_mean"] for x in res[key].values()])) for a in ("v7", "v8", "shipped")}
    m = st == "sjtugaze"
    res["loco"]["pooled_pitch_gain"] = {a: S.pitch_gain_r(x[m], lab[m])["pitch_gain"] for a, x in (("v7", loco), ("v8", v8["loco"]))}
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
