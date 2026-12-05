"""LBW pitch checks (orchestrator request after the hybrid v1 partial). Existing predictions only, no fitting.

(a) Label pitch spread per set: SD, p5, p95 of the label pitch, and the same after removing each subject's mean (within-driver).
(b) LBW CV rows binned by the label pitch relative to the driver's own mean label pitch (< -15, -15..-5, -5..5, > 5 deg;
    negative = looking down, pitch = asin(-g_y) in the camera frame, y down). Per bin: frame count, mean relative label pitch, and
    each model's mean predicted pitch relative to that driver's mean predicted pitch. Models: shipped (float), ridge V6, hybrid v1,
    hybrid v2 when its predictions exist. The same rows for every model (finite prediction from all of them).
Label: host float (CV predictions, PROTOCOL 12.1). Writes tools/models/gaze/results/a3/pitch_check.json.
"""
from __future__ import annotations

import json

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval.arms import data as D

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/pitch_check.json"
BINS = ((-90.0, -15.0, "lt_-15"), (-15.0, -5.0, "-15_to_-5"), (-5.0, 5.0, "-5_to_5"), (5.0, 90.0, "gt_5"))
MODELS = {"ridge_v6": "preds_ridge_v6.npz", "hybrid_v1": "preds_arm_d.npz", "hybrid_v2": "preds_arm_d2.npz"}


def _rel(v, sub):
    out = np.full(len(v), np.nan)
    for s in np.unique(sub):
        m = sub == s
        out[m] = v[m] - v[m].mean()
    return out


def main():
    d, _ = D.load_pool()
    lab = d["label"].astype(np.float64)
    res = dict(what=__doc__.split("\n")[0], label="host float", pitch_convention="asin(-g_y), camera frame, negative = down",
               spread={}, lbw_bins={})
    for s in D.TRAIN_SETS:
        m = (d["set"] == s) & np.isfinite(lab).all(1)
        lp = G.yaw_pitch_deg(lab[m])[1]
        rel = _rel(lp, d["subject"][m].astype(str))
        res["spread"][s] = dict(frames=int(m.sum()), subjects=int(len(np.unique(d["subject"][m]))), sd=float(lp.std()),
                                p5=float(np.percentile(lp, 5)), p95=float(np.percentile(lp, 95)), within_driver_sd=float(rel.std()),
                                within_p5=float(np.percentile(rel, 5)), within_p95=float(np.percentile(rel, 95)))
    m = d["set"] == "lbw"
    preds = {"shipped": D.shipped_float("lbw", d["row_index"][m])}
    for k, f in MODELS.items():
        if (OUT / f).exists():
            preds[k] = np.load(OUT / f)["cv"][m].astype(np.float64)
    ok = np.isfinite(lab[m]).all(1)
    for p in preds.values():
        ok &= np.isfinite(p).all(1)
    sub = d["subject"][m][ok].astype(str)
    lrel = _rel(G.yaw_pitch_deg(lab[m][ok])[1], sub)
    prel = {k: _rel(G.yaw_pitch_deg(p[ok])[1], sub) for k, p in preds.items()}
    res["lbw_rows"] = int(ok.sum())
    for lo, hi, name in BINS:
        b = (lrel >= lo) & (lrel < hi)
        res["lbw_bins"][name] = dict(frames=int(b.sum()), drivers=int(len(np.unique(sub[b]))), mean_label_rel=float(lrel[b].mean()),
                                     **{f"mean_pred_rel_{k}": float(v[b].mean()) for k, v in prel.items()})
    res["models"] = sorted(preds)
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
