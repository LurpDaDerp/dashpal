"""LBW consistency check (orchestrator): V8 device error of drivers 10, 16, 24, 26 on (1) their amendment-6 pool-cache rows and
(2) the full assoc_rf validation caches used by the front-end tests (v8_refs), same fold models; and per-driver device error of
all 18 LBW drivers on the pool rows for V8, V7 and shipped. Label: host device-path. Writes results/a3/lbw_consistency.json.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import ablate as AB
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import models as M
from tools.gaze_eval.arms import v8 as V8
from tools.gaze_eval.arms.v8_refs import _Std

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/lbw_consistency.json"


def main():
    p = load_protocol()
    ft = D.fold_table(p)
    d, _ = D.load_pool()
    fpool = M.Pool(d, "cpu")
    dv, _ = V8.device_pool(p)
    nf = len(d["F"])
    p8 = np.load(OUT / "preds_v8.npz")["cv"][nf:].astype(np.float64)
    z7, z8 = np.load(OUT / "W_ridge_v7.npz"), np.load(OUT / "W_ridge_v8.npz")
    s8 = _Std(z8["mu"], z8["sd"])
    lab = dv["label"].astype(np.float64)
    res = dict(what=__doc__.split("\n")[0], label="host device-path", per_driver_pool={}, val_two_caches={})
    for sub in sorted(set(dv["subject"][dv["set"] == "lbw"].astype(str)), key=lambda x: int(x)):
        m = (dv["set"] == "lbw") & (dv["subject"].astype(str) == sub)
        f = ft["lbw"][sub]
        p7 = AB.to_cam(AB.g_ray(fpool, torch.as_tensor(z7[f"cv{f}"], dtype=torch.float32), dv["F"][m], dv["H"][m]), dv["ray"][m])
        e = lambda pr, lb: float(np.mean(G.ang_err(pr, lb)))  # noqa: E731
        res["per_driver_pool"][sub] = dict(fold=int(f), rows=int(m.sum()), v8=e(p8[m], lab[m]), v7=e(p7, lab[m]),
                                           shipped=e(dv["shipped"][m], lab[m]) if dv["shipped_valid"][m].all() else
                                           float(np.mean(G.ang_err(dv["shipped"][m][dv["shipped_valid"][m]], lab[m][dv["shipped_valid"][m]]))))
    val = p["sets"]["lbw"]["subjects"]["validation"]
    r = D.device_rows("lbw", val, variant="shipped_assoc_rf")
    for sub in val:
        m = (r["subject"] == str(sub)) & r["valid"] & np.isfinite(r["label"]).all(1)
        f = ft["lbw"][str(sub)]
        pr = AB.to_cam(AB.g_ray(s8, torch.as_tensor(z8[f"cv{f}"], dtype=torch.float32), r["F"][m], r["H"][m]), r["ray"][m])
        res["val_two_caches"][str(sub)] = dict(pool_cache=res["per_driver_pool"][str(sub)]["v8"], full_assoc_rf_cache=float(np.mean(G.ang_err(pr, r["label"][m]))),
                                               full_rows=int(m.sum()), pool_rows=res["per_driver_pool"][str(sub)]["rows"])
    pd = res["per_driver_pool"]
    diff = np.array([v["v8"] - v["shipped"] for v in pd.values()])
    res["v8_vs_shipped"] = dict(wins=int((diff < 0).sum()), losses=int((diff > 0).sum()), mean_win=float(-diff[diff < 0].mean()) if (diff < 0).any() else 0.0,
                                mean_loss=float(diff[diff > 0].mean()) if (diff > 0).any() else 0.0,
                                subject_mean=dict(v8=float(np.mean([v["v8"] for v in pd.values()])), v7=float(np.mean([v["v7"] for v in pd.values()])),
                                                  shipped=float(np.mean([v["shipped"] for v in pd.values()]))))
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
