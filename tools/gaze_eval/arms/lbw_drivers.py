"""Per-driver check of the 4 LBW validation drivers (orchestrator, before V9). Labels: float rows host float; device rows host
device-path (assoc_rf pool subsample).

Per driver: V8, V7 and shipped, subject error on float rows and on device rows (each by its own CV fold). For the worst V8 driver:
float and device rows of the SAME frames (row_index) are paired; per input (392 standardised features under V8's standardisation, 9
head entries) the device-minus-float delta, and its contribution to the V8 output, delta x W (a 3-vector in the ray frame; its size
in degrees ~ |contribution| for a unit-length output). Reported: the inputs with the largest mean systematic contribution, the
total systematic shift, and per-frame spread. Writes tools/models/gaze/results/a3/lbw_drivers.json.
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


def token_name(i):
    return f"tok{i // 4}(lm{int(D.TOK[i // 4])})_f{i % 4}"

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/lbw_drivers.json"


def main():
    p = load_protocol()
    d, _ = D.load_pool()
    fpool = M.Pool(d, "cpu")
    dv, _ = V8.device_pool(p)
    nf = len(d["F"])
    p8 = np.load(OUT / "preds_v8.npz")["cv"].astype(np.float64)
    p7f = np.load(OUT / "preds_ridge_v7.npz")["cv"].astype(np.float64)
    z7, z8 = np.load(OUT / "W_ridge_v7.npz"), np.load(OUT / "W_ridge_v8.npz")
    mu8, sd8 = z8["mu"], z8["sd"]
    val = p["sets"]["lbw"]["subjects"]["validation"]
    ft = D.fold_table(p)
    res = dict(what=__doc__.split("\n")[0], drivers={})
    lab_f, lab_d = d["label"].astype(np.float64), dv["label"].astype(np.float64)
    worst, worst_e = None, -1
    for sub in val:
        mf = (d["set"] == "lbw") & (d["subject"].astype(str) == str(sub))
        md = (dv["set"] == "lbw") & (dv["subject"].astype(str) == str(sub))
        f = ft["lbw"][str(sub)]
        W7 = torch.as_tensor(z7[f"cv{f}"], dtype=torch.float32)
        p7d = AB.to_cam(AB.g_ray(fpool, W7, dv["F"][md], dv["H"][md]), dv["ray"][md])
        shf = D.shipped_float("lbw", d["row_index"][mf])
        e = lambda pr, lb: float(np.nanmean(G.ang_err(pr, lb)))  # noqa: E731
        row = dict(fold=int(f), float_rows=int(mf.sum()), device_rows=int(md.sum()),
                   v8=dict(float=e(p8[:nf][mf], lab_f[mf]), device=e(p8[nf:][md], lab_d[md])),
                   v7=dict(float=e(p7f[mf], lab_f[mf]), device=e(p7d, lab_d[md])),
                   shipped=dict(float=e(shf, lab_f[mf]), device=e(dv["shipped"][md], lab_d[md])))
        res["drivers"][str(sub)] = row
        if row["v8"]["device"] > worst_e:
            worst, worst_e = str(sub), row["v8"]["device"]
    # worst driver: paired frames
    sub = worst
    f = ft["lbw"][sub]
    W = z8[f"cv{f}"].astype(np.float64)
    mf = np.flatnonzero((d["set"] == "lbw") & (d["subject"].astype(str) == sub))
    md = np.flatnonzero((dv["set"] == "lbw") & (dv["subject"].astype(str) == sub))
    pos = {int(r): i for r, i in zip(d["row_index"][mf], mf)}
    pairs = [(pos[int(r)], j) for r, j in zip(dv["row_index"][md], md) if int(r) in pos]
    fi, di = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
    feat = lambda F: D.features_from_F(np.asarray(F, np.float64)).reshape(len(F), 392)  # noqa: E731
    xf = np.concatenate([(feat(d["F"][fi]) - mu8) / sd8, d["H"][fi]], 1)
    xd = np.concatenate([(feat(dv["F"][di]) - mu8) / sd8, dv["H"][di]], 1)
    dx = xd - xf                                    # (n, 401)
    contrib = dx[:, :, None] * W[None, :401, :]     # (n, 401, 3) ray-frame output change per input
    mean_c = contrib.mean(0)                        # systematic part
    mag = np.degrees(np.linalg.norm(mean_c, axis=1))
    order = np.argsort(-mag)[:15]
    names = [token_name(i) if i < 392 else f"H[{i - 392}]" for i in range(401)]
    tot = contrib.sum(1)
    res["worst_driver"] = dict(
        subject=sub, paired_frames=int(len(pairs)),
        systematic_shift_deg=float(np.degrees(np.linalg.norm(tot.mean(0)))),
        per_frame_shift_deg=dict(median=float(np.degrees(np.median(np.linalg.norm(tot, axis=1)))),
                                 p90=float(np.degrees(np.percentile(np.linalg.norm(tot, axis=1), 90)))),
        features_share_of_systematic=float(np.degrees(np.linalg.norm(contrib[:, :392].sum(1).mean(0)))),
        head_share_of_systematic=float(np.degrees(np.linalg.norm(contrib[:, 392:].sum(1).mean(0)))),
        top_inputs=[dict(input=names[i], mean_delta_std=float(dx[:, i].mean()), sd_delta_std=float(dx[:, i].std()),
                         weight_norm=float(np.linalg.norm(W[i])), systematic_deg=float(mag[i])) for i in order],
        n_inputs_for_half=int(np.searchsorted(np.cumsum(np.sort(mag)[::-1]) / mag.sum(), 0.5) + 1),
        error_on_paired=dict(v8_float=float(np.mean(G.ang_err(p8[:nf][fi], lab_f[fi]))),
                             v8_device=float(np.mean(G.ang_err(p8[nf:][di], lab_d[di])))))
    # every LBW validation driver: systematic shift through V8's own fold model (spread effect or one driver)
    res["systematic_shift_all_drivers_deg"] = {}
    for s2 in val:
        f2 = ft["lbw"][str(s2)]
        W2 = z8[f"cv{f2}"].astype(np.float64)
        mf2 = np.flatnonzero((d["set"] == "lbw") & (d["subject"].astype(str) == str(s2)))
        md2 = np.flatnonzero((dv["set"] == "lbw") & (dv["subject"].astype(str) == str(s2)))
        pos2 = {int(r): i for r, i in zip(d["row_index"][mf2], mf2)}
        pr = [(pos2[int(r)], j) for r, j in zip(dv["row_index"][md2], md2) if int(r) in pos2]
        a, b = np.array([x for x, _ in pr]), np.array([y for _, y in pr])
        dxx = np.concatenate([(feat(dv["F"][b]) - mu8) / sd8, dv["H"][b]], 1) - np.concatenate([(feat(d["F"][a]) - mu8) / sd8, d["H"][a]], 1)
        t = dxx @ W2[:401]
        res["systematic_shift_all_drivers_deg"][str(s2)] = dict(systematic=float(np.degrees(np.linalg.norm(t.mean(0)))),
                                                                per_frame_median=float(np.degrees(np.median(np.linalg.norm(t, axis=1)))))
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1)[:5000])


if __name__ == "__main__":
    main()
