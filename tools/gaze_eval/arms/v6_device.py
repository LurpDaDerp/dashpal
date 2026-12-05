"""Float-fitted ridge V6 / V7 on the device path (orchestrator steer). Label: host device-path, float-fitted <arm>.
Usage: python -m tools.gaze_eval.arms.v6_device [v6|v7]   (result keys say "arm"; v6 = V6_V1_lambda_ext, v7 = V7_V6_lambda_fixed_0.1)

The shipped front end's device-path caches hold the validation subjects only (LBW 4, MPIIFaceGaze 2, SJTUgaze 2, Columbia 2), so
V6 is fitted on float (the selected model, per-fold weights W_ridge_v6.npz) and run on the device rows: device features, device ray,
device matrix head H = Rn(ray) head_R, and the device validity bit (flags & 2, the eye flags). Each subject is predicted by its own
CV fold's model; SJTUgaze also by its LOCO fold models (camera x subject half) and both MPIIFaceGaze / SJTUgaze by their LODO fold
models; LBW also by the LBW-held-out fit (re-fitted here with the same settings; checked against preds_ridge_v6_lodo_lbw.npz).
Reported next to the shipped model's own device output on the same rows, and next to V6 on the host-float features of the same
frames (the float-to-device feature shift).
Also: the calibration decomposition (held_out.decompose) on the device rows; a generic predictions file for pitch_check.py
(set / row_index / pred / valid); and the int8 head inputs for v6_int8.py (401 x 3 matrix plus bias on the standardised input).
Writes tools/models/gaze/results/a3/v6_device.json, build_models/gaze/arms/preds_v6_device.npz, build_models/gaze/arms/v6_int8.tflite.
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
from tools.gaze_eval.arms.held_out import decompose
from tools.gaze_eval.arms.run import device_inputs

OUT = D.WT / "build_models/gaze/arms"
import sys

ARM = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else "v6"
VARIANT = {"v6": "V6_V1_lambda_ext", "v7": "V7_V6_lambda_fixed_0.1"}[ARM]
RES = D.WT / f"tools/models/gaze/results/a3/{ARM}_device.json"


def _err(pred, lab, sub, m):
    m = m & np.isfinite(pred).all(1) & np.isfinite(lab).all(1)
    if not m.any():
        return None
    return dict(subject_mean=S.error_block(G.ang_err(pred[m], lab[m]), sub[m])["subject_mean"], frames=int(m.sum()),
                pitch_gain=S.pitch_gain_r(pred[m], lab[m])["pitch_gain"])


def folded_head(pool, W):
    """[feat392, H9] -> g_ray (unnormalised) as one matrix A (401 x 3) and bias b: standardisation folded in."""
    W = W.double().numpy()
    mu, sd = pool.mu.double().numpy(), pool.sd.double().numpy()
    A = np.concatenate([W[:392] / sd[:, None], W[392:401]], 0)
    b = W[401] - (mu / sd) @ W[:392]
    return A, b


def raw_inputs(F, H):
    return np.concatenate([D.features_from_F(np.asarray(F, np.float64)).reshape(len(F), 392), np.asarray(H, np.float64)], 1)


def main():
    torch.set_num_threads(8)
    p = load_protocol()
    d, _ = D.load_pool()
    D.check_pool(d, p)
    pool = M.Pool(d, "cpu")
    Wz = np.load(OUT / f"W_ridge_{ARM}.npz")
    Wf = {k: torch.as_tensor(Wz[k]) for k in Wz.files if k != "lambdas"}
    lbw = d["set"] == "lbw"
    fW = OUT / f"W_ridge_{ARM}_lodo_lbw.npz"
    if fW.exists():
        Wf["lodo_lbw"] = torch.as_tensor(np.load(fW)["W"])
    else:
        v = AB.VARIANTS[VARIANT]
        AB.set_variant(v)
        W, lam = AB.fit_inner(pool, d, ~lbw, lams=v["_lams"])
        np.savez(fW, W=W.numpy(), lam=lam)
        Wf["lodo_lbw"] = W
    idx = np.flatnonzero(lbw)
    chk = AB.to_cam(AB.g_ray(pool, Wf["lodo_lbw"], d["F"][idx], d["H"][idx]), d["ray"][idx])
    fref = OUT / f"preds_ridge_{ARM}_lodo_lbw.npz"
    if fref.exists():
        lbw_refit_max_deg = float(np.nanmax(G.ang_err(chk, np.load(fref)["cv"][idx])))
    else:
        z = np.full((len(lbw), 3), np.nan, np.float32)
        z[idx] = chk
        np.savez(fref, cv=z)
        lbw_refit_max_deg = 0.0
    dv = device_inputs(p)
    fl_cv = np.load(OUT / f"preds_ridge_{ARM}.npz")["cv"].astype(np.float64)
    res = dict(what=__doc__.split("\n")[0], label=f"host device-path, float-fitted {ARM.upper()}", arm=VARIANT, lbw_refit_max_diff_deg=lbw_refit_max_deg,
               sets={}, decomposition={}, int8={})
    gen = dict(set=[], row_index=[], pred=[], valid=[], subject=[])
    gen_ship = dict(set=[], row_index=[], pred=[], valid=[], subject=[])
    int8_rows = []
    for s, r in dv.items():
        n = len(r["F"])
        lab = r["label"]
        sub = r["subject"]
        v = r["valid"]
        labelled = np.isfinite(lab).all(1)
        kinds = {"cv": [(f"cv{f}", r["fold"] == f) for f in np.unique(r["fold"])]}
        if s == "sjtugaze":
            kinds["loco"] = [(f"loco_{c}_{h}", (r["camera"] == c) & (r["fold"] % 2 == h)) for c in D.SJTU_CAMS for h in (0, 1)]
        if f"lodo_{s}" in Wf:
            kinds["lodo"] = [(f"lodo_{s}", np.ones(n, bool))]
        if s == "lbw":
            kinds["lbw_held_out"] = [("lodo_lbw", np.ones(n, bool))]
        out = dict(subjects=sorted(set(sub.tolist())), labelled_frames=int(labelled.sum()),
                   arm_valid_share=float((v & labelled).sum() / max(labelled.sum(), 1)),
                   shipped_valid_share=float((r["shipped_valid"] & labelled).sum() / max(labelled.sum(), 1)))
        ship = r["shipped"]
        for kind, parts in kinds.items():
            pred = np.full((n, 3), np.nan)
            for fname, m in parts:
                m = m & v
                if m.any():
                    pred[m] = AB.to_cam(AB.g_ray(pool, Wf[fname], r["F"][m], r["H"][m]), r["ray"][m])
            both = v & r["shipped_valid"]
            out[kind] = dict(arm_own_valid=_err(pred, lab, sub, v), shipped_own_valid=_err(ship, lab, sub, r["shipped_valid"]),
                             arm_common=_err(pred, lab, sub, both), shipped_common=_err(ship, lab, sub, both))
            if kind == "loco":
                out[kind]["per_camera"] = {c: dict(arm=_err(pred, lab, sub, v & (r["camera"] == c)),
                                                   shipped=_err(ship, lab, sub, r["shipped_valid"] & (r["camera"] == c)))
                                           for c in D.SJTU_CAMS}
            if kind == "cv":
                res["decomposition"][s] = dict(arm_device=decompose(pred[v], lab[v], sub[v]),
                                               shipped_device=decompose(ship[r["shipped_valid"]], lab[r["shipped_valid"]],
                                                                        sub[r["shipped_valid"]]))
                for g, pr_, vv in ((gen, pred, v), (gen_ship, ship, r["shipped_valid"])):
                    g["set"].append(np.full(n, s))
                    g["row_index"].append(np.asarray(r.get("row_index", np.full(n, -1))))
                    g["pred"].append(pr_)
                    g["valid"].append(vv & np.isfinite(pr_).all(1))
                    g["subject"].append(sub)
                # float-to-device feature shift: V6 on the host-float features of the same frames (pool rows, same fold model)
                m = d["set"] == s
                pos = {(str(a), int(b)): i for a, b, i in zip(d["subject"][m], d["row_index"][m], np.flatnonzero(m))}
                ri = np.asarray(r.get("row_index"))
                j = np.array([pos.get((str(a), int(b)), -1) for a, b in zip(sub, ri)])
                fl = np.full((n, 3), np.nan)
                fl[j >= 0] = fl_cv[j[j >= 0]]
                both_fd = v & (j >= 0) & np.isfinite(fl).all(1)
                out["float_vs_device_same_frames"] = dict(arm_float=_err(fl, lab, sub, both_fd), arm_device=_err(pred, lab, sub, both_fd),
                                                          float_rows_found=int((j >= 0).sum()))
                int8_rows.append((s, r, pred, v))
        res["sets"][s] = out
    # int8 head inputs (cv0 fold model; every fold model has the same form). The TFLite export and check run in v6_int8.py under
    # .venv-models (TensorFlow); this file has no TensorFlow.
    # the graph input is the standardised vector [(feat - mu) / sd, H] (standardisation in C float before quantising): folding
    # it into the matrix gives weights of ~1e6 on near-constant feature columns, which int8 cannot hold
    W0 = Wf["cv0"].double().numpy()
    A, b = W0[:401], W0[401]
    rep = pool.inputs(torch.as_tensor(d["F"][::50]), torch.as_tensor(d["H"][::50])).numpy()
    q = dict(A=A, b=b, rep=rep.astype(np.float32), mu=pool.mu.numpy(), sd=pool.sd.numpy())
    for s, r, pred, v in int8_rows:
        m = v & (r["fold"] == 0) if (r["fold"] == 0).any() else v
        q[f"X_{s}"] = pool.inputs(torch.as_tensor(r["F"][m]), torch.as_tensor(r["H"][m])).numpy().astype(np.float32)
        q[f"ray_{s}"] = r["ray"][m].astype(np.float64)
        q[f"label_{s}"] = r["label"][m]
        q[f"cv0_{s}"] = np.array((r["fold"] == 0).any())
    np.savez(OUT / f"{ARM}_int8_inputs.npz", **q)
    for nm, g in ((f"preds_{ARM}_device.npz", gen), ("preds_shipped_device.npz", gen_ship)):
        np.savez(OUT / nm, **{k: np.concatenate(x) for k, x in g.items()})
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
