"""G5 reference (PROTOCOL 13.2) on a given front end: the chosen gaze arm (V7, float-fitted ridge, per-fold weights from
tools/gaze_eval/arms, read only) run on that front end's device-path caches, each validation subject predicted by its own CV
fold's model; next to the shipped gaze model on the same rows. LBW and MPIIFaceGaze separately. Label: host device-path.

Usage: python -m tools.gaze_eval.g5_ref --tag <front-end tag>   (caches shipped_<tag>; empty tag = the shipped caches)
Writes tools/models/gaze/results/m1/g5_ref[_<tag>].json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.arms import ablate as AB
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import models as M

ARMS = D.WT / "build_models/gaze/arms"
M1 = D.WT / "tools/models/gaze/results/m1"
SETS = ("lbw", "mpiifacegaze")


def _err(pred, lab, sub, m):
    m = m & np.isfinite(pred).all(1) & np.isfinite(lab).all(1)
    if not m.any():
        return None
    return dict(subject_mean=S.error_block(G.ang_err(pred[m], lab[m]), sub[m])["subject_mean"], frames=int(m.sum()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--arm", default="v7")
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    variant = "shipped" + (f"_{a.tag}" if a.tag else "")
    p = load_protocol()
    d, _ = D.load_pool()
    D.check_pool(d, p)
    pool = M.Pool(d, "cpu")
    Wz = np.load(ARMS / f"W_ridge_{a.arm}.npz")
    Wf = {k: torch.as_tensor(Wz[k]) for k in Wz.files if k != "lambdas"}
    ft = D.fold_table(p)
    res = dict(what=__doc__.split("\n")[0], label=f"host device-path, float-fitted {a.arm.upper()} (CV folds)",
               front_end=a.tag or "shipped caches (H_hyb: detector every frame, detector ROI on every hit)", sets={})
    for s in SETS:
        subs = p["sets"][s]["subjects"]["validation"]
        r = D.device_rows(s, subs, variant=variant)
        fold = np.array([ft[s][x] for x in r["subject"]])
        n, lab, sub, v = len(r["F"]), r["label"], r["subject"], r["valid"]
        labelled = np.isfinite(lab).all(1)
        pred = np.full((n, 3), np.nan)
        for f in np.unique(fold):
            m = (fold == f) & v
            if m.any():
                pred[m] = AB.to_cam(AB.g_ray(pool, Wf[f"cv{f}"], r["F"][m], r["H"][m]), r["ray"][m])
        ship, sv = r["shipped"], r["shipped_valid"]
        res["sets"][s] = dict(subjects=sorted(set(sub.tolist())), labelled_frames=int(labelled.sum()),
                              arm_valid_share=float((v & labelled).sum() / max(labelled.sum(), 1)),
                              shipped_valid_share=float((sv & labelled).sum() / max(labelled.sum(), 1)),
                              arm_own_valid=_err(pred, lab, sub, v), shipped_own_valid=_err(ship, lab, sub, sv),
                              arm_common=_err(pred, lab, sub, v & sv), shipped_common=_err(ship, lab, sub, v & sv))
        print(s, json.dumps(res["sets"][s]))
    (M1 / ("g5_ref" + (f"_{a.tag}" if a.tag else "") + ".json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
