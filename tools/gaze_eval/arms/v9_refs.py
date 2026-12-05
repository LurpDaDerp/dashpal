"""V9 (amendment 7) and V7 on the reference device-path rows that decide the front end (orchestrator). Label: host device-path.

Rows: the LBW and MPIIFaceGaze validation subjects' FULL device caches of two front ends:
  shipped           (H_hyb, the old shipped caches; firmware agent g5_ref.json: V7 LBW 7.496, MPII 6.147)
  shipped_assoc_rf  (association + refresh fix; g5_ref_assoc_rf.json: shipped model LBW 7.140, MPII 8.859; V7 7.628, 6.312)
Each subject is predicted by its own CV fold's model (W_ridge_v9.npz with V9's standardisation; W_ridge_v7.npz with the float
pool's). The shipped model's own device output on the same rows is reported beside them.
Tests: (1) V9 beats shipped on assoc_rf rows (section 11); (2) V9 is no worse than V7 on H_hyb rows by more than 0.1 deg.
Writes tools/models/gaze/results/a3/v9_refs.json.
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

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/v9_refs.json"


class _Std:
    def __init__(self, mu, sd):
        self.mu, self.sd = torch.as_tensor(mu), torch.as_tensor(sd)

    def inputs(self, F, H):
        f = D.features_from_F(F).reshape(len(F), 392)
        return torch.cat([(f - self.mu) / self.sd, H], 1)


def main():
    p = load_protocol()
    ft = D.fold_table(p)
    d, _ = D.load_pool()
    fpool = M.Pool(d, "cpu")
    z8 = np.load(OUT / "W_ridge_v9.npz")
    z7 = np.load(OUT / "W_ridge_v7.npz")
    arms = {"v9": (_Std(z8["mu"], z8["sd"]), z8), "v7": (fpool, z7)}
    res = dict(what=__doc__.split("\n")[0], label="host device-path", front_ends={})
    for fe in ("shipped", "shipped_assoc_rf"):
        out = {}
        for s in ("lbw", "mpiifacegaze"):
            subs = p["sets"][s]["subjects"]["validation"]
            r = D.device_rows(s, subs, variant=fe)
            fold = np.array([ft[s][x] for x in r["subject"]])
            lab, sub, v = r["label"], r["subject"], r["valid"]
            row = {}
            for nm, (std, z) in arms.items():
                pred = np.full((len(lab), 3), np.nan)
                for f in np.unique(fold):
                    m = (fold == f) & v
                    if m.any():
                        W = torch.as_tensor(z[f"cv{f}"], dtype=torch.float32)
                        pred[m] = AB.to_cam(AB.g_ray(std, W, r["F"][m], r["H"][m]), r["ray"][m])
                ok = v & np.isfinite(lab).all(1)
                row[nm] = dict(subject_mean=S.error_block(G.ang_err(pred[ok], lab[ok]), sub[ok])["subject_mean"], frames=int(ok.sum()),
                               valid_share=float(ok.sum() / max(np.isfinite(lab).all(1).sum(), 1)))
            ok = r["shipped_valid"] & np.isfinite(lab).all(1)
            row["shipped"] = dict(subject_mean=S.error_block(G.ang_err(r["shipped"][ok], lab[ok]), sub[ok])["subject_mean"],
                                  frames=int(ok.sum()))
            out[s] = row
        res["front_ends"][fe] = out
    fa, fh = res["front_ends"]["shipped_assoc_rf"], res["front_ends"]["shipped"]
    res["test_1_v9_beats_shipped_on_assoc_rf"] = {s: dict(v9=fa[s]["v9"]["subject_mean"], shipped=fa[s]["shipped"]["subject_mean"],
                                                          passes=fa[s]["v9"]["subject_mean"] < fa[s]["shipped"]["subject_mean"])
                                                  for s in fa}
    res["test_2_v9_not_worse_than_v7_on_hhyb_by_0.1"] = {s: dict(v9=fh[s]["v9"]["subject_mean"], v7=fh[s]["v7"]["subject_mean"],
                                                                 passes=fh[s]["v9"]["subject_mean"] <= fh[s]["v7"]["subject_mean"] + 0.1)
                                                         for s in fh}
    # far seat (host float face-size sweep caches IOD 45 / 60, each subject by its CV fold's model; no device-path sweep of the
    # pool front end exists beyond one LBW subject)
    res["far_seat_float"] = {}
    for nm, (std, z) in arms.items():
        Ws = {int(k[2:]): torch.as_tensor(z[k], dtype=torch.float32) for k in z.files if k.startswith("cv")}
        res["far_seat_float"][nm] = {k: x["subject_mean"] for k, x in AB.far_seat(std, Ws, ft).items()}
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k.startswith("test")}, indent=1))


if __name__ == "__main__":
    main()
