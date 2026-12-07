"""Addendum 4: bins_gate fold models for the CV folds the G5 store lacks (cv6..cv9), so E1 by fold (V9_R192 cv<fold> +
bins_gate cv<fold>, gz 3 combine) exists for every non-sealed subject of every set (the store g5_models_r192.pt holds cv0..cv5 + all,
the folds that hold an LBW tune driver). Same rows, loss, steps and seed as rt3_g5export (rt3_glance.setup('r192'), rt3_g2.train,
gate=True); only bins_gate. Each fold saved on its own (build_models/gaze/a4/bins_gate_folds/<fold>.pt, temp then rename; a rerun
keeps folds already saved), then the merged store build_models/gaze/a4/bins_gate_folds.pt (g5_devpath.load_heads layout:
models['bins_gate|cv<k>'] = dict(state, mu, sd)) with cv0..cv5 copied from g5_models_r192.pt and cv6..cv9 from here.

    .venv/bin/python -B -m tools.gaze_eval.a4_folds [--measure]
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

from tools.gaze_eval import load_protocol
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g2 as G2
from tools.gaze_eval.arms import rt3_glance as GL
from tools.gaze_eval.arms import rt3_g5export as EX
from tools.gaze_eval.arms.run import folds

DIR = D.WT / "build_models/gaze/a4/bins_gate_folds"
OUT = D.WT / "build_models/gaze/a4/bins_gate_folds.pt"
NEW = ("cv6", "cv7", "cv8", "cv9")


def main(measure=False):
    torch.set_num_threads(int(os.environ.get("RT3_THREADS", "5")))
    dev = "cpu" if measure or not torch.cuda.is_available() else "cuda"
    load_protocol()
    _, t, n, nd, Xe, Xb = GL.setup("r192")
    del Xe
    V = t["vis_fit"].astype(np.float64)
    Y = np.einsum("nji,nj->ni", t["Hr_fit"], np.einsum("nij,nj->ni", ray_rotation(t["ray_used"]), t["label"]))
    ok = np.isfinite(Xb).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Y).all(1)
    fl = folds(t)
    k = Xb.shape[-1]
    if measure:
        trm = fl["cv6"][0] & ok
        w = G1.weights(t, trm)
        mu, sd = Xb[trm].reshape(-1, k).mean(0), Xb[trm].reshape(-1, k).std(0) + 1e-9
        G2.train((Xb[trm] - mu) / sd, Y[trm], w[trm], V[trm], True, steps=200, dev=dev, gate=True)
        print("measure done", int(trm.sum()), "rows", flush=True)
        return
    DIR.mkdir(parents=True, exist_ok=True)
    base = torch.load(EX.OUT, weights_only=False)
    models = {kk: v for kk, v in base["models"].items() if kk.startswith("bins_gate|cv")}
    for fk in NEW:
        fp = DIR / f"{fk}.pt"
        if fp.exists():
            models.update(torch.load(fp, weights_only=False))
            print(fk, "kept (saved earlier)", flush=True)
            continue
        trm = fl[fk][0] & ok
        w = G1.weights(t, trm)
        mu, sd = Xb[trm].reshape(-1, k).mean(0), Xb[trm].reshape(-1, k).std(0) + 1e-9
        with EX.gpu_lock(dev):
            m = G2.train((Xb[trm] - mu) / sd, Y[trm], w[trm], V[trm], True, dev=dev, gate=True)
            part = {f"bins_gate|{fk}": dict(state={a: b.detach().cpu() for a, b in m.state_dict().items()}, mu=mu, sd=sd)}
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()
        tmp = fp.with_name(fp.name + ".tmp")
        torch.save(part, tmp)
        os.replace(tmp, fp)
        models.update(part)
        print(fk, "done", int(trm.sum()), "rows", flush=True)
    store = dict(front="r192", models=models, source=f"cv0..cv5: {EX.OUT.name}; cv6..cv9: a4_folds (same recipe)",
                 fold_of=D.fold_table(load_protocol()))
    tmp = OUT.with_name(OUT.name + ".tmp")
    torch.save(store, tmp)
    os.replace(tmp, OUT)
    print("wrote", OUT, sorted(models), flush=True)


if __name__ == "__main__":
    main("--measure" in sys.argv)
