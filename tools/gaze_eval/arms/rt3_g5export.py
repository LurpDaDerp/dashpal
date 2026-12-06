"""Run-through 3: the G5 replay's model store for the R192 front (g5_engine's 'fit' layout, build_models/gaze/rt3/g5_models.pt):
bins_both and bins_gate fitted on the R192 rows (rt3_glance.setup('r192'): device rows on R192 points, eye-net points from the single
all-subject eye net on R192's corners, head = rigid fit on R192 relief 0.9; float rows as G1) per CV fold that holds an LBW tune
driver and once on every row ('all'), same loss, steps and seed (rt3_g2.train); gains (yaw / pitch) of each line's R192 unseen-
camera / unseen-set predictions (preds_glance_r192.npz: SJTUgaze LOCO device rows + every LODO row, g5_engine._gain).
V9-R192's weights are rt3_v9r192's W_ridge_v9r192.npz (cv0..9, 'all', mu, sd: W_ridge_v9.npz's layout).
Writes build_models/gaze/rt3/g5_models_r192.pt.

    flock .../gpu.lock .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g5export
"""
from __future__ import annotations

import numpy as np
import torch

from tools.gaze_eval import load_protocol
from tools.gaze_eval import g5_engine as G5
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g2 as G2
from tools.gaze_eval.arms import rt3_glance as GL
from tools.gaze_eval.arms.run import folds

OUT = D.WT / "build_models/gaze/rt3/g5_models_r192.pt"
LINES = ("bins_both", "bins_gate")


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = load_protocol()
    _, t, n, nd, Xe, Xb = GL.setup("r192")
    V = t["vis_fit"].astype(np.float64)
    ray, Hr = t["ray_used"], t["Hr_fit"]
    Y = np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray), t["label"]))
    ok = np.isfinite(Xb).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Y).all(1)
    ft = D.fold_table(p)
    lbw_folds = sorted({ft["lbw"][s] for s in p["sets"]["lbw"]["subjects"]["train_pool"]})
    fl = folds(t)
    jobs = {f"cv{k}": fl[f"cv{k}"][0] for k in lbw_folds}
    jobs["all"] = np.ones(n, bool)
    store = dict(lbw_fold_of=ft["lbw"], models={}, front="r192", eye_net="single all-subject E64m a16w8 on R192 corners")
    k = Xb.shape[-1]
    for fk, tr in jobs.items():
        trm = tr & ok
        w = G1.weights(t, trm)
        mu, sd = Xb[trm].reshape(-1, k).mean(0), Xb[trm].reshape(-1, k).std(0) + 1e-9
        for v in LINES:
            m = G2.train((Xb[trm] - mu) / sd, Y[trm], w[trm], V[trm], True, dev=dev, gate=v == "bins_gate")
            store["models"][f"{v}|{fk}"] = dict(state={a: b.detach().cpu() for a, b in m.state_dict().items()}, mu=mu, sd=sd)
        print(fk, "done", flush=True)
    z = np.load(GL.preds_path("r192"), allow_pickle=False)
    sets, kind = t["set"].astype(str), t["kind"]
    store["gains"] = {}
    for v in LINES:
        lo, ld = z[f"{v}__loco"].astype(np.float64), z[f"{v}__lodo"].astype(np.float64)
        m_lo = (sets == "sjtugaze") & (kind == 1) & np.isfinite(lo).all(1)
        m_ld = np.isin(sets, list(D.LODO_SETS)) & np.isfinite(ld).all(1)
        pred = np.concatenate([lo[m_lo], ld[m_ld]])
        lab = np.concatenate([t["label"][m_lo], t["label"][m_ld]])
        sub = np.concatenate([np.char.add("loco|", t["subject"][m_lo].astype(str)),
                              np.char.add("lodo|", np.char.add(sets[m_ld], t["subject"][m_ld].astype(str)))])
        store["gains"][v] = dict(pitch=G5._gain(pred, lab, sub, 1), yaw=G5._gain(pred, lab, sub, 0), rows=int(len(pred)))
        print(v, store["gains"][v], flush=True)
    torch.save(store, OUT)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
