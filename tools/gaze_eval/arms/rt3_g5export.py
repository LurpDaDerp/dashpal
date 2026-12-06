"""Run-through 3: the G5 replay's model store for the R192 front (g5_engine's 'fit' layout, build_models/gaze/rt3/g5_models.pt):
bins_both and bins_gate fitted on the R192 rows (rt3_glance.setup('r192'): device rows on R192 points, eye-net points from the single
all-subject eye net on R192's corners, head = rigid fit on R192 relief 0.9; float rows as G1) per CV fold that holds an LBW tune
driver and once on every row ('all'), same loss, steps and seed (rt3_g2.train); gains (yaw / pitch) of each line's R192 unseen-
camera / unseen-set predictions (preds_glance_r192.npz: SJTUgaze LOCO device rows + every LODO row; within-subject slope as
g5_engine._gain, copied here).
V9-R192's weights are rt3_v9r192's W_ridge_v9r192.npz (cv0..9, 'all', mu, sd: W_ridge_v9.npz's layout).
GPU lock taken per fold (around that fold's two trainings only). Each fold is saved on its own (build_models/gaze/rt3/g5r192_folds/
<fold>.pt, temp name then rename) and a rerun skips folds already saved; the store is written atomically once every fold is in.
Writes build_models/gaze/rt3/g5_models_r192.pt.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g5export [--measure]   (--measure: setup + one 200-step fit on CPU, no writes)
"""
from __future__ import annotations

import fcntl
import os
import sys
from contextlib import contextmanager

import numpy as np
import torch

from tools.gaze_eval import load_protocol
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g2 as G2
from tools.gaze_eval.arms import rt3_glance as GL
from tools.gaze_eval.arms.run import folds

OUT = D.WT / "build_models/gaze/rt3/g5_models_r192.pt"
FOLDS = D.WT / "build_models/gaze/rt3/g5r192_folds"
GPU_LOCK = "/home/lurpd/DevelopmentWSL2/gaze-deploy/runs/gpu.lock"
LINES = ("bins_both", "bins_gate")


def _yp(g):
    return np.degrees(np.arctan2(g[:, 0], -g[:, 2])), np.degrees(np.arcsin(np.clip(-g[:, 1], -1, 1)))


def gain(pred, lab, sub, ax):
    """Within-subject slope of the predicted angle on the label angle (camera frame, degrees; each subject's mean removed)."""
    a, b = _yp(pred)[ax].copy(), _yp(lab)[ax].copy()
    for u in np.unique(sub):
        k = sub == u
        a[k] -= a[k].mean()
        b[k] -= b[k].mean()
    return float((a * b).sum() / (b * b).sum())


@contextmanager
def gpu_lock(dev):
    if dev != "cuda":
        yield
        return
    with open(GPU_LOCK, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def main(measure=False):
    torch.set_num_threads(int(os.environ.get("RT3_THREADS", "5")))
    dev = "cpu" if measure or not torch.cuda.is_available() else "cuda"
    p = load_protocol()
    _, t, n, nd, Xe, Xb = GL.setup("r192")
    del Xe
    V = t["vis_fit"].astype(np.float64)
    ray, Hr = t["ray_used"], t["Hr_fit"]
    Y = np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray), t["label"]))
    ok = np.isfinite(Xb).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Y).all(1)
    ft = D.fold_table(p)
    lbw_folds = sorted({ft["lbw"][s] for s in p["sets"]["lbw"]["subjects"]["train_pool"]})
    fl = folds(t)
    jobs = {f"cv{k}": fl[f"cv{k}"][0] for k in lbw_folds}
    jobs["all"] = np.ones(n, bool)
    k = Xb.shape[-1]
    if measure:
        trm = jobs["all"] & ok
        w = G1.weights(t, trm)
        mu, sd = Xb[trm].reshape(-1, k).mean(0), Xb[trm].reshape(-1, k).std(0) + 1e-9
        G2.train((Xb[trm] - mu) / sd, Y[trm], w[trm], V[trm], True, steps=200, dev=dev, gate=True)
        print("measure done", int(trm.sum()), "rows; folds", list(jobs), flush=True)
        return
    FOLDS.mkdir(parents=True, exist_ok=True)
    store = dict(lbw_fold_of=ft["lbw"], models={}, front="r192", eye_net="single all-subject E64m a16w8 on R192 corners")
    for fk, tr in jobs.items():
        fp = FOLDS / f"{fk}.pt"
        if fp.exists():
            try:
                part = torch.load(fp, weights_only=False)
                if all(f"{v}|{fk}" in part for v in LINES):
                    store["models"].update(part)
                    print(fk, "kept (saved earlier)", flush=True)
                    continue
            except Exception as e:      # unreadable partial file: refit
                print(fk, "refit:", e, flush=True)
        trm = tr & ok
        w = G1.weights(t, trm)
        mu, sd = Xb[trm].reshape(-1, k).mean(0), Xb[trm].reshape(-1, k).std(0) + 1e-9
        Xn = (Xb[trm] - mu) / sd
        part = {}
        with gpu_lock(dev):
            for v in LINES:
                m = G2.train(Xn, Y[trm], w[trm], V[trm], True, dev=dev, gate=v == "bins_gate")
                part[f"{v}|{fk}"] = dict(state={a: b.detach().cpu() for a, b in m.state_dict().items()}, mu=mu, sd=sd)
                del m
            if dev == "cuda":
                torch.cuda.empty_cache()
        del Xn
        tmp = fp.with_name(fp.name + ".tmp")
        torch.save(part, tmp)
        os.replace(tmp, fp)
        store["models"].update(part)
        print(fk, "done", flush=True)
    sets, kind = t["set"].astype(str), t["kind"]
    store["gains"] = {}
    with np.load(GL.preds_path("r192"), allow_pickle=False) as z:
        P = {f"{v}__{key}": z[f"{v}__{key}"].astype(np.float64) for v in LINES for key in ("loco", "lodo")}
    for v in LINES:
        lo, ld = P[f"{v}__loco"], P[f"{v}__lodo"]
        m_lo = (sets == "sjtugaze") & (kind == 1) & np.isfinite(lo).all(1)
        m_ld = np.isin(sets, list(D.LODO_SETS)) & np.isfinite(ld).all(1)
        pred = np.concatenate([lo[m_lo], ld[m_ld]])
        lab = np.concatenate([t["label"][m_lo], t["label"][m_ld]])
        sub = np.concatenate([np.char.add("loco|", t["subject"][m_lo].astype(str)),
                              np.char.add("lodo|", np.char.add(sets[m_ld], t["subject"][m_ld].astype(str)))])
        store["gains"][v] = dict(pitch=gain(pred, lab, sub, 1), yaw=gain(pred, lab, sub, 0), rows=int(len(pred)))
        print(v, store["gains"][v], flush=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    torch.save(store, tmp)
    os.replace(tmp, OUT)
    print("wrote", OUT, sorted(store["models"]), flush=True)


if __name__ == "__main__":
    main("--measure" in sys.argv)
