"""Train the A3 landmark arms over every fold and store held-out predictions (scored by arms/score.py).

Folds (PROTOCOL 7, 12.1, 12.3; all on the float caches):
  cv<k>, k = 0..9   : train on every pooled row whose subject is not in global fold k (data.fold_table); predict fold k's rows.
  loco_<cam>_<h>    : SJTUgaze leave-one-camera-out, subject-grouped (12.1): train without any SJTUgaze row of camera cam AND
                      without the SJTUgaze subjects of half h (global fold mod 2); predict camera cam's rows of half h. The two
                      halves together cover all 10 SJTUgaze training-pool subjects at that camera.
  lodo_<set>        : train without any row of the set (splits.json lodo_sets); predict all its training-pool rows.
Host device-path reference (current front end, cached validation subjects only): each cached subject is predicted by the cv
model of the fold that held it out, and SJTUgaze p05 / p13 also by the loco model of their camera and half.

Usage: flock <gpu.lock> memcap.sh $WT/.venv/bin/python -B -m tools.gaze_eval.arms.run --tag mlp [--steps N] [--only cv0,...]
Writes build_models/gaze/arms/preds_<config>.npz and models_<tag>_cv0.pt.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import models as M

OUT = D.WT / "build_models/gaze/arms"
FC_CONFIGS = {f"fc_{a}{h}": (a, h) for a in "bc" for h in (128, 256, 512)}
DEV_SETS = ("lbw", "mpiifacegaze", "sjtugaze", "columbia")


def folds(d):
    sj = d["set"] == "sjtugaze"
    out = {}
    for k in range(D.N_FOLDS):
        out[f"cv{k}"] = (d["fold"] != k, d["fold"] == k)
    half = d["fold"] % 2
    for c in D.SJTU_CAMS:
        for h in (0, 1):
            test = sj & (d["camera"] == c) & (half == h)
            out[f"loco_{c}_{h}"] = (~(sj & (d["camera"] == c)) & ~(sj & (half == h)), test)
    for s in D.LODO_SETS:
        out[f"lodo_{s}"] = (d["set"] != s, d["set"] == s)
    return out


def device_inputs(protocol):
    ft = D.fold_table(protocol)
    out = {}
    for s in DEV_SETS:
        subs = protocol["sets"][s]["subjects"]["validation"]
        r = D.device_rows(s, subs)
        r["fold"] = np.array([ft[s][x] for x in r["subject"]])
        out[s] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mlp", choices=("mlp", "ridge", "arm_a"))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = load_protocol()
    d, _ = D.load_pool()
    D.check_pool(d, p)
    pool = M.Pool(d, dev)
    dv = device_inputs(p)
    fl = folds(d)
    if a.only:
        fl = {k: v for k, v in fl.items() if k in a.only.split(",")}
    names = {"mlp": list(FC_CONFIGS), "ridge": ["ridge_b", "ridge_c"], "arm_a": ["arm_a"]}[a.tag]
    n = len(d["F"])
    preds = {nm: dict(cv=np.full((n, 3), np.nan, np.float32), loco=np.full((n, 3), np.nan, np.float32),
                      lodo=np.full((n, 3), np.nan, np.float32),
                      **{f"dev_cv_{s}": np.full((len(dv[s]["F"]), 3), np.nan, np.float32) for s in DEV_SETS},
                      dev_loco_sjtugaze=np.full((len(dv["sjtugaze"]["F"]), 3), np.nan, np.float32)) for nm in names}
    meta = dict(steps=a.steps, folds={}, configs={})
    for fname, (tr, te) in fl.items():
        t0 = time.time()
        assert not (tr & te).any()
        if a.tag == "mlp":
            models = M.train_fc(pool, tr, FC_CONFIGS, steps=a.steps, log=lambda m: print(fname, m, flush=True))
        elif a.tag == "arm_a":
            from tools.gaze_eval.arms.arm_a import train_arm_a
            models = {"arm_a": train_arm_a(pool, tr, steps=a.steps, log=lambda m: print(fname, m, flush=True))}
        else:
            W = M.train_ridge(pool, tr)
            models = {"ridge_b": M.RidgeModel(W["b"], "b"), "ridge_c": M.RidgeModel(W["c"], "c")}
        kind = fname.rstrip("0123456789") if fname.startswith("cv") else fname.split("_")[0]
        for nm, m in models.items():
            g = M.predict_fc(m, pool, d["F"][te], d["H"][te], d["ray"][te])
            preds[nm][kind][te] = g
            if kind == "cv":
                k = int(fname[2:])
                for s in DEV_SETS:
                    r = dv[s]
                    sel = r["valid"] & (r["fold"] == k)
                    if sel.any():
                        preds[nm][f"dev_cv_{s}"][sel] = M.predict_fc(m, pool, r["F"][sel], r["H"][sel], r["ray"][sel])
            elif kind == "loco":
                _, c, h = fname.split("_")
                r = dv["sjtugaze"]
                sel = r["valid"] & (r["camera"] == c) & (r["fold"] % 2 == int(h))
                if sel.any():
                    preds[nm]["dev_loco_sjtugaze"][sel] = M.predict_fc(m, pool, r["F"][sel], r["H"][sel], r["ray"][sel])
            meta["configs"][nm] = dict(params=int(sum(q.numel() for q in m.parameters())) if a.tag != "ridge" else 402 * 3)
        if fname == "cv0" and a.tag == "mlp":
            torch.save({nm: m.state_dict() for nm, m in models.items()}, OUT / f"models_{a.tag}_cv0.pt")
        meta["folds"][fname] = dict(train_rows=int(tr.sum()), test_rows=int(te.sum()), seconds=round(time.time() - t0, 1))
        print(fname, meta["folds"][fname], flush=True)
        for nm in names:   # save after every fold (resumable by --only)
            path = OUT / f"preds_{nm}.npz"
            old = dict(np.load(path)) if path.exists() else {}
            for k2, v in preds[nm].items():
                if k2 in old and old[k2].shape == v.shape:
                    v = np.where(np.isfinite(v), v, old[k2])
                old[k2] = v
            np.savez(path, **old)
    (OUT / f"run_{a.tag}_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
