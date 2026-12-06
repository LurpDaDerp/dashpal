"""Run-through 3: cross-fitted eye-net points on the R192 front (host device-path). Every pool row's E64m crops are placed by R192's
own landmarks (feats_r192.npz lm_r; rows where R192 failed keep the shipped landmarks and stay not-ok) and run through the fold net
that never saw the row's subject (rt3_eyenet_cf folds and nets), with rt3_eyenet.work; then rt3_r192's assembly: ray from R192's
outer-corner midpoint, rigid fit relief 0.9 on R192's landmarks, rt3_feats features on the substituted landmarks ('en').
Writes build_models/gaze/rt3/feats_r192_cf.npz (feats_r192.npz layout; mesh__ fields copied, en__ fields and lm_e out of fold).

    .venv-models/bin/python -B -m tools.gaze_eval.arms.rt3_r192cf [--procs 10]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import rt3_eyenet as EN
from tools.gaze_eval.arms import rt3_eyenet_cf as CF
from tools.gaze_eval.arms import rt3_feats as F

SRC = D.WT / "build_models/gaze/rt3/feats_r192.npz"
OUT = D.WT / "build_models/gaze/rt3/feats_r192_cf.npz"
TMP = D.WT / "build_models/gaze/rt3/r192cf_tmp"


def work(job):
    s, sub, k, lo, hi = job
    r = np.load(SRC, allow_pickle=False)
    c = dict(np.load(DC.path(s, sub), allow_pickle=False))
    idx = EN.valid_rows(c)
    assert len(idx) == hi - lo and (c["row_index"][idx] == r["row_index"][lo:hi]).all()
    lr = r["lm_r"][lo:hi].astype(c["lm"].dtype)
    fin = np.isfinite(lr).all((1, 2))
    lm = c["lm"].copy()
    lm[idx[fin]] = lr[fin]
    c["lm"] = lm
    f = TMP / f"{s}__{sub}.npz"
    np.savez(f, **c)
    EN.MODEL = CF.model_path(k)
    out = EN.work((s, sub, f))
    f.unlink()
    out["fold"] = k
    print("r192cf", s, sub, k, len(out["ok"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    p = load_protocol()
    fold = json.loads(CF.FOLDS.read_text())["subject_fold"]
    r = np.load(SRC, allow_pickle=False)
    z = np.load(F.OUT, allow_pickle=False)
    st, sb = z["device__set"].astype(str), z["device__subject"].astype(str)
    jobs, lo = [], 0
    for s, sub, _ in DC.plan(p):
        m = np.flatnonzero((st == s) & (sb == str(sub)))
        assert len(m) == 0 or (m[0] == lo and m[-1] == lo + len(m) - 1)
        if len(m):
            jobs.append((s, str(sub), fold[f"{s}:{sub}"], lo, lo + len(m)))
            lo += len(m)
    assert lo == len(r["ok"])
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(work, jobs))
    lm_e = np.concatenate([x["lm"] for x in res]).astype(np.float64)
    ok_e = np.concatenate([x["ok"] for x in res]).astype(bool)
    ri = np.concatenate([x["row_index"] for x in res])
    fd = np.concatenate([np.full(len(x["ok"]), x["fold"], np.int8) for x in res])
    assert (ri == r["row_index"]).all()
    n = len(ri)
    lm_r = r["lm_r"].astype(np.float64)
    ok = r["ok"].astype(bool) & ok_e & np.isfinite(lm_e).all((1, 2))
    K = np.load(D.WT / "build_models/gaze/rt3/g1b_prep.npz", allow_pickle=False)["K_dev"].astype(np.float64)
    W, H = np.full(n, 640.0), np.full(n, 480.0)
    ray, R = r["ray_used"].astype(np.float64), r["Rfit"].astype(np.float64)
    out = {k: r[k] for k in r.files if not k.startswith("en__") and k not in ("lm_e", "ok")}
    out.update(ok=ok, lm_e=lm_e.astype(np.float32), fold=fd)
    good = ok & np.isfinite(R).all((1, 2)) & np.isfinite(ray).all(1)
    eng = np.full((n, 2, 15), np.nan, np.float32)
    raw = np.full((n, 2, 58), np.nan, np.float32)
    vis = np.full((n, 2), np.nan, np.float32)
    Hr = np.full((n, 3, 3), np.nan)
    e, r_, v, g = F.features(lm_e[good], W[good], H[good], K[good], ray[good], R[good])
    eng[good], raw[good], vis[good], Hr[good] = e, r_, v, g["Hr"]
    out.update({"en__eng_fit": eng, "en__raw_fit": raw, "en__vis_fit": vis, "en__Hr_fit": Hr})
    np.savez(OUT, **out)
    d = np.linalg.norm((lm_e[good][:, [468, 473], :2] - r["lm_e"][good][:, [468, 473], :2]) * [640, 480], axis=2).mean(1)
    print("rows", n, "ok", int(ok.sum()), "iris cf vs single net px median", float(np.median(d)), "p90", float(np.percentile(d, 90)))


if __name__ == "__main__":
    main()
