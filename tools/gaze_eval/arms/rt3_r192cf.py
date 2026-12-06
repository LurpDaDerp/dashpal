"""Run-through 3: cross-fitted eye-net points on the R192 front (host device-path). Every pool row's E64m crops are placed by R192's
own landmarks (feats_r192.npz lm_r; rows where R192 failed keep the shipped landmarks and stay not-ok) and run through the fold net
that never saw the row's subject (rt3_eyenet_cf folds and nets), with rt3_eyenet.work; then rt3_r192's assembly: ray from R192's
outer-corner midpoint, rigid fit relief 0.9 on R192's landmarks, rt3_feats features on the substituted landmarks ('en').
Writes build_models/gaze/rt3/feats_r192_cf.npz (feats_r192.npz layout; mesh__ fields copied, en__ fields and lm_e out of fold).

    .venv-models/bin/python -B -m tools.gaze_eval.arms.rt3_r192cf [--procs 4]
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
    """job = (set, subject, fold, lo, hi[, lm_r rows lo:hi, row_index rows lo:hi]); without the two slices they are read from SRC."""
    s, sub, k, lo, hi = job[:5]
    if len(job) > 5:
        lr, ri_src = job[5], job[6]
    else:
        with np.load(SRC, allow_pickle=False) as r:
            lr, ri_src = r["lm_r"][lo:hi].copy(), r["row_index"][lo:hi].copy()
    with np.load(DC.path(s, sub), allow_pickle=False) as z:
        c = dict(z)
    idx = EN.valid_rows(c)
    assert len(idx) == hi - lo and (c["row_index"][idx] == ri_src).all()
    lr = lr.astype(c["lm"].dtype)
    fin = np.isfinite(lr).all((1, 2))
    lm = c["lm"].copy()
    lm[idx[fin]] = lr[fin]
    c["lm"] = lm
    f = TMP / f"{s}__{sub}.npz"
    np.savez(f, **c)
    EN.MODEL = CF.model_path(k)
    out = EN.work((s, sub, f))
    f.unlink()
    for key in ("lm_mesh", "lm_pair", "pts"):        # unused by main: not sent back
        out.pop(key, None)
    out["fold"] = k
    print("r192cf", s, sub, k, len(out["ok"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    # Memory ceiling: each worker job still runs a whole-record A.load (up to about 1.7 GB, SJTUgaze), plus about 3.3 GB
    # in the parent; 4 workers keep the tree near 10 GB, under the 12 GB per-job cap. More is refused (2026-12-06 review).
    ap.add_argument("--procs", type=int, default=4, choices=range(1, 5), metavar="1-4")
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    p = load_protocol()
    fold = json.loads(CF.FOLDS.read_text())["subject_fold"]
    with np.load(SRC, allow_pickle=False) as r:                       # each array read once
        out = {k: r[k] for k in r.files if not k.startswith("en__") and k not in ("lm_e", "ok")}
        ok_src = r["ok"].astype(bool)
        iris_single = r["lm_e"][:, [468, 473], :2]                    # single-net iris centres, for the closing print
    with np.load(F.OUT, allow_pickle=False) as z:
        st, sb = z["device__set"].astype(str), z["device__subject"].astype(str)
    lm_r, ri_src = out["lm_r"], out["row_index"]
    jobs, lo = [], 0
    for s, sub, _ in DC.plan(p):
        m = np.flatnonzero((st == s) & (sb == str(sub)))
        assert len(m) == 0 or (m[0] == lo and m[-1] == lo + len(m) - 1)
        if len(m):
            jobs.append((s, str(sub), fold[f"{s}:{sub}"], lo, lo + len(m), lm_r[lo:lo + len(m)], ri_src[lo:lo + len(m)]))
            lo += len(m)
    n = len(ok_src)
    assert lo == n
    # worker results merged as they arrive (job order) into arrays of the final size; lm_e float64 whatever work returns
    lm_e, ok_e = np.empty((n, 478, 3)), np.empty(n, bool)
    ri, fd = np.empty(n, np.int64), np.empty(n, np.int8)
    i = 0
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn")) as ex:
        for x in ex.map(work, jobs):
            c = len(x["ok"])
            assert i + c <= n
            lm_e[i:i + c], ok_e[i:i + c], ri[i:i + c], fd[i:i + c] = x["lm"], x["ok"], x["row_index"], x["fold"]
            i += c
            del x
    del jobs
    assert i == n and (ri == ri_src).all()
    ok = ok_src & ok_e & np.isfinite(lm_e).all((1, 2))
    with np.load(D.WT / "build_models/gaze/rt3/g1b_prep.npz", allow_pickle=False) as g1:
        K = g1["K_dev"].astype(np.float64)
    W, H = np.full(n, 640.0), np.full(n, 480.0)
    ray, R = out["ray_used"].astype(np.float64), out["Rfit"].astype(np.float64)
    out.update(ok=ok, lm_e=lm_e.astype(np.float32), fold=fd)
    good = ok & np.isfinite(R).all((1, 2)) & np.isfinite(ray).all(1)
    eng, raw, vis, Hr = CF.features_rows(lm_e, W, H, K, ray, R, good)
    out.update({"en__eng_fit": eng, "en__raw_fit": raw, "en__vis_fit": vis, "en__Hr_fit": Hr})
    CF.save_npz(OUT, **out)
    del out
    d = np.linalg.norm((lm_e[:, [468, 473], :2][good] - iris_single[good]) * [640, 480], axis=2).mean(1)
    print("rows", n, "ok", int(ok.sum()), "iris cf vs single net px median", float(np.median(d)), "p90", float(np.percentile(d, 90)))


if __name__ == "__main__":
    main()
