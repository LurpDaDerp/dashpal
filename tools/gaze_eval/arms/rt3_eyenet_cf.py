"""Run-through 3, G1 eye-net line, cross-fitted: every device row's eye points come from an E64m a16w8 net that never saw that
subject (host device-path).

folds   K = 5 disjoint subject folds over every subject of the eye net's training pool (build_data.TRAIN_SETS train_fit) and of
        the device rows (devcache.plan: the sets' train_pool, i.e. train_fit + validation). Per set: subjects sorted, shuffled with
        numpy default_rng([20261205, crc32(set)]), dealt round robin. Writes build_models/eye/train_cf/folds.json.
        Net k (tools/models/eye/train_eye.py --folds folds.json --fold k, then quant_eye.py --only a16w8_minmax) trains and
        calibrates on the training-pool subjects outside fold k, with the single net's recipe, data, labels and jitter.
points  rt3_eyenet.work for every row with the net of the row subject's fold (rt3_eyenet.MODEL set per worker job), then the same
        assembly as rt3_eyenet.main: features (rt3_feats.features, head from the mesh's rigid fit), point check against the float
        landmarks of the same rows. Writes build_models/gaze/rt3/feats_eyenet_cf.npz in feats_eyenet.npz's layout plus `fold`
        (the net's fold id per row), and tools/models/gaze/results/rt3/eyenet_points_cf.json.

    .venv-models/bin/python -B -m tools.gaze_eval.arms.rt3_eyenet_cf folds
    .venv-models/bin/python -B -m tools.gaze_eval.arms.rt3_eyenet_cf points [--procs 4]

Sealed subjects: none is in any list used here (train_fit / train_pool only); tools/gaze_eval/adapters refuses them anyway.
"""
from __future__ import annotations

import argparse
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import rt3_eyenet as R
from tools.gaze_eval.arms import rt3_feats as F

K = 5
SEED = 20261205
CF = D.WT / "build_models/eye/train_cf"
FOLDS = CF / "folds.json"
OUT = D.WT / "build_models/gaze/rt3/feats_eyenet_cf.npz"
RES = D.WT / "tools/models/gaze/results/rt3/eyenet_points_cf.json"
CHUNK = 20_000      # rows per rt3_feats.features call (bounds its float64 temporaries; values unchanged)


def model_path(k: int):
    return CF / f"fold{k}" / "E64m" / "E64m_a16w8_minmax.tflite"


def make_folds() -> dict:
    p = load_protocol()
    subs = {}
    for s in R.BD.TRAIN_SETS:
        subs.setdefault(s, set()).update(map(str, p["sets"][s]["subjects"]["train_fit"]))
    for s, sub, _ in DC.plan(p):
        subs.setdefault(s, set()).add(str(sub))
    sealed = {f"{s}:{x}" for s in subs for x in p["sets"][s]["subjects"]["sealed"]}
    fold = {}
    for s in sorted(subs):
        order = np.random.default_rng([SEED, zlib.crc32(s.encode())]).permutation(sorted(subs[s]))
        for i, x in enumerate(order):
            fold[f"{s}:{x}"] = int(i % K)
    assert not (set(fold) & sealed), "a sealed subject in the folds"
    rep = {"k": K, "seed": SEED, "rule": "per set: sorted subjects, permuted with default_rng([seed, crc32(set)]), round robin",
           "subject_fold": fold, "per_fold": {k: sum(v == k for v in fold.values()) for k in range(K)}}
    CF.mkdir(parents=True, exist_ok=True)
    FOLDS.write_text(json.dumps(rep, indent=1))
    return rep


def work_cf(job):
    s, sub, k = job
    R.MODEL = model_path(k)
    r = R.work((s, sub))
    r["fold"] = np.full(len(r["ok"]), k, np.int8)
    return r


def features_rows(lm, W, Hh, K, ray, R, good):
    """rt3_feats.features on the rows `good`, CHUNK rows per call (features is row-independent, so every value equals one call
    over all rows); lm cast to float64 per chunk. -> eng, raw, vis (float32) and Hr (float64), NaN outside good."""
    n = len(lm)
    eng = np.full((n, 2, 15), np.nan, np.float32)
    raw = np.full((n, 2, 58), np.nan, np.float32)
    vis = np.full((n, 2), np.nan, np.float32)
    Hr = np.full((n, 3, 3), np.nan)
    rows = np.flatnonzero(good)
    for a in range(0, len(rows), CHUNK):
        j = rows[a:a + CHUNK]
        e, r_, v, g = F.features(np.asarray(lm[j], np.float64), W[j], Hh[j], K[j], ray[j], R[j])
        eng[j], raw[j], vis[j], Hr[j] = e, r_, v, g["Hr"]
    return eng, raw, vis, Hr


def save_npz(path, **arrays) -> None:
    """np.savez to a temp name, then rename: a crash never leaves a half-written file under the final name."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def points(procs: int) -> None:
    p = load_protocol()
    fold = json.loads(FOLDS.read_text())["subject_fold"]
    for k in range(K):
        assert model_path(k).exists(), model_path(k)
    jobs = [(s, str(sub), fold[f"{s}:{sub}"]) for s, sub, _ in DC.plan(p)]
    with np.load(F.OUT, allow_pickle=False) as z:                       # each array read once
        ri0, sb0, st0 = z["device__row_index"], z["device__subject"], z["device__set"]
        ray, Rfit = z["device__ray_used"], z["device__Rfit"]
    n = len(ri0)
    # worker results merged as they arrive (job order) into arrays of the final size; landmarks float64 whatever work returns
    lm, lm_mesh, lm_pair = np.empty((n, 478, 3)), np.empty((n, 478, 3)), np.empty((n, 478, 3))
    Kd, pts = np.empty((n, 4)), np.empty((n, 2, 21, 2), np.float32)
    ok, ri, fd = np.empty(n, bool), np.empty(n, np.int64), np.empty(n, np.int8)
    sbs, sts, m = [], [], 0
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn")) as ex:
        for r in ex.map(work_cf, jobs):
            c = len(r["ok"])
            if not c:
                continue
            assert m + c <= n, "row order differs from feats.npz"
            sl = slice(m, m + c)
            lm[sl], lm_mesh[sl], lm_pair[sl], Kd[sl], pts[sl] = r["lm"], r["lm_mesh"], r["lm_pair"], r["K"], r["pts"]
            ok[sl], ri[sl], fd[sl] = r["ok"], r["row_index"], r["fold"]
            sbs.append(np.full(c, r["sub"]))
            sts.append(np.full(c, r["s"]))
            m += c
            del r
    sb, st = np.concatenate(sbs), np.concatenate(sts)
    assert m == n and (ri == ri0).all() and (sb == sb0).all() and (st == st0).all(), "row order differs from feats.npz"
    del ri0, sb0, st0, sbs, sts
    W, Hh = np.full(n, 640.0), np.full(n, 480.0)
    good = ok & np.isfinite(Rfit).all((1, 2)) & np.isfinite(lm).all((1, 2))
    eng, raw, vis, _ = features_rows(lm, W, Hh, Kd, ray, Rfit, good)
    # no row's net saw its subject
    trained_by = {}
    for k in range(K):
        info = json.loads((CF / f"fold{k}" / "E64m" / "screens.json").read_text())
        trained_by[k] = set(info["train_subject_list"])
    leak = int(sum(f"{a}:{b}" in trained_by[int(k)] for a, b, k in zip(st, sb, fd)))
    assert leak == 0, f"{leak} rows from a net that saw the subject"
    in_pool = np.zeros(n, bool)
    for s in np.unique(st):
        in_pool |= (st == s) & np.isin(sb, list(map(str, p["sets"][s]["subjects"]["train_fit"])))
    chk = R.point_check(lm_mesh, lm, lm_pair, st, sb, in_pool)
    del lm, lm_mesh, lm_pair
    save_npz(OUT, device__eng_fit=eng, device__raw_fit=raw, device__vis_fit=vis, pts_px=pts, ok=ok,
             row_index=ri, subject=sb, set=st, eyenet_train_subject=np.zeros(n, bool), fold=fd, eyenet_pool_subject=in_pool)
    info = dict(label="host device-path; cross-fitted eye nets (K = 5, E64m a16w8, host LiteRT): every row's points from the net "
                      "whose training excluded the row's subject; crops placed by the shipped 256 device-path landmarks; point "
                      "errors against the float FaceLandmarker landmarks of the same rows in the same device frame, median, true "
                      "eye widths. Keys '|eyenet_train' = subjects in the eye-net training pool (now out of fold), "
                      "'|not_eyenet_train' = validation subjects",
                rows=int(n), rows_ok=int(ok.sum()), leak_rows=leak, rows_per_fold={int(k): int((fd == k).sum()) for k in range(K)},
                pool_rows=int(in_pool.sum()), points=chk)
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "points"])
    # Memory ceiling: each worker job still runs a whole-record A.load (up to about 1.7 GB, SJTUgaze), plus about 3.3 GB
    # in the parent; 4 workers keep the tree near 10 GB, under the 12 GB per-job cap. More is refused (2026-12-06 review).
    ap.add_argument("--procs", type=int, default=4, choices=range(1, 5), metavar="1-4")
    a = ap.parse_args()
    if a.cmd == "folds":
        rep = make_folds()
        print("folds", rep["per_fold"], "->", FOLDS)
    else:
        points(a.procs)


if __name__ == "__main__":
    main()
