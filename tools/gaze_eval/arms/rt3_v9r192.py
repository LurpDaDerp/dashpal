"""Run-through 3: V9-R192, V9's ridge recipe (arms/v9.py: V8 rows and mix, V7 augmentation, board-residual and transplanted
device-minus-float landmark noise, inner-CV lambda, the same folds incl. LBW held out) refitted with the device rows of the F4
firmware twin (build_models/gaze/devpath/pool_k_f4: R192 + E64m on R192's corners, the firmware's own tokens, matrix head and
ray). The twin exists for LBW, MPIIFaceGaze and SJTUgaze; Columbia has no F4 device rows, so here Columbia enters by its float
rows only (as the float-only sets). The board residuals are the 256 front's board run (no R192 board run exists): kept as the
recipe's noise model. Labels: device rows host device-path, float rows host float.

Outputs:
  build_models/gaze/rt3/W_ridge_v9r192.npz   per-fold weights (cv0..9, loco_*, lodo_*, lodo_lbw) + 'all' (every row), mu, sd
  build_models/gaze/rt3/preds_glance_r192_V9R192.npz (and _r192cf_) the fold predictions on the rt3 table rows (V9_R192__<key>),
      Columbia device rows NaN
  tools/models/gaze/results/rt3/v9r192.json  lambdas, rows, far seat (each far-seat subject by its own CV fold's weights, on the
      F4 far-seat caches' own tokens / head / ray)

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_v9r192 [--measure <fold>]   (--measure: fit that one fold only, no writes)
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import ablate as AB
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import models as M
from tools.gaze_eval.arms import v9 as V9
from tools.gaze_eval.arms.run import folds
from tools.gaze_eval.arms.v8 import KEYS

F4 = D.WT / "build_models/gaze/devpath/pool_k_f4"
WOUT = D.WT / "build_models/gaze/rt3/W_ridge_v9r192.npz"
RES = D.WT / "tools/models/gaze/results/rt3/v9r192.json"
PRED = D.WT / "build_models/gaze/rt3/preds_glance_{}_V9R192.npz"
TKEYS = ("cv", "loco", "lodo", "lbw_held_out")


def savez_atomic(path, **arrs):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


_RES = []


def board_residuals_once():
    """v9.board_residuals with every val200_rg array read once (never index a lazy npz archive in a loop); cached per process."""
    if not _RES:
        rows = [json.loads(x) for x in open(D.WT / "build_hw/inject/dev_rg.jsonl")]
        with np.load(D.WT / "build_hw/inject/val200_rg.npz") as z:
            face, lm = z["face"].copy(), z["lm"][:, :, :2].astype(np.float64)
        wh = np.array([640.0, 480.0])
        out = []
        for r in rows:
            k = int(r["index"])
            if not (r.get("face") == 1 and int(face[k]) == 1 and r.get("lm_crc_ok", 1) == 1):
                continue
            fb, _ = D.face_coords(np.asarray(r["lm"], np.float64)[:, :2] * wh)
            ft, _ = D.face_coords(lm[k] * wh)
            if np.isfinite(fb).all() and np.isfinite(ft).all():
                out.append(fb - ft)
        _RES.append(np.stack(out))
    return _RES[0]


V9.board_residuals = board_residuals_once


def fh(c):
    feat = c["feat"].reshape(-1, 98, 4)
    ray = c["ray"].astype(np.float64)
    hR = c["head_R"].reshape(-1, 3, 3).astype(np.float64)
    okr = np.isfinite(ray).all(1) & np.isfinite(hR).all((1, 2))
    H = np.full_like(hR, np.nan)
    H[okr] = ray_rotation(ray[okr]) @ hR[okr]
    valid = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(feat).all((1, 2)) & np.isfinite(H).all((1, 2)) & okr
    return feat, ray, H, valid


def device_pool_f4(p):
    """v8.device_pool on the F4 twin caches (LBW, MPIIFaceGaze, SJTUgaze)."""
    ft = D.fold_table(p)
    rows = []
    for s, sub, _ in DC.plan(p):
        f = F4 / s / f"{sub}.npz"
        if not f.exists():
            continue
        c = dict(np.load(f, allow_pickle=False))
        feat, ray, H, valid = fh(c)
        lab = c["label"].astype(np.float64)
        m = valid & np.isfinite(lab).all(1)
        rows.append(dict(F=feat[m, :, :2].astype(np.float32), iod=c["iod_px"][m].astype(np.float32), ray=ray[m].astype(np.float32),
                         H=H[m].reshape(-1, 9).astype(np.float32), label=lab[m].astype(np.float32), subject=np.full(m.sum(), str(sub)),
                         camera=c["camera"][m].astype(str), row_index=c["row_index"][m].astype(np.int64), set=np.full(m.sum(), s),
                         fold=np.full(m.sum(), ft[s][str(sub)] if str(sub) in ft[s] else ft[s][sub])))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def main(measure=None):
    torch.set_num_threads(int(os.environ.get("RT3_THREADS", "5")))
    p = load_protocol()
    d, _ = D.load_pool()
    D.check_pool(d, p)
    dv = device_pool_f4(p)
    nf = len(d["F"])
    dm = {k: np.concatenate([np.asarray(d[k]), np.asarray(dv[k])]) for k in KEYS}
    kind = np.concatenate([np.zeros(nf, int), np.ones(len(dv["F"]), int)])
    AB.set_variant(AB.VARIANTS["V7_V6_lambda_fixed_0.1"])
    pool = M.Pool(dm, "cpu")
    fl = folds(dm)
    fl["lodo_lbw"] = (dm["set"] != "lbw", dm["set"] == "lbw")
    fl["all"] = (np.ones(len(kind), bool), np.zeros(len(kind), bool))
    n = len(kind)
    pred = {k: np.full((n, 3), np.nan) for k in TKEYS}
    lams, Ws = {}, {}
    if measure:
        import time
        t0 = time.time()
        W, lam, _ = V9.fit(pool, dm, kind, fl[measure][0])
        print("measure", measure, "lambda", lam, "rows", int(fl[measure][0].sum()), "s", round(time.time() - t0, 1), flush=True)
        return
    for fname, (tr, te) in fl.items():
        W, lam, _ = V9.fit(pool, dm, kind, tr)
        lams[fname], Ws[fname] = lam, W.numpy()
        if fname != "all":
            kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
            idx = np.flatnonzero(te)
            pred[kd][idx] = AB.to_cam(AB.g_ray(pool, W, dm["F"][idx], dm["H"][idx]), dm["ray"][idx])
        print(fname, "lambda", lam, flush=True)
    savez_atomic(WOUT, **Ws, lambdas=json.dumps(lams), mu=pool.mu.numpy(), sd=pool.sd.numpy())
    # onto the rt3 table rows (the G1 table: device rows of the four adapter sets, then float rows)
    from tools.gaze_eval.arms import rt3_g1 as G1
    t = G1.table(G1.load("eyenet"))
    pos = {(int(k), a, str(b), int(c)): i for i, (k, a, b, c) in enumerate(zip(kind, dm["set"].astype(str), dm["subject"], dm["row_index"]))}
    j = np.array([pos.get((int(k), a, str(b), int(c)), -1) for k, a, b, c in zip(t["kind"], t["set"].astype(str), t["subject"], t["row_index"])])
    out = {}
    for key in TKEYS:
        a = np.full((len(j), 3), np.nan, np.float32)
        a[j >= 0] = pred[key][j[j >= 0]]
        out[f"V9_R192__{key}"] = a
    for fr in ("r192", "r192cf"):
        savez_atomic(PRED.with_name(PRED.name.format(fr)), **out)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, label="host device-path (device rows); host float (float rows)", lambdas=lams,
               rows=dict(float=int(nf), device=int((kind == 1).sum()), device_per_set={s: int(((dm["set"] == s) & (kind == 1)).sum())
                                                                                      for s in ("lbw", "mpiifacegaze", "sjtugaze")},
                         table_matched=int((j >= 0).sum()), table_unmatched=int((j < 0).sum())), far={})
    # far seat: the F4 far-seat caches, each subject by its own CV fold's weights
    ft = D.fold_table(p)
    for dd in sorted((D.WT / "build_models/gaze/devpath").glob("shipped_iod*_f4")):
        cs = [dict(np.load(f, allow_pickle=False)) for f in sorted(dd.glob("*/*.npz"))]
        for c in cs:
            s = str(json.loads(str(c["meta"]))["set"]) if "meta" in c else None
            sub = str(c["subject"][0])
            feat, ray, H, valid = fh(c)
            W = torch.as_tensor(Ws[f"cv{ft[s][sub]}"], dtype=torch.float32)
            g = np.full((len(valid), 3), np.nan)
            g[valid] = AB.to_cam(AB.g_ray(pool, W, feat[valid, :, :2].astype(np.float32), H[valid].reshape(-1, 9).astype(np.float32)), ray[valid])
            const = S.constant_pred(c["ray_annot"], c["ray_float"])
            sc = S.score_path(g, valid, c["label"].astype(np.float64), c["subject"], const)
            res["far"][f"{dd.name}|{s}:{sub}"] = dict(error_valid_subject_mean=sc["valid_frames"].get("subject_mean"),
                                                      pitch_gain=sc.get("pitch_gain"), valid_share=sc["valid_share"])
            print("far", dd.name, s, sub, res["far"][f"{dd.name}|{s}:{sub}"], flush=True)
    write_atomic(RES, json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    main(sys.argv[sys.argv.index("--measure") + 1] if "--measure" in sys.argv else None)
