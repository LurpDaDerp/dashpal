"""V8 (PROTOCOL amendment 6, section 15): the V7 recipe fitted on device-path features mixed with float features.

Rows: the float pool (all sets) plus the device-path rows of the amendment-6 subsample (devcache.py: training-pool caches, and the
validation subjects' full caches subsampled with the same rule) for LBW, MPIIFaceGaze, SJTUgaze, Columbia; device rows keep the
device validity bit (flags & 2) and only valid labelled rows train. Mix: in each adapter set, 70 % of the set's sampling weight on
its device rows and 30 % on its float rows; set weights sqrt(n_float) as before; MobilePoG, Gaze4HRI, RGBDGaze float only.
Augmentation as V7 on both kinds of rows. Lambda: inner subject-grouped CV (3 groups) scored on device rows only, grid 0 and
1e-8 .. 1. Folds: the selection folds (CV, LOCO, LODO) plus one LBW-held-out fold.
Scores (device rows, the qualify numbers; float rows as the reference column), next to the shipped model's own device output on
the same rows. Labels: device columns "host device-path"; float columns "host float". MobilePoG, Gaze4HRI, RGBDGaze: float only.
Writes tools/models/gaze/results/a3/v8.json, build_models/gaze/arms/preds_v8.npz, preds_v8_device_all.npz (generic file for
pitch_check: set / row_index / pred / valid over every subsampled device row) and W_ridge_v8.npz.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import ablate as AB
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import models as M
from tools.gaze_eval.arms.held_out import decompose
from tools.gaze_eval.arms.run import folds

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/v8.json"
DEV_SHARE = 0.7
LAMS = [0.0] + list(10.0 ** np.arange(-8, 0.5, 1.0))
KEYS = ("F", "iod", "ray", "H", "label", "subject", "camera", "row_index", "set", "fold")


def device_pool(p):
    ft = D.fold_table(p)
    rows, allrows = [], []
    for s, sub, is_val in DC.plan(p):
        own = DC.path(s, sub).exists()
        c = dict(np.load(DC.path(s, sub), allow_pickle=False)) if own else DC.subsample_validation(s, sub)
        n = len(c["row_index"])
        feat = c["feat"].reshape(-1, 98, 4)
        ray = c["ray"].astype(np.float64)
        hR = c["head_R"].reshape(-1, 3, 3).astype(np.float64)
        okr = np.isfinite(ray).all(1)
        H = np.full_like(hR, np.nan)
        H[okr] = ray_rotation(ray[okr]) @ hR[okr]
        lab = c["label"].astype(np.float64)
        valid = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(feat).all((1, 2)) & np.isfinite(H).all((1, 2)) & okr
        labelled = np.isfinite(lab).all(1)
        allrows.append(dict(set=np.full(n, s), subject=np.full(n, str(sub)), row_index=c["row_index"].astype(np.int64), valid=valid,
                            labelled=labelled, shipped=c["gaze"].astype(np.float64), shipped_valid=(c["flags"].astype(int) & 2) > 0))
        m = valid & labelled
        rows.append(dict(F=feat[m, :, :2].astype(np.float32), iod=c["iod_px"][m].astype(np.float32), ray=ray[m].astype(np.float32),
                         H=H[m].reshape(-1, 9).astype(np.float32), label=lab[m].astype(np.float32), subject=np.full(m.sum(), str(sub)),
                         camera=c["camera"][m].astype(str), row_index=c["row_index"][m].astype(np.int64), set=np.full(m.sum(), s),
                         fold=np.full(m.sum(), ft[s][str(sub)] if str(sub) in ft[s] else ft[s][sub]),
                         shipped=c["gaze"][m].astype(np.float64), shipped_valid=((c["flags"].astype(int) & 2) > 0)[m]))
    cat = lambda L: {k: np.concatenate([r[k] for r in L]) for k in L[0]}  # noqa: E731
    return cat(rows), cat(allrows)


class MixSampler(M.Sampler):
    def __init__(self, pool, train_mask, seed, device, kind):
        super().__init__(pool, train_mask, seed, device)
        idx = self.idx.cpu().numpy()
        sets, kd = pool.d["set"][idx], kind[idx]
        w = np.zeros(len(idx))
        for s in np.unique(sets):
            mf, md = (sets == s) & (kd == 0), (sets == s) & (kd == 1)
            base = np.sqrt(max(mf.sum(), 1))
            if md.any() and mf.any():
                w[mf], w[md] = (1 - DEV_SHARE) * base / mf.sum(), DEV_SHARE * base / md.sum()
            elif mf.any():
                w[mf] = base / mf.sum()
            else:
                w[md] = base / md.sum()
        self.p = torch.as_tensor(w / w.sum(), device=device, dtype=torch.float32)


def fit(pool, dm, kind, tr, seed=D.SEED):
    """ablate.fit_inner with the mixed sampler; inner lambda scored on device rows only."""
    keys = np.char.add(np.char.add(dm["set"].astype(str), ":"), dm["subject"].astype(str))
    subs = np.random.default_rng(seed).permutation(sorted(set(keys[tr].tolist())))
    grp_of = {s: i % 3 for i, s in enumerate(subs)}
    grp = np.array([grp_of.get(k, -1) for k in keys])
    smp = MixSampler(pool, tr, seed, "cpu", kind)
    A = torch.zeros(3, 402, 402, dtype=torch.float64)
    b = torch.zeros(3, 402, 3, dtype=torch.float64)
    n = int(tr.sum())
    gt = torch.as_tensor(grp)
    for i in range(0, n, 65536):
        x, H, y = smp.batch(min(65536, n - i))
        X = AB._X(pool, x)
        g = gt[smp.last[0]]
        for q in range(3):
            m = g == q
            A[q] += X[m].T @ X[m]
            b[q] += X[m].T @ y[m].double()
    tot_A, tot_b = A.sum(0), b.sum(0)
    rng = np.random.default_rng(seed)
    err = np.zeros(len(LAMS))
    for q in range(3):
        idx = np.flatnonzero(tr & (grp == q) & (kind == 1))
        if len(idx) == 0:
            continue
        Aq, bq = tot_A - A[q], tot_b - b[q]
        idx = rng.choice(idx, min(len(idx), 30000), replace=False)
        j = torch.as_tensor(idx)
        X = AB._X(pool, pool.inputs(pool.F[j], pool.H[j]))
        y = (M.ray_rot_t(pool.ray[j]) @ pool.label[j][..., None])[..., 0].double()
        for li, lam in enumerate(LAMS):
            W = AB._solve(Aq, bq, lam)
            pr = torch.nn.functional.normalize(X @ W, dim=-1)
            err[li] += torch.rad2deg(torch.arccos((pr * y).sum(1).clamp(-1, 1))).mean().item()
    lam = float(LAMS[int(np.argmin(err))])
    return AB._solve(tot_A, tot_b, lam).float(), lam, err.tolist()


def _blk(pred, lab, sub, m, tpm=None):
    m = m & np.isfinite(pred).all(1) & np.isfinite(lab).all(1)
    if not m.any():
        return None
    out = dict(subject_mean=S.error_block(G.ang_err(pred[m], lab[m]), sub[m])["subject_mean"], frames=int(m.sum()),
               subjects=int(len(np.unique(sub[m]))), pitch_gain=S.pitch_gain_r(pred[m], lab[m])["pitch_gain"])
    if tpm is not None:
        y, _ = G.yaw_pitch_deg(pred[m])
        out["pitch_to_mean"] = S.error_block(G.ang_err(G.vec_from_yaw_pitch(y, np.full_like(y, tpm)), lab[m]), sub[m])["subject_mean"]
    return out


def main():
    torch.set_num_threads(8)
    p = load_protocol()
    d, _ = D.load_pool()
    D.check_pool(d, p)
    dv, dall = device_pool(p)
    nf = len(d["F"])
    dm = {k: np.concatenate([np.asarray(d[k]), np.asarray(dv[k])]) for k in KEYS}
    kind = np.concatenate([np.zeros(nf, int), np.ones(len(dv["F"]), int)])
    AB.set_variant(AB.VARIANTS["V7_V6_lambda_fixed_0.1"])          # V7 augmentation settings
    pool = M.Pool(dm, "cpu")
    fl = folds(dm)
    fl["lodo_lbw"] = (dm["set"] != "lbw", dm["set"] == "lbw")
    lab = dm["label"].astype(np.float64)
    n = len(lab)
    pred = {k: np.full((n, 3), np.nan) for k in ("cv", "loco", "lodo", "lbw_held_out")}
    lams, Ws, inner = {}, {}, {}
    for fname, (tr, te) in fl.items():
        W, lam, e = fit(pool, dm, kind, tr)
        lams[fname], Ws[fname], inner[fname] = lam, W.numpy(), e
        kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
        idx = np.flatnonzero(te)
        pred[kd][idx] = AB.to_cam(AB.g_ray(pool, W, dm["F"][idx], dm["H"][idx]), dm["ray"][idx])
        print(fname, "lambda", lam, flush=True)
    np.savez(OUT / "W_ridge_v8.npz", **Ws, lambdas=json.dumps(lams), mu=pool.mu.numpy(), sd=pool.sd.numpy())
    np.savez(OUT / "preds_v8.npz", **{k: v.astype(np.float32) for k, v in pred.items()}, kind=kind)
    ship = np.full((n, 3), np.nan)
    for s in D.TRAIN_SETS:
        m = (dm["set"] == s) & (kind == 0)
        ship[m] = D.shipped_float(s, dm["row_index"][m])
    sv = np.zeros(n, bool)
    ship[kind == 1] = dv["shipped"]
    sv[kind == 1] = dv["shipped_valid"]
    sv[kind == 0] = np.isfinite(ship[kind == 0]).all(1)
    sub = dm["subject"].astype(str)
    # LBW pitch-to-mean: mean label pitch of the LBW training rows of each CV fold, by kind
    res = dict(what=__doc__.split("\n")[0], labels={"device": "host device-path", "float": "host float"},
               protocol="docs/gaze_eval/PROTOCOL.md section 15 (amendment 6, commit 0f2e7a6)", lambdas=lams,
               rows=dict(float=int(nf), device=int((kind == 1).sum()),
                         device_per_set={s: int(((dm["set"] == s) & (kind == 1)).sum()) for s in DC.K}),
               float_only_sets=["mobilepog", "gaze4hri", "rgbdgaze"], cv={}, loco={}, lodo={}, lbw_held_out={}, decomposition={})
    for s in D.TRAIN_SETS:
        row = {}
        for kname, kv in (("device", 1), ("float", 0)):
            m = (dm["set"] == s) & (kind == kv)
            if not m.any():
                continue
            tpm = None
            if s == "lbw":
                lp = G.yaw_pitch_deg(lab[m])[1]
                tpm = float(lp.mean())
            row[kname] = dict(v8=_blk(pred["cv"], lab, sub, m, tpm), shipped=_blk(ship, lab, sub, m & sv, tpm),
                              v8_common=_blk(pred["cv"], lab, sub, m & sv), shipped_common=_blk(ship, lab, sub, m & sv))
            if kv == 1:
                res["decomposition"][s] = dict(v8=decompose(pred["cv"][m], lab[m], sub[m]),
                                               shipped=decompose(ship[m & sv], lab[m & sv], sub[m & sv]))
        res["cv"][s] = row
    sj = dm["set"] == "sjtugaze"
    for kname, kv in (("device", 1), ("float", 0)):
        res["loco"][kname] = {c: dict(v8=_blk(pred["loco"], lab, sub, sj & (dm["camera"] == c) & (kind == kv)),
                                      shipped=_blk(ship, lab, sub, sj & (dm["camera"] == c) & (kind == kv) & sv)) for c in D.SJTU_CAMS}
        res["lodo"][kname] = {s: dict(v8=_blk(pred["lodo"], lab, sub, (dm["set"] == s) & (kind == kv)),
                                      shipped=_blk(ship, lab, sub, (dm["set"] == s) & (kind == kv) & sv)) for s in D.LODO_SETS}
        m = (dm["set"] == "lbw") & (kind == kv)
        res["lbw_held_out"][kname] = dict(v8=_blk(pred["lbw_held_out"], lab, sub, m), shipped=_blk(ship, lab, sub, m & sv))
        for key in ("loco", "lodo"):
            vals = [x["v8"]["subject_mean"] for x in res[key][kname].values() if x["v8"]]
            shv = [x["shipped"]["subject_mean"] for x in res[key][kname].values() if x["shipped"]]
            res[key][kname]["aggregate"] = dict(v8=float(np.mean(vals)) if vals else None, shipped=float(np.mean(shv)) if shv else None,
                                                n=len(vals))
        mm = sj & (kind == kv)
        res["loco"][kname]["pooled_pitch_gain"] = S.pitch_gain_r(pred["loco"][mm], lab[mm])["pitch_gain"] if mm.any() else None
    # generic file for pitch_check (every subsampled device row, valid or not)
    key = {(a, str(b), int(c)): i for i, (a, b, c) in enumerate(zip(dm["set"], sub, dm["row_index"])) if kind[i] == 1}
    gp = np.full((len(dall["set"]), 3), np.nan)
    for i, (a, b, c) in enumerate(zip(dall["set"], dall["subject"], dall["row_index"])):
        j = key.get((a, str(b), int(c)))
        if j is not None:
            gp[i] = pred["cv"][j]
    np.savez(OUT / "preds_v8_device_all.npz", set=dall["set"], row_index=dall["row_index"], subject=dall["subject"], pred=gp,
             valid=dall["valid"] & np.isfinite(gp).all(1))
    np.savez(OUT / "preds_shipped_device_all.npz", set=dall["set"], row_index=dall["row_index"], subject=dall["subject"],
             pred=dall["shipped"], valid=dall["shipped_valid"])
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({s: {k: (v["v8"] or {}).get("subject_mean") for k, v in r.items()} for s, r in res["cv"].items()}))


if __name__ == "__main__":
    main()
