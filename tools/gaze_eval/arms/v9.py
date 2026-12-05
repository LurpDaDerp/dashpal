"""V9 (PROTOCOL amendment 7, section 16): the V8 (amendment 6) recipe plus landmark noise on the DEVICE training rows.

Everything as v8.py (rows, 70/30 mix, set weights, V7 augmentation, folds incl. LBW held out, scores) except: a device training
row, when sampled with augmentation, gets on its face-normalised coordinates F (98 x 2), independently,
- (i) with probability 0.5 one board-minus-twin residual: face(board) - face(twin) of a random still of the 200-still board run
  (build_hw/inject/dev_rg.jsonl vs build_hw/inject/val200_rg.npz, twin lib_rg_v7_assoc_rf.so), stills with a face on both;
- (ii) with probability 0.5 one transplanted device-minus-float difference F(device) - F(float) of a random paired frame (same
  set, subject, row_index on both paths) of ANOTHER subject of the same set, taken only from training rows of the outer fold and
  from the row's own inner CV group (a held-out inner group's differences never reach the inner fit); rows with no donor get none.
Noise draws: torch.Generator seeded 20261207 per fit; the base sampler stream (rows, V7 augmentation) is V8's (SEED 20261205).
Lambda: inner subject-grouped CV (3 groups) on real, unaugmented device rows, grid 0 and 1e-8 .. 1; no clamp.
Labels: device columns "host device-path"; float columns "host float".
Writes tools/models/gaze/results/a3/v9.json, build_models/gaze/arms/preds_v9.npz, preds_v9_device_all.npz, W_ridge_v9.npz.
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
from tools.gaze_eval.arms.v8 import KEYS, LAMS, MixSampler, device_pool  # noqa: F401

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/v9.json"


NOISE_SEED = 20261207
P_BOARD, P_TRANS = 0.5, 0.5
_PAIRS = {}


def board_residuals():
    """(n, 98, 2) face(board) - face(twin) over the board-run stills where both found a face."""
    rows = [json.loads(x) for x in open(D.WT / "build_hw/inject/dev_rg.jsonl")]
    z = np.load(D.WT / "build_hw/inject/val200_rg.npz")
    wh = np.array([640.0, 480.0])
    out = []
    for r in rows:
        k = int(r["index"])
        if not (r.get("face") == 1 and int(z["face"][k]) == 1 and r.get("lm_crc_ok", 1) == 1):
            continue
        fb, _ = D.face_coords(np.asarray(r["lm"], np.float64)[:, :2] * wh)
        ft, _ = D.face_coords(z["lm"][k, :, :2].astype(np.float64) * wh)
        if np.isfinite(fb).all() and np.isfinite(ft).all():
            out.append(fb - ft)
    return np.stack(out)


def pairs(dm, kind):
    """Paired frames: (device dm index, float dm index, dF = F_dev - F_float)."""
    key = id(dm["F"])
    if key not in _PAIRS:
        pos = {(a, str(b), int(c)): i for i, (a, b, c) in enumerate(zip(dm["set"], dm["subject"], dm["row_index"])) if kind[i] == 0}
        di, fi = [], []
        for i in np.flatnonzero(kind == 1):
            j = pos.get((dm["set"][i], str(dm["subject"][i]), int(dm["row_index"][i])))
            if j is not None:
                di.append(i)
                fi.append(j)
        di, fi = np.array(di), np.array(fi)
        _PAIRS[key] = (di, fi, (dm["F"][di].astype(np.float32) - dm["F"][fi].astype(np.float32)))
    return _PAIRS[key]


class NoiseSampler(MixSampler):
    def __init__(self, pool, train_mask, seed, device, kind, dm, grp):
        super().__init__(pool, train_mask, seed, device, kind)
        self.kind = torch.as_tensor(kind)
        self.ng = torch.Generator().manual_seed(NOISE_SEED)
        self.res_i = torch.as_tensor(board_residuals(), dtype=torch.float32)
        di, fi, dF = pairs(dm, kind)
        ok = train_mask[di] & train_mask[fi]
        di, dF = di[ok], dF[ok]
        self.dF = torch.as_tensor(dF)
        keys = np.char.add(np.char.add(dm["set"].astype(str), ":"), dm["subject"].astype(str))
        uk = {k: i for i, k in enumerate(sorted(set(keys.tolist())))}
        self.subj = torch.as_tensor(np.array([uk[k] for k in keys]))          # subject id per dm row
        self.don_subj = self.subj[torch.as_tensor(di)] if len(di) else torch.zeros(0, dtype=torch.long)
        # donor buckets: (set, inner group) -> donor positions; group -1 (rows outside any inner group, e.g. the ship fit) is
        # its own bucket
        self.bucket_of_row = {}
        self.buckets = {}
        sets = dm["set"].astype(str)
        for s in np.unique(sets[di]) if len(di) else []:
            for q in np.unique(grp[di]):
                m = np.flatnonzero((sets[di] == s) & (grp[di] == q))
                if len(m):
                    self.buckets[(s, int(q))] = torch.as_tensor(m)
        self.row_set, self.row_grp = sets, grp
        self.n_pairs = int(len(di))

    def landmark_noise(self, j, F):
        n = len(j)
        dev = self.kind[j] == 1
        u = torch.rand(n, 2, generator=self.ng)
        m1 = torch.nonzero(dev & (u[:, 0] < P_BOARD)).flatten()
        if len(m1):
            F[m1] = F[m1] + self.res_i[torch.randint(len(self.res_i), (len(m1),), generator=self.ng)]
        m2 = torch.nonzero(dev & (u[:, 1] < P_TRANS)).flatten()
        if len(m2) == 0:
            return F
        jj = j[m2].numpy()
        bs = np.array([f"{a}|{b}" for a, b in zip(self.row_set[jj], self.row_grp[jj])])
        for bk in np.unique(bs):
            s, q = bk.rsplit("|", 1)
            cand = self.buckets.get((s, int(q)))
            sel = m2[torch.as_tensor(bs == bk)]
            if cand is None:
                continue
            own = self.subj[j[sel]]
            pick = cand[torch.randint(len(cand), (len(sel),), generator=self.ng)]
            for _ in range(20):                      # resample donors from the row's own subject
                bad = self.don_subj[pick] == own
                if not bad.any():
                    break
                pick[bad] = cand[torch.randint(len(cand), (int(bad.sum()),), generator=self.ng)]
            good = self.don_subj[pick] != own
            F[sel[good]] = F[sel[good]] + self.dF[pick[good]]
        return F


def fit(pool, dm, kind, tr, seed=D.SEED):
    """v8.fit with the noise sampler; inner lambda scored on real, unaugmented device rows only."""
    keys = np.char.add(np.char.add(dm["set"].astype(str), ":"), dm["subject"].astype(str))
    subs = np.random.default_rng(seed).permutation(sorted(set(keys[tr].tolist())))
    grp_of = {s: i % 3 for i, s in enumerate(subs)}
    grp = np.array([grp_of.get(k, -1) for k in keys])
    smp = NoiseSampler(pool, tr, seed, "cpu", kind, dm, grp)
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
    torch.set_num_threads(5)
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
    np.savez(OUT / "W_ridge_v9.npz", **Ws, lambdas=json.dumps(lams), mu=pool.mu.numpy(), sd=pool.sd.numpy())
    np.savez(OUT / "preds_v9.npz", **{k: v.astype(np.float32) for k, v in pred.items()}, kind=kind)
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
               protocol="docs/gaze_eval/PROTOCOL.md section 16 (amendment 7)", lambdas=lams,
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
            row[kname] = dict(v9=_blk(pred["cv"], lab, sub, m, tpm), shipped=_blk(ship, lab, sub, m & sv, tpm),
                              v9_common=_blk(pred["cv"], lab, sub, m & sv), shipped_common=_blk(ship, lab, sub, m & sv))
            if kv == 1:
                res["decomposition"][s] = dict(v9=decompose(pred["cv"][m], lab[m], sub[m]),
                                               shipped=decompose(ship[m & sv], lab[m & sv], sub[m & sv]))
        res["cv"][s] = row
    sj = dm["set"] == "sjtugaze"
    for kname, kv in (("device", 1), ("float", 0)):
        res["loco"][kname] = {c: dict(v9=_blk(pred["loco"], lab, sub, sj & (dm["camera"] == c) & (kind == kv)),
                                      shipped=_blk(ship, lab, sub, sj & (dm["camera"] == c) & (kind == kv) & sv)) for c in D.SJTU_CAMS}
        res["lodo"][kname] = {s: dict(v9=_blk(pred["lodo"], lab, sub, (dm["set"] == s) & (kind == kv)),
                                      shipped=_blk(ship, lab, sub, (dm["set"] == s) & (kind == kv) & sv)) for s in D.LODO_SETS}
        m = (dm["set"] == "lbw") & (kind == kv)
        res["lbw_held_out"][kname] = dict(v9=_blk(pred["lbw_held_out"], lab, sub, m), shipped=_blk(ship, lab, sub, m & sv))
        for key in ("loco", "lodo"):
            vals = [x["v9"]["subject_mean"] for x in res[key][kname].values() if x["v9"]]
            shv = [x["shipped"]["subject_mean"] for x in res[key][kname].values() if x["shipped"]]
            res[key][kname]["aggregate"] = dict(v9=float(np.mean(vals)) if vals else None, shipped=float(np.mean(shv)) if shv else None,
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
    np.savez(OUT / "preds_v9_device_all.npz", set=dall["set"], row_index=dall["row_index"], subject=dall["subject"], pred=gp,
             valid=dall["valid"] & np.isfinite(gp).all(1))
    np.savez(OUT / "preds_shipped_device_all.npz", set=dall["set"], row_index=dall["row_index"], subject=dall["subject"],
             pred=dall["shipped"], valid=dall["shipped_valid"])
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({s: {k: (v["v9"] or {}).get("subject_mean") for k, v in r.items()} for s, r in res["cv"].items()}))


if __name__ == "__main__":
    main()
