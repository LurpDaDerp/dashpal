"""Addendum 4, R1: heads that know the scale, judged on the all-subject held-out curves.

Rows: every non-sealed subject that holds a CV fold in LBW (18), MPIIFaceGaze (10), SJTUgaze (10) and Columbia (8), re-rendered
through the device path (pinned F4 E1 twin, a4_curve's cache: validation subjects from group 'ctrl', the others from group 'all')
at IOD 120 / 90 / 60 / 45 / 32 px in the ideal and noise camera arms. A row enters a scale only if its native IOD is at least the
target (no upsampling), so every scale difference below is taken on the rows present at both scales (paired by subject and row).

Stages (each resumes; each run in dashpal-jobs.slice with its own cap):
  inputs   device-path head inputs per cell (a4_curve.device_inputs + V9's iod) -> build_models/gaze/a4/inp/<arm>/<mode>/<set>/<u>.npz
  bins     bins_gate fits (rt3_g2.train, gate=True, the rt3_g5export recipe):
             E1    lodo_<set> x 4 and loco_<cam>_<half> x 8 on the rt3 table as it is (the store lacks them)
             aug   cv0..9, lodo x 4, loco x 8 on the rt3 table plus the re-rendered rows of both arms (kind 1 of their set),
                   the set's device weight split equally over the scale groups (native, 120, 90, 60, 45, 32)
           -> build_models/gaze/a4/r1/bins_<line>/<fold>.pt; plus each cv fold's predictions on the native device rows of the
              rt3 table (near-scale CV at protocol scale)
  v9       V9_R192 fits (arms/v9.fit, V7 settings, the same pool as rt3_v9r192):
             E1    lodo_columbia (W_ridge_v9r192.npz holds the others)
             aug   cv0..9, lodo x 4, loco x 8 with the re-rendered rows added (row_index offset so they never pair with a float
                   row for the transplanted noise), sampler weights balanced over the scale groups as for bins
           -> build_models/gaze/a4/r1/v9_<line>.npz (+ native-row predictions)
  score    every line on every row by its held-out model, three schemes: cv (by fold), lodo (the row's set held out), loco
           (SJTU: the row's camera and fold half held out); paired scale differences and line-against-E1 differences per set with
           bootstrap intervals over subjects; the rule of dashpal-2c's message of 18:03 -> tools/models/gaze/results/a4/r1_curve.json

Lines (E1 = V9_R192 + bins_gate, g5_combo.combine):
  E1          the held-out E1 (V9 cv<k> / lodo / loco, bins_gate cv<k> from bins_gate_folds.pt, lodo / loco refitted here)
  E1_nosize   bins_gate's face-size input (feature 147, log device IOD) held at its model's training mean      (constants only)
  E1_clamp    the size input clamped to the 1st-99th percentile of the device rows of the row's own set in training (cv only:
              a held-out set has no range of its own)                                                             (constants only)
  E1_fix90    the size input fixed at log 90 (IOD 90 px, the in-car seat at 0.66 m)                               (constants only)
  E1_sizew    the E1 mean with bins_gate's weight w = clip((IOD - L0) / (L1 - L0), 0, 1), ridge weight 1; (L0, L1) chosen on
              the train_fit subjects (validation subjects excluded from the choice), ideal arm, cv scheme          (constants only)
  aug         V9_R192 and bins_gate both refitted with the re-rendered rows (R1 ii)
  V9, bins, aug_V9, aug_bins   the parts alone (diagnosis)

    .venv/bin/python -B -m tools.gaze_eval.a4_r1 inputs|bins|v9|score [--measure] [--line E1|aug]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from tools.gaze_eval import a4_curve as AC
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol

SETS = ("lbw", "mpiifacegaze", "sjtugaze", "columbia")
MODES = (120, 90, 60, 45, 32)
ARMS2 = ("ideal", "noise")
INP = AC.ROOT / "inp"
FITS = AC.ROOT / "r1"
OUT = AC.RES / "r1_curve.json"
CAMS = ("GP1", "GP2", "GP3", "GP4")
LODO = tuple(f"lodo_{s}" for s in SETS)
LOCO = tuple(f"loco_{c}_{h}" for c in CAMS for h in (0, 1))
CV = tuple(f"cv{k}" for k in range(10))
FIX_IOD = 90.0
AUG_ROW_OFFSET = 10 ** 9
NBOOT = 2000
AUG = {"aug": None, "augh": 0.5}
SYN = ("syn25", "syn50")          # a4_r2: aug's V9 + bins_gate refitted with synthetic rows (fits written by a4_r2)    # refit lines: the native rows' share of a set's device weight (None = an equal group)
SIZEW_GRID = [(None, None)] + [(round(L1 * f, 1), float(L1)) for L1 in (45, 60, 75, 90, 105, 120) for f in (0.5, 0.75)]


def subjects(p):
    from tools.gaze_eval.arms import data as AD
    ft = AD.fold_table(p)
    out = [(s, u) for s in SETS for u in sorted(ft[s]) if ft[s][u] >= 0]
    for s, u in out:
        if u in p["sets"][s]["subjects"]["sealed"]:
            raise SystemExit(f"sealed subject {s}:{u}")
    return out, ft


def _save(path, **arrs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ inputs
def inputs(procs=8, measure=False, log=print):
    from tools.gaze_eval import g5_devpath as GD
    p = load_protocol()
    subs, _ = subjects(p)
    t0 = time.time()
    for arm in ARMS2:
        for mode in MODES:
            for s, u in subs:
                src = AC.cell_path("dev", arm, mode, s, u)
                dst = INP / arm / str(mode) / s / f"{u}.npz"
                if not src.exists() or (dst.exists() and not measure):
                    continue
                with np.load(src, allow_pickle=False) as z:
                    c = {k: z[k] for k in z.files if k != "meta"}
                di = AC.device_inputs(c, procs)
                face = (c["flags"].astype(int) & 1) > 0
                lm_e = np.where(face[:, None, None], c["lm"], np.nan).astype(np.float32)
                _, iod9, _, _, _ = GD.v9_inputs(lm_e, c["ray"], c["head_R"], c["flags"])
                out = {k: di[k] for k in ("X", "V", "Hr", "rayb", "okb", "Fv", "Hv", "ray9", "okv")}
                out.update(iod9=iod9, label=c["label"], subject=c["subject"].astype(str), camera=c["camera"].astype(str),
                           row_index=c["row_index"].astype(np.int64), native_iod=c["native_iod"])
                log(f"inputs {arm} {mode} {s} {u}: {len(c['label'])} rows, okv {out['okv'].mean():.3f}, {time.time() - t0:.0f} s",
                    flush=True)
                if measure:
                    return
                _save(dst, **out)


def load_inp(arm, sets=SETS):
    p = load_protocol()
    subs, ft = subjects(p)
    parts = []
    for mode in MODES:
        for s, u in subs:
            if s not in sets:
                continue
            f = INP / arm / str(mode) / s / f"{u}.npz"
            if not f.exists():
                continue
            with np.load(f, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            n = len(d["label"])
            d.update(set=np.full(n, s), mode=np.full(n, mode), fold=np.full(n, ft[s][u]))
            parts.append(d)
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def _Y(Hr, ray, label):
    from tools.gaze_eval.a1_ceiling import ray_rotation
    return np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray), label))


def _grp(mode):
    return 1 + np.array([MODES.index(int(m)) for m in mode], int)


def bal_weights(sets, kd, grp, share, native=None):
    """rt3_g1.weights / v8.MixSampler's per-set weights with the set's device share split equally over its scale groups present
    (native given: group 0 keeps that fraction, the re-rendered groups share the rest); with one group it is the recipe's
    weighting exactly."""
    w = np.zeros(len(sets))
    for s in np.unique(sets):
        mf, md = (sets == s) & (kd == 0), (sets == s) & (kd == 1)
        base = np.sqrt(max(mf.sum(), 1))
        dev_total = (share if mf.any() else 1.0) * base
        if mf.any():
            w[mf] = ((1 - share) if md.any() else 1.0) * base / mf.sum()
        if md.any():
            gs = np.unique(grp[md])
            for q in gs:
                mq = md & (grp == q)
                if native is None or len(gs) == 1 or 0 not in gs:
                    w[mq] = dev_total / len(gs) / mq.sum()
                else:
                    w[mq] = dev_total * (native if q == 0 else (1 - native) / (len(gs) - 1)) / mq.sum()
    return w / w.sum()


def _all_folds(d):
    from tools.gaze_eval.arms.run import folds
    fl = folds(d)
    for s in ("lbw", "columbia"):
        fl[f"lodo_{s}"] = (d["set"] != s, d["set"] == s)
    return fl


def _net(sd_):
    from tools.gaze_eval.arms import rt3_g2 as R2
    m = R2.Gate(73, 32, len(R2.CENTERS))
    m.load_state_dict(sd_["state"])
    m.eval()
    return (m, sd_["mu"], sd_["sd"])


def _bins(nets, fk, X, V, Hr, ray):
    from tools.gaze_eval import g5_devpath as GD
    return GD.bins_predict(nets, "bins_gate", fk, X, V, Hr, ray)


# ------------------------------------------------------------------------------------------------ bins_gate fits
def bins(line, measure=False, log=print):
    import torch
    from tools.gaze_eval.arms import rt3_g1 as G1
    from tools.gaze_eval.arms import rt3_g2 as G2
    from tools.gaze_eval.arms import rt3_g5export as EX
    from tools.gaze_eval.arms import rt3_glance as GL
    torch.set_num_threads(int(os.environ.get("RT3_THREADS", "5")))
    dev = "cpu" if measure or not torch.cuda.is_available() else "cuda"
    _, t, n, nd, Xe, Xb = GL.setup("r192")
    del Xe
    V = t["vis_fit"].astype(np.float64)
    Y = _Y(t["Hr_fit"], t["ray_used"], t["label"])
    d = dict(set=t["set"].astype(str), kind=t["kind"].astype(int), fold=t["fold"].astype(int), camera=t["camera"].astype(str),
             grp=np.zeros(n, int))
    X = Xb
    if line in AUG:
        A = [load_inp(arm) for arm in ARMS2]
        Xa = np.concatenate([a["X"] for a in A])
        Va = np.concatenate([a["V"] for a in A])
        Ya = np.concatenate([_Y(a["Hr"], a["rayb"], a["label"].astype(np.float64)) for a in A])
        X, V, Y = np.concatenate([Xb, Xa]), np.concatenate([V, Va]), np.concatenate([Y, Ya])
        add = dict(set=np.concatenate([a["set"] for a in A]), kind=np.ones(len(Xa), int), fold=np.concatenate([a["fold"] for a in A]),
                   camera=np.concatenate([a["camera"] for a in A]), grp=np.concatenate([_grp(a["mode"]) for a in A]))
        d = {k: np.concatenate([d[k], add[k]]) for k in d}
        log(f"aug rows {len(Xa)} (both arms) on {n} table rows", flush=True)
    ok = np.isfinite(X).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Y).all(1)
    fl = _all_folds(d)
    keys = (CV if line in AUG else ()) + LODO + LOCO
    nat = AUG.get(line)
    k_ = X.shape[-1]
    odir = FITS / f"bins_{line}"
    odir.mkdir(parents=True, exist_ok=True)
    native = {}
    for fk in keys:
        fp = odir / f"{fk}.pt"
        trm = fl[fk][0] & ok
        if measure:
            w = bal_weights(d["set"][trm], d["kind"][trm], d["grp"][trm], G1.DEV_SHARE, nat)
            mu, sd = X[trm].reshape(-1, k_).mean(0), X[trm].reshape(-1, k_).std(0) + 1e-9
            G2.train((X[trm] - mu) / sd, Y[trm], w, V[trm], True, steps=200, dev=dev, gate=True)
            log(f"measure {fk} {int(trm.sum())} rows", flush=True)
            return
        if not fp.exists():
            w = bal_weights(d["set"][trm], d["kind"][trm], d["grp"][trm], G1.DEV_SHARE, nat)
            if line == "E1":
                w0 = G1.weights(dict(set=d["set"], kind=d["kind"]), trm)[trm]
                assert np.allclose(w, w0 / w0.sum()), "E1 refit weights differ from the recipe"
            mu, sd = X[trm].reshape(-1, k_).mean(0), X[trm].reshape(-1, k_).std(0) + 1e-9
            t0 = time.time()
            with EX.gpu_lock(dev):
                m = G2.train((X[trm] - mu) / sd, Y[trm], w, V[trm], True, dev=dev, gate=True)
                part = dict(state={a: b.detach().cpu() for a, b in m.state_dict().items()}, mu=mu, sd=sd, rows=int(trm.sum()))
                del m
                if dev == "cuda":
                    torch.cuda.empty_cache()
            tmp = fp.with_name(fp.name + ".tmp")
            torch.save(part, tmp)
            os.replace(tmp, fp)
            log(f"bins {line} {fk}: {int(trm.sum())} rows, {time.time() - t0:.0f} s", flush=True)
        if fk.startswith("cv"):
            te = np.flatnonzero(fl[fk][1][:n] & ok[:n] & (d["kind"][:n] == 1))
            nets = {f"bins_gate|{fk}": _net(torch.load(fp, weights_only=False))}
            native[fk] = (te, _bins(nets, fk, X[te], V[te], t["Hr_fit"][te], t["ray_used"][te]))
    if line in AUG:
        pr = np.full((n, 3), np.nan)
        for te, g in native.values():
            pr[te] = g
        _save(FITS / f"native_bins_{line}.npz", pred=pr, set=t["set"].astype(str), subject=t["subject"].astype(str),
              row_index=t["row_index"].astype(np.int64), kind=t["kind"].astype(int))
    log(f"bins {line} done", flush=True)


# ------------------------------------------------------------------------------------------------ V9_R192 fits
def v9(line, measure=False, log=print):
    import torch
    from tools.gaze_eval.arms import ablate as AB
    from tools.gaze_eval.arms import data as D
    from tools.gaze_eval.arms import models as M
    from tools.gaze_eval.arms import rt3_v9r192 as VR
    from tools.gaze_eval.arms import v8 as V8
    from tools.gaze_eval.arms import v9 as V9
    from tools.gaze_eval.arms.v8 import KEYS
    torch.set_num_threads(int(os.environ.get("RT3_THREADS", "5")))
    p = load_protocol()
    dfl, _ = D.load_pool()
    D.check_pool(dfl, p)
    dv = VR.device_pool_f4(p)
    nf, ndv = len(dfl["F"]), len(dv["F"])
    parts = [{k: np.asarray(dfl[k]) for k in KEYS}, {k: np.asarray(dv[k]) for k in KEYS}]
    grp = [np.zeros(nf + ndv, int)]
    if line in AUG:
        for arm in ARMS2:
            a = load_inp(arm)
            m = a["okv"] & np.isfinite(a["label"]).all(1)
            parts.append(dict(F=a["Fv"][m].astype(np.float32), iod=a["iod9"][m].astype(np.float32), ray=a["ray9"][m].astype(np.float32),
                              H=a["Hv"][m].astype(np.float32), label=a["label"][m].astype(np.float32), subject=a["subject"][m],
                              camera=a["camera"][m], row_index=a["row_index"][m] + AUG_ROW_OFFSET, set=a["set"][m],
                              fold=a["fold"][m]))
            grp.append(_grp(a["mode"][m]))
    dm = {k: np.concatenate([q[k] for q in parts]) for k in KEYS}
    kind = np.concatenate([np.zeros(nf, int), np.ones(len(dm["F"]) - nf, int)])
    grp = np.concatenate(grp)
    log(f"v9 {line}: float {nf}, device {ndv}, aug {len(kind) - nf - ndv}", flush=True)
    AB.set_variant(AB.VARIANTS["V7_V6_lambda_fixed_0.1"])
    pool = M.Pool(dm, "cpu")
    base_cls = V9.NoiseSampler

    class Bal(base_cls):
        def __init__(self, pool_, train_mask, seed, device, kind_, dm_, grp_):
            super().__init__(pool_, train_mask, seed, device, kind_, dm_, grp_)
            idx = self.idx.cpu().numpy()
            w = bal_weights(pool_.d["set"][idx].astype(str), kind_[idx], grp[idx], V8.DEV_SHARE, AUG.get(line))
            self.p = torch.as_tensor(w, device=device, dtype=torch.float32)

    V9.NoiseSampler = Bal
    fl = _all_folds(dm)
    keys = ("lodo_columbia",) if line == "E1" else CV + LODO + LOCO
    if line == "E1":
        with np.load(VR.WOUT, allow_pickle=False) as z:
            assert np.allclose(z["mu"], pool.mu.numpy()) and np.allclose(z["sd"], pool.sd.numpy()), "pool differs from rt3_v9r192"
    out = FITS / f"v9_{line}.npz"
    have = {}
    if out.exists():
        with np.load(out, allow_pickle=False) as z:
            have = {k: z[k] for k in z.files}
    for fk in keys:
        if fk in have and not measure:
            continue
        t0 = time.time()
        W, lam, _ = V9.fit(pool, dm, kind, fl[fk][0])
        log(f"v9 {line} {fk}: lambda {lam}, {int(fl[fk][0].sum())} rows, {time.time() - t0:.0f} s", flush=True)
        if measure:
            return
        have[fk] = W.numpy()
        have["mu"], have["sd"] = pool.mu.numpy(), pool.sd.numpy()
        _save(out, **have)
    if line in AUG:
        pr = np.full((nf + ndv, 3), np.nan)
        for fk in CV:
            te = np.flatnonzero(fl[fk][1][:nf + ndv] & (kind[:nf + ndv] == 1))
            W = torch.as_tensor(have[fk])
            pr[te] = AB.to_cam(AB.g_ray(pool, W, dm["F"][te], dm["H"][te]), dm["ray"][te])
        sl = slice(nf, nf + ndv)
        _save(FITS / f"native_v9_{line}.npz", pred=pr[sl], set=dm["set"][sl].astype(str), subject=dm["subject"][sl].astype(str),
              row_index=dm["row_index"][sl].astype(np.int64))
    log(f"v9 {line} done", flush=True)


# ------------------------------------------------------------------------------------------------ scoring
def _unit(g):
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def combine_w(gv, gb, w):
    """g5_combo.combine's E1 with bins_gate weighted by w (n,) in [0, 1]."""
    okv = np.isfinite(gv).all(1)
    ok = okv & np.isfinite(gb).all(1)
    out = np.full_like(gv, np.nan)
    out[okv] = _unit(gv[okv])
    out[ok] = _unit(_unit(gv[ok]) + w[ok, None] * _unit(gb[ok]))
    return out


def size_ranges(t_set, t_kind, Xb):
    out = {}
    for s in SETS:
        m = (t_set == s) & (t_kind == 1) & np.isfinite(Xb[:, 0, -1])
        out[s] = tuple(np.percentile(Xb[m, 0, -1], [1, 99]))
    return out


def predict(I, scheme, nets, Wz, fits, ranges):
    """{line: (n, 3)} for the rows of I under one scheme (cv / lodo / loco)."""
    from tools.gaze_eval import g5_combo as GC
    from tools.gaze_eval import g5_devpath as GD
    n = len(I["label"])
    if scheme == "cv":
        fk = np.array([f"cv{f}" for f in I["fold"]])
    elif scheme == "lodo":
        fk = np.array([f"lodo_{s}" for s in I["set"]])
    else:
        fk = np.array([f"loco_{c}_{f % 2}" if s == "sjtugaze" else "" for s, c, f in zip(I["set"], I["camera"], I["fold"])])
    lines = {k: np.full((n, 3), np.nan) for k in ("V9", "bins", "bins_nosize", "bins_clamp", "bins_fix90")}
    for a in tuple(AUG) + SYN:
        lines[f"{a}_V9"], lines[f"{a}_bins"] = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    lnS = np.log(FIX_IOD)
    for k in np.unique(fk):
        if not k:
            continue
        iv = np.flatnonzero(I["okv"] & (fk == k))
        ib = np.flatnonzero(I["okb"] & (fk == k))
        wv = Wz if k in Wz else fits["v9_E1"]
        if len(iv) and k in wv:
            lines["V9"][iv] = GD.v9_predict(wv, k, I["Fv"][iv], I["Hv"][iv], I["ray9"][iv])
        for a in tuple(AUG) + SYN:
            if len(iv) and k in fits.get(f"v9_{a}", {}):
                lines[f"{a}_V9"][iv] = GD.v9_predict(fits[f"v9_{a}"], k, I["Fv"][iv], I["Hv"][iv], I["ray9"][iv])
        if not len(ib):
            continue
        for a in tuple(AUG) + SYN:
            if f"bins_gate|{k}" in fits.get(f"bins_{a}", {}):
                lines[f"{a}_bins"][ib] = _bins(fits[f"bins_{a}"], k, I["X"][ib], I["V"][ib], I["Hr"][ib], I["rayb"][ib])
        ne = nets if f"bins_gate|{k}" in nets else fits["bins_E1"]
        if f"bins_gate|{k}" not in ne:
            continue
        _, mu, _ = ne[f"bins_gate|{k}"]
        X = I["X"][ib]
        args = (I["V"][ib], I["Hr"][ib], I["rayb"][ib])
        lines["bins"][ib] = _bins(ne, k, X, *args)
        for nm, val in (("bins_nosize", mu[-1]), ("bins_fix90", lnS)):
            Xk = X.copy()
            Xk[:, :, -1] = val
            lines[nm][ib] = _bins(ne, k, Xk, *args)
        if scheme == "cv":
            Xk = X.copy()
            lo = np.array([ranges[s][0] for s in I["set"][ib]])
            hi = np.array([ranges[s][1] for s in I["set"][ib]])
            Xk[:, :, -1] = np.clip(Xk[:, :, -1], lo[:, None], hi[:, None])
            lines["bins_clamp"][ib] = _bins(ne, k, Xk, *args)
    out = dict(V9=lines["V9"], bins=lines["bins"], E1=GC.combine(lines["V9"], lines["bins"])[0],
               E1_nosize=GC.combine(lines["V9"], lines["bins_nosize"])[0], E1_fix90=GC.combine(lines["V9"], lines["bins_fix90"])[0],
               )
    for a in tuple(AUG) + SYN:
        if not np.isfinite(lines[f"{a}_bins"]).any():
            continue
        out[a], out[f"{a}_V9"], out[f"{a}_bins"] = GC.combine(lines[f"{a}_V9"], lines[f"{a}_bins"])[0], lines[f"{a}_V9"], lines[f"{a}_bins"]
    if scheme == "cv":
        out["E1_clamp"] = GC.combine(lines["V9"], lines["bins_clamp"])[0]
    return out, (lines["V9"], lines["bins"])


def sizew_weight(I, L0, L1):
    iod = np.exp(I["X"][:, 0, -1])
    if L0 is None:
        return np.zeros(len(iod))
    return np.clip((iod - L0) / (L1 - L0), 0.0, 1.0)


def err_rows(g, lab):
    e = np.full(len(lab), np.nan)
    v = np.isfinite(g).all(1)
    e[v] = G.ang_err(_unit(g[v]), _unit(lab[v]))
    return e


def subj_means(e, sub, m):
    out = {}
    for u in np.unique(sub[m]):
        x = e[m & (sub == u)]
        if np.isfinite(x).any():
            out[u] = float(np.nanmean(x))
    return out


def boot(vals, rng, nboot=NBOOT):
    v = np.asarray(list(vals), np.float64)
    if len(v) == 0:
        return dict(mean=None, lo=None, hi=None, n_subjects=0)
    if len(v) == 1:
        return dict(mean=float(v[0]), lo=None, hi=None, n_subjects=1)
    b = rng.choice(v, (nboot, len(v)), replace=True).mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n_subjects=int(len(v)))


def boot_sets(per_set, rng, nboot=NBOOT):
    """Mean over sets of the per-set subject means; bootstrap resamples subjects within each set."""
    sets = [np.asarray(list(v.values()), np.float64) for v in per_set.values() if len(v)]
    if not sets:
        return None
    b = np.mean([rng.choice(v, (nboot, len(v)), replace=True).mean(1) for v in sets], 0)
    return dict(mean=float(np.mean([v.mean() for v in sets])), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                sets=len(sets), per_set={s: float(np.mean(list(v.values()))) for s, v in per_set.items() if len(v)})


PAIRS = ((120, 60), (60, 32), (120, 45), (120, 32), (90, 60), (60, 45), (90, 45))


def set_block(I, P, E, sub, have, s, val, rng):
    lab = I["label"].astype(np.float64)
    ms = have & (I["set"] == s)
    key = np.char.add(np.char.add(sub, "#"), I["row_index"].astype(str))
    isval = np.array([u in val for u in I["subject"].astype(str)])
    R = dict(curve={}, scale_pairs={}, vs_E1={})
    for ln, g in P.items():
        if not np.isfinite(E[ln][ms]).any():
            continue
        R["curve"][ln], R["scale_pairs"][ln] = {}, {}
        for md in MODES:
            mm = ms & (I["mode"] == md) & np.isfinite(E[ln])
            if mm.sum() < 10:
                continue
            mt = AC.metrics(g[mm], lab[mm], sub[mm])
            mt["n_subjects"] = int(len(np.unique(sub[mm])))
            vm = subj_means(E[ln], sub, mm & isval)
            mt["validation_err"] = float(np.mean(list(vm.values()))) if vm else None
            R["curve"][ln][str(md)] = mt
        for a_, b_ in PAIRS:
            ma, mb = ms & (I["mode"] == a_) & np.isfinite(E[ln]), ms & (I["mode"] == b_) & np.isfinite(E[ln])
            both = np.intersect1d(key[ma], key[mb])
            if len(both) < 10:
                continue
            ea = subj_means(E[ln], sub, ma & np.isin(key, both))
            eb = subj_means(E[ln], sub, mb & np.isin(key, both))
            dd = {u: eb[u] - ea[u] for u in ea if u in eb}
            R["scale_pairs"][ln][f"{a_}->{b_}"] = dict(boot(dd.values(), rng), rows=int(len(both)), err_a=float(np.mean(list(ea.values()))),
                                                         err_b=float(np.mean(list(eb.values()))), per_subject=dd)
        if ln == "E1":
            continue
        R["vs_E1"][ln] = {}
        for md in MODES:
            mm = ms & (I["mode"] == md) & np.isfinite(E[ln])
            if mm.sum() < 10:
                continue
            e1, ec = subj_means(E["E1"], sub, mm), subj_means(E[ln], sub, mm)
            dd = {u: ec[u] - e1[u] for u in ec if u in e1}
            R["vs_E1"][ln][str(md)] = dict(boot(dd.values(), rng), per_subject=dd)
    return R


def score(log=print):
    import torch
    from tools.gaze_eval.arms import rt3_glance as GL
    rng = np.random.default_rng(AC.SEED)
    nets, Wz = AC._load_nets()
    fits = {f"bins_{ln}": {f"bins_gate|{f.stem}": _net(torch.load(f, weights_only=False)) for f in sorted((FITS / f"bins_{ln}").glob("*.pt"))}
            for ln in ("E1",) + tuple(AUG) + SYN}
    for ln in ("E1",) + tuple(AUG) + SYN:
        f = FITS / f"v9_{ln if ln not in SYN else 'aug'}.npz"
        fits[f"v9_{ln}"] = dict(np.load(f, allow_pickle=False)) if f.exists() else {}
    _, t, n, nd, Xe, Xb = GL.setup("r192")
    del Xe
    ranges = size_ranges(t["set"].astype(str), t["kind"].astype(int), Xb)
    p = load_protocol()
    val = {s: set(p["sets"][s]["subjects"]["validation"]) for s in SETS}
    res = dict(doc=__doc__, ranges_log_iod={s: list(map(float, r)) for s, r in ranges.items()}, fix_iod=FIX_IOD, arms={})
    for arm in ARMS2:
        I = load_inp(arm)
        lab = I["label"].astype(np.float64)
        sub = np.char.add(np.char.add(I["set"].astype(str), ":"), I["subject"].astype(str))
        valid = I["okv"] & np.isfinite(lab).all(1)
        A = res["arms"][arm] = {}
        for scheme in ("cv", "lodo", "loco"):
            P, (gv, gb) = predict(I, scheme, nets, Wz, fits, ranges)
            if "sizew" not in res:
                tune = valid & ~np.array([u in val[s] for s, u in zip(I["set"], I["subject"].astype(str))])
                grid = []
                for L0, L1 in SIZEW_GRID:
                    e = err_rows(combine_w(gv, gb, sizew_weight(I, L0, L1) if L0 else np.zeros(len(lab))) if L0 else gv, lab)
                    per = []
                    for s in SETS:
                        cur = [np.mean(list(subj_means(e, sub, tune & (I["set"] == s) & (I["mode"] == md)).values()))
                               for md in MODES if (tune & (I["set"] == s) & (I["mode"] == md)).sum() >= 10]
                        per.append(float(np.mean(cur)))
                    grid.append(dict(L0=L0, L1=L1, objective=float(np.mean(per)), per_set=dict(zip(SETS, per))))
                e1 = err_rows(P["E1"], lab)
                per = [float(np.mean([np.mean(list(subj_means(e1, sub, tune & (I["set"] == s) & (I["mode"] == md)).values()))
                                      for md in MODES if (tune & (I["set"] == s) & (I["mode"] == md)).sum() >= 10])) for s in SETS]
                best = min(grid, key=lambda r: r["objective"])
                res["sizew"] = dict(grid=grid, chosen=best, E1_objective=float(np.mean(per)), E1_per_set=dict(zip(SETS, per)),
                                    objective="mean over sets of the mean over IOD 120..32 of the subject-mean error, train_fit "
                                              "subjects (validation excluded), ideal arm, cv scheme; L0 None = the ridge alone")
                log(f"sizew chosen L0 {best['L0']} L1 {best['L1']} objective {best['objective']:.3f} (E1 {np.mean(per):.3f})", flush=True)
            L0, L1 = res["sizew"]["chosen"]["L0"], res["sizew"]["chosen"]["L1"]
            P["E1_sizew"] = combine_w(gv, gb, sizew_weight(I, L0, L1)) if L0 else gv.copy()
            E = {ln: err_rows(g, lab) for ln, g in P.items()}
            have = valid & np.isfinite(E["E1"])
            S = A[scheme] = {s: set_block(I, P, E, sub, have, s, val[s], rng) for s in SETS if (have & (I["set"] == s)).any()}
            S["_rule_c"] = {}
            for ln in P:
                if ln == "E1":
                    continue
                per_set = {}
                for s in SETS:
                    if s not in S or ln not in S[s]["vs_E1"]:
                        continue
                    ps = [S[s]["vs_E1"][ln][m]["per_subject"] for m in ("60", "45") if m in S[s]["vs_E1"][ln]]
                    us = set().union(*[set(q) for q in ps]) if ps else set()
                    per_set[s] = {u: float(np.mean([q[u] for q in ps if u in q])) for u in us}
                S["_rule_c"][ln] = boot_sets(per_set, rng)
            log(f"{arm} {scheme} done", flush=True)
    res["native"] = {a: native_cv(t, Xb, nets, a) for a in tuple(AUG) + SYN}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(AC._clean(res), indent=1))
    os.replace(tmp, OUT)
    log(f"wrote {OUT}", flush=True)


def native_cv(t, Xb, nets, line="aug"):
    """Near-scale CV at protocol scale on the native device rows of the rt3 table: E1 (stored V9_R192 cv predictions + bins_gate
    cv<k>) against aug (both refitted), on the rows valid in both; LBW, MPIIFaceGaze, SJTUgaze (Columbia has no V9 device rows)."""
    from tools.gaze_eval import g5_combo as GC
    from tools.gaze_eval.arms import rt3_v9r192 as VR
    fb, fv = FITS / f"native_bins_{line}.npz", FITS / f"native_v9_{line if line not in SYN else 'aug'}.npz"
    if not (fb.exists() and fv.exists()):
        return None
    zb, zv = dict(np.load(fb, allow_pickle=False)), dict(np.load(fv, allow_pickle=False))
    with np.load(VR.PRED.with_name(VR.PRED.name.format("r192")), allow_pickle=False) as z:
        pe1 = z["V9_R192__cv"].astype(np.float64)
    n = len(t["label"])
    kind = t["kind"].astype(int)
    sets = t["set"].astype(str)
    subj = t["subject"].astype(str)
    sub = np.char.add(np.char.add(sets, ":"), subj)
    pos = {(a, b, int(c)): i for i, (a, b, c) in enumerate(zip(zv["set"], zv["subject"], zv["row_index"]))}
    j = np.array([pos.get((a, b, int(c)), -1) if k == 1 else -1 for a, b, c, k in zip(sets, subj, t["row_index"], kind)])
    gva = np.full((n, 3), np.nan)
    gva[j >= 0] = zv["pred"][j[j >= 0]]
    gbe = np.full((n, 3), np.nan)
    V = t["vis_fit"].astype(np.float64)
    for k in range(10):
        i = np.flatnonzero((t["fold"] == k) & (kind == 1) & np.isfinite(Xb).all((1, 2)) & np.isfinite(V).all(1))
        if len(i):
            gbe[i] = _bins(nets, f"cv{k}", Xb[i], V[i], t["Hr_fit"][i], t["ray_used"][i])
    lab = t["label"].astype(np.float64)
    L = {"E1": GC.combine(pe1, gbe)[0], line: GC.combine(gva, zb["pred"])[0]}
    out = {}
    for s in ("lbw", "mpiifacegaze", "sjtugaze"):
        m = (sets == s) & (kind == 1) & np.isfinite(L["E1"]).all(1) & np.isfinite(L[line]).all(1)
        out[s] = {ln: AC.metrics(g[m], lab[m], sub[m]) for ln, g in L.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("inputs", "bins", "v9", "score"))
    ap.add_argument("--line", choices=("E1",) + tuple(AUG), default="aug")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.stage == "inputs":
        inputs(a.procs, a.measure)
    elif a.stage == "bins":
        bins(a.line, a.measure)
    elif a.stage == "v9":
        v9(a.line, a.measure)
    else:
        score()


if __name__ == "__main__":
    main()
