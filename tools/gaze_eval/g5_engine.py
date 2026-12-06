"""G5 engine harness: the alert engine (product configuration, Python engine, as docs/THRESHOLDS.md) on the recorded replay
streams (build_engine/streams/: LBW tune drives, 100-Driver tune units Cam1-Cam3 day / night) with the gaze channel replaced by a
given gaze model's prediction on the same frames.

Inputs per frame: the record rows behind every stream frame (tools/engine_stream_rows_ref.py, run by the 'rows' stage with the
reference interpreter): the record's float landmarks (h_hyb, 478 points), image size, camera and face matrix. The streams store no
device-path landmarks, so the new models run on the FLOAT landmarks here (float rows carry their float landmarks in both slots, as
in rt3_g2 training): every number from this harness is "host float" unless marked otherwise. The stream's own gaze ("shipped"
here) is the reference runtime's control model on the same float landmarks (tools/engine_streams_ref.py), so it is host float too,
and it is what THRESHOLDS' before / after table measured.

Models ('fit' stage, CPU; weights kept in build_models/gaze/rt3/g5_models.pt):
  bins_both, bins_gate  rt3_g2.run_both's lines (same rows, features, weights, loss, steps, seed), fitted per CV fold that holds an
                        LBW tune driver (folds of data.fold_table; each LBW drive is predicted by the fold model that never saw its
                        driver) and once on every non-sealed training row ('all': 100-Driver drivers are in no training set);
  *_gc                  the same model with eye-in-head pitch (and yaw) divided by the pitch (yaw) gain of its own unseen-camera /
                        unseen-set predictions (preds_g2_both.npz: SJTUgaze LOCO device rows and every LODO row, non-sealed,
                        within-subject slope, score.pitch_gain_r); unbiased per axis instead of shrunk;
  V9                    the ridge V9 (W_ridge_v9.npz) on the float tokens and matrix head: LBW drives by their CV fold, 100-Driver
                        by fold cv0 (no all-row V9 fit is stored; cv0 never saw a 100-Driver driver either);
  shipped               the stream's gaze as recorded (no swap).

Down boundary: decision.gain[3] x decision.true_deg[3] (30) = the model-degree boundary below the learned centre (13.62 today);
swept by setting gain[3] = b / 30. Also moves the look-down closure and the unreadable-eye fallback (same boundary).

Stages:
  rows     record rows behind the stream frames -> build_engine/g5/rows_<stream>.npz (reference interpreter)
  feats    features of the stream face frames (float landmarks) -> build_engine/g5/feats_<stream>.npz
  fit      fold + all-row fits of bins_both / bins_gate, gains for *_gc
  predict  per-frame gaze of every model -> build_engine/g5/gaze_<model>.npz
  noise    device-path noise added to the bins predictions (derived) -> gaze_<model>_dn.npz
  noise_g  Gaussian device noise for every model alike (derived) -> gaze_<model>_dg.npz
  replay   engine runs, model x boundary grid [--models a,b] [--bounds 10,13.62] [--sub 2] -> build_engine/g5/replay_*.json
  table    the per-camera table -> tools/models/gaze/results/rt3/g5_engine.json

  .venv/bin/python -B -m tools.gaze_eval.g5_engine <stage>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[2]
G5 = WT / "build_engine" / "g5"
MODELS_PT = WT / "build_models/gaze/rt3/g5_models.pt"
OUT = WT / "tools/models/gaze/results/rt3/g5_engine.json"
REF_ROOT = Path(os.environ.get("DMS_REF_ROOT", str(Path.home() / "DevelopmentWSL2" / "gaze-deploy")))
STEMS = [f"{t}_{c}" for t in ("Day", "Night") for c in ("Cam1", "Cam2", "Cam3")]
STREAM_NAMES = ["lbw_tune"] + [f"d100_tune_{s}" for s in STEMS]
LINES = ("bins_both", "bins_gate")
BOUNDS = (8.0, 10.0, 12.0, 13.62, 15.0, 17.0, 19.0, 21.0, 24.0)
TEXT = ("Text_Left", "Text_Right")
TODAY = dict(lbw_false_per_h=0.23, drive_safe_per_h=17.4, look_down_share=0.667)   # docs/THRESHOLDS.md 'After (both)'


# ------------------------------------------------------------------------------------------------ rows
def rows():
    G5.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME")}
    env.update(PYTHONPATH=str(REF_ROOT), PYTHONDONTWRITEBYTECODE="1", DMS_REF_ROOT=str(REF_ROOT), OMP_NUM_THREADS="1",
               MPLCONFIGDIR=str(WT / "build_engine/mpl"), XDG_CACHE_HOME=str(WT / "build_engine/cache"))
    cmd = [str(REF_ROOT / ".venv/bin/python"), "-B", str(WT / "tools/engine_stream_rows_ref.py"), "--out", str(G5)]
    return subprocess.call(cmd, cwd=str(WT / "build_engine"), env=env)


def load_rows(name):
    with np.load(G5 / f"rows_{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ fit
def _table():
    """rt3_g2.run_both's training table: X (n, 2, 147), V, Y (eye-in-head targets), ok, t."""
    from tools.gaze_eval import load_protocol
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import rt3_g1 as G1
    from tools.gaze_eval.arms import rt3_g1b as B
    p = load_protocol()
    t = G1.table(G1.load("eyenet"))
    mesh = G1.load("mesh")["device"]
    n, nd = len(t["label"]), int((t["kind"] == 1).sum())
    for s in np.unique(t["set"]):
        assert not set(t["subject"][t["set"] == s].tolist()) & set(p["sets"][s]["subjects"]["sealed"])
    P = np.load(B.PREP, allow_pickle=False)
    px_d = P["lm_dev"][:, [33, 263], :2].astype(np.float64) * [640.0, 480.0]
    px_f = P["lm_fl"][:, [33, 263], :2].astype(np.float64) * np.stack([P["W_fl"], P["H_fl"]], 1)[:, None]
    size = np.log(np.concatenate([np.linalg.norm(px_d[:, 0] - px_d[:, 1], axis=-1), np.linalg.norm(px_f[:, 0] - px_f[:, 1], axis=-1)]))
    Xe = np.concatenate([t["eng_fit"], t["raw_fit"]], 2).astype(np.float64)
    Xme = Xe.copy()
    Xme[:nd] = np.concatenate([mesh["eng_fit"], mesh["raw_fit"]], 2)
    X = np.concatenate([Xe, Xme, np.repeat(size[:, None, None], 2, 1)], 2)
    V = t["vis_fit"].astype(np.float64)
    Y = np.einsum("nji,nj->ni", t["Hr_fit"], np.einsum("nij,nj->ni", ray_rotation(t["ray_used"]), t["label"]))
    ok = np.isfinite(X).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Y).all(1)
    return X, V, Y, ok, t, n


_FT = {}


def _fit_job(job):
    """One (line, fold) fit in a forked worker (2 torch threads): state, standardisation, LBW check."""
    import torch
    from tools.gaze_eval.arms import rt3_g1 as G1
    from tools.gaze_eval.arms import rt3_g2 as R2
    torch.set_num_threads(2)
    v, fname = job
    X, V, Y, ok, t, n = (_FT[k] for k in ("X", "V", "Y", "ok", "t", "n"))
    tr = np.ones(n, bool) if fname == "all" else t["fold"] != int(fname[2:])
    trm = tr & ok
    w = G1.weights(t, trm)
    Xs = X[trm]             # one private copy, standardised in place (same values as (X[trm] - mu) / sd)
    mu, sd = Xs.reshape(-1, 147).mean(0), Xs.reshape(-1, 147).std(0) + 1e-9
    Xs -= mu
    Xs /= sd
    t0 = time.time()
    m = R2.train(Xs, Y[trm], w[trm], V[trm], True, dev="cpu", gate=v == "bins_gate")
    del Xs
    chk = None
    if fname != "all":      # check: LBW device rows of this fold against rt3_g2's own CV predictions (GPU fit)
        idx = np.flatnonzero(ok & (t["fold"] == int(fname[2:])) & (t["set"] == "lbw") & (t["kind"] == 1))
        e = R2.predict(m, (X[idx] - mu) / sd, V[idx], True, dev="cpu")
        mine = G1.to_cam(e, t["Hr_fit"][idx], t["ray_used"][idx])
        ref = np.load(R2.BOTH_PREDS)[f"pereye_{v}__cv"][idx].astype(np.float64)
        lab = t["label"][idx]
        chk = dict(rows=int(len(idx)), err_cpu=float(np.mean(G1.angerr(mine, lab))), err_rt3_g2=float(np.nanmean(G1.angerr(ref, lab))))
    print(v, fname, f"{time.time() - t0:.0f} s", chk, flush=True)
    return f"{v}|{fname}", dict(state={k: x.cpu() for k, x in m.state_dict().items()}, mu=mu, sd=sd), chk


def fit(procs=5):
    import torch
    from tools.gaze_eval import load_protocol
    from tools.gaze_eval import score as S
    from tools.gaze_eval.arms import data as D
    from tools.gaze_eval.arms import rt3_g2 as R2
    p = load_protocol()
    X, V, Y, ok, t, n = _table()
    _FT.update(X=X, V=V, Y=Y, ok=ok, t=t, n=n)
    ft = D.fold_table(p)
    lbw_folds = sorted({ft["lbw"][s] for s in p["sets"]["lbw"]["subjects"]["train_pool"]})
    jobs = [(v, f) for f in [f"cv{k}" for k in lbw_folds] + ["all"] for v in LINES]
    with get_context("fork").Pool(procs) as pool:
        res = pool.map(_fit_job, jobs, chunksize=1)
    store = dict(lbw_fold_of=ft["lbw"], models={k: m for k, m, _ in res}, check={k: c for k, _, c in res if c})
    # gains of the rt3_g2 unseen-camera / unseen-set predictions (SJTUgaze LOCO device rows + every LODO row), non-sealed
    z = np.load(R2.BOTH_PREDS)
    cm = z["common"]
    sets, kind = t["set"].astype(str), t["kind"]
    store["gains"] = {}
    for v in LINES:
        lo = z[f"pereye_{v}__loco"].astype(np.float64)
        ld = z[f"pereye_{v}__lodo"].astype(np.float64)
        m_lo = cm & (sets == "sjtugaze") & (kind == 1) & np.isfinite(lo).all(1)
        m_ld = cm & np.isin(sets, list(D.LODO_SETS)) & np.isfinite(ld).all(1)
        pred = np.concatenate([lo[m_lo], ld[m_ld]])
        lab = np.concatenate([t["label"][m_lo], t["label"][m_ld]])
        sub = np.concatenate([np.char.add("loco|", t["subject"][m_lo].astype(str)), np.char.add("lodo|" , np.char.add(sets[m_ld], t["subject"][m_ld].astype(str)))])
        store["gains"][v] = dict(pitch=_gain(pred, lab, sub, 1), yaw=_gain(pred, lab, sub, 0), rows=int(len(pred)),
                                 loco_pitch_score_py=S.pitch_gain_r(lo[m_lo], t["label"][m_lo]))
        print(v, "gains", store["gains"][v], flush=True)
    MODELS_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(store, MODELS_PT)


def _yp(g):
    return np.degrees(np.arctan2(g[:, 0], -g[:, 2])), np.degrees(np.arcsin(np.clip(-g[:, 1], -1, 1)))


def _gain(pred, lab, sub, ax):
    """Within-subject slope of the predicted angle on the label angle (camera frame, degrees; each subject's mean removed)."""
    a, b = _yp(pred)[ax].copy(), _yp(lab)[ax].copy()
    for u in np.unique(sub):
        k = sub == u
        a[k] -= a[k].mean()
        b[k] -= b[k].mean()
    return float((a * b).sum() / (b * b).sum())


# ------------------------------------------------------------------------------------------------ features of the stream frames
def _fit_chunk(args):
    from tools.gaze_eval.arms import rt3_feats as F
    lm, W, H, Kfit, ray = args
    return F.fits(lm.astype(np.float64), W, H, Kfit, ray)     # lm arrives as float32 rows; the up-cast is exact


def frame_inputs(r, procs=8, name=None):
    """Features of every face row of one rows_<stream>.npz (float landmarks, both slots), the V9 tokens and head; cached in
    build_engine/g5/feats_<name>.npz when a name is given."""
    cache = G5 / f"feats_{name}.npz" if name else None
    if cache is not None and cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    out = _frame_inputs(r, procs)
    if cache is not None:
        np.savez(cache, **out)
    return out


def feats():
    for name in STREAM_NAMES:
        t0 = time.time()
        frame_inputs(load_rows(name), name=name)
        print(name, f"{time.time() - t0:.0f} s", flush=True)


FEAT_CHUNK = 20000          # rows per F.features call: rows are independent; bounds the float64 (n, 478, 3) temporaries


def _frame_inputs(r, procs=8):
    from tools.gaze_eval.arms import data as D
    from tools.gaze_eval.arms import rt3_feats as F
    lm = r["lm"]            # stored float32; up-cast to float64 per chunk only (exact, same values as a whole-array up-cast)
    W, H, K = r["w"].astype(np.float64), r["h"].astype(np.float64), r["K"].astype(np.float64)
    WH = np.stack([W, H], 1)[:, None]
    px2 = lm[:, [33, 263], :2].astype(np.float64) * WH                  # pixel eye corners 33, 263
    ray = D.ray_from_px(0.5 * (px2[:, 0] + px2[:, 1]), K)
    Kfit = K - np.array([0, 0, 0.5, 0.5])
    n = len(lm)
    cut = np.linspace(0, n, max(procs * 8, 1) + 1).astype(int)
    jobs = [(lm[a:b], W[a:b], H[a:b], Kfit[a:b], ray[a:b]) for a, b in zip(cut[:-1], cut[1:]) if b > a]
    with get_context("fork").Pool(procs) as pool:
        Rfit = np.concatenate(pool.map(_fit_chunk, jobs))
    del jobs
    good = np.isfinite(Rfit).all((1, 2)) & np.isfinite(lm).all((1, 2))
    eng = np.full((n, 2, 15), np.nan)
    raw = np.full((n, 2, 58), np.nan)
    vis = np.full((n, 2), np.nan)
    Hr = np.full((n, 3, 3), np.nan)
    gi = np.flatnonzero(good)
    for a in range(0, len(gi), FEAT_CHUNK):
        i = gi[a:a + FEAT_CHUNK]
        e, rw, v, g = F.features(lm[i].astype(np.float64), W[i], H[i], K[i], ray[i], Rfit[i])
        eng[i], raw[i], vis[i], Hr[i] = e, rw, v, g["Hr"]
        del e, rw, v, g
    size = np.log(np.linalg.norm(px2[:, 0] - px2[:, 1], axis=-1))
    Xe = np.concatenate([eng, raw], 2)
    del eng, raw
    X = np.concatenate([Xe, Xe, np.repeat(size[:, None, None], 2, 1)], 2)
    del Xe
    Fv, iod = D.face_coords(lm[:, D.TOK, :2].astype(np.float64) * WH)   # the 98 token pixels (face_coords takes 478 or 98)
    Hv = D.head_ray_from_matrix(r["matrix"].astype(np.float64)).reshape(-1, 9)
    return dict(X=X, V=vis, Hr=Hr, ray=ray, Fv=Fv, Hv=Hv, iod=iod)


def predict():
    import torch
    from tools.gaze_eval.arms import ablate as AB
    from tools.gaze_eval.arms import data as D
    from tools.gaze_eval.arms import models as M
    from tools.gaze_eval.arms import rt3_g1 as G1
    from tools.gaze_eval.arms import rt3_g2 as R2
    from dms import streams as S
    torch.set_num_threads(8)
    store = torch.load(MODELS_PT, weights_only=False)
    nets = {}
    for key, sd_ in store["models"].items():
        v = key.split("|")[0]
        m = R2.Gate(73, 32, len(R2.CENTERS)) if v == "bins_gate" else R2.EyeNet(147, 32, len(R2.CENTERS))
        m.load_state_dict(sd_["state"])
        m.eval()
        nets[key] = (m, sd_["mu"], sd_["sd"])
    d, _ = D.load_pool()
    pool = M.Pool(d, "cpu")
    Wz = np.load(WT / "build_models/gaze/arms/W_ridge_v9.npz")
    pool.mu, pool.sd = torch.as_tensor(Wz["mu"]), torch.as_tensor(Wz["sd"])
    fold_of = store["lbw_fold_of"]
    names = ["V9"] + list(LINES) + [f"{v}_gc" for v in LINES]
    out = {k: {} for k in names}
    diag = {}
    for name in STREAM_NAMES:
        r = load_rows(name)
        st = S.load(S.STREAMS / f"{name}.npz")
        nf = len(st["t"])
        assert len(r["row"]) == nf, name
        fi = np.flatnonzero(r["face_pos"] >= 0)
        fp = r["face_pos"][fi]
        t0 = time.time()
        inp = frame_inputs(r, name=name)
        if name == "lbw_tune":
            fkey = np.array([f"cv{fold_of[str(s)]}" for s in r["subject"]])
        else:
            fkey = np.full(len(fp), "all")
        res = {k: np.full((len(r["lm"]), 3), np.nan) for k in names}
        for fk in np.unique(fkey):
            j = np.flatnonzero(fkey == fk)
            ok = j[np.isfinite(inp["X"][j]).all((1, 2)) & np.isfinite(inp["V"][j]).all(1)]
            for v in LINES:
                m, mu, sd = nets[f"{v}|{fk}"]
                e = R2.predict(m, (inp["X"][ok] - mu) / sd, inp["V"][ok], True, dev="cpu")
                res[v][ok] = G1.to_cam(e, inp["Hr"][ok], inp["ray"][ok])
                gy, gp = store["gains"][v]["yaw"], store["gains"][v]["pitch"]
                yw, pt = _yp(e)
                yw, pt = np.radians(yw / gy), np.radians(np.clip(pt / gp, -89, 89))
                e2 = np.stack([np.cos(pt) * np.sin(yw), -np.sin(pt), -np.cos(pt) * np.cos(yw)], -1)
                res[f"{v}_gc"][ok] = G1.to_cam(e2, inp["Hr"][ok], inp["ray"][ok])
            wk = fk if fk != "all" else "cv0"
            okv = j[np.isfinite(inp["Fv"][j]).all((1, 2)) & np.isfinite(inp["Hv"][j]).all(1) & (inp["iod"][j] > 1)]
            Wf = torch.as_tensor(Wz[wk])
            res["V9"][okv] = AB.to_cam(AB.g_ray(pool, Wf, inp["Fv"][okv], inp["Hv"][okv]), inp["ray"][okv])
        # alignment check: the stream's face frames, its ray against the ray from the record landmarks
        k1 = st["kind"][fi] == 1
        sr = st["ray"][fi][k1]
        mr = inp["ray"][fp][k1]
        ang = np.degrees(np.arccos(np.clip((sr * mr).sum(1), -1, 1)))
        shipped_ok = np.isfinite(st["gaze"][fi]).all(1)
        diag[name] = dict(frames=int(nf), face_rows=int(len(fp)), stream_face_frames=int(k1.sum()),
                          ray_vs_stream_deg_median=float(np.nanmedian(ang)), ray_vs_stream_deg_p99=float(np.nanpercentile(ang, 99)),
                          shipped_valid=float(shipped_ok.mean()), seconds=round(time.time() - t0, 1))
        for k in names:
            g = np.full((nf, 3), np.nan)
            g[fi] = res[k][fp]
            g[st["kind"] != 1] = np.nan
            out[k][name] = g
            diag[name][f"{k}_valid"] = float(np.isfinite(g[fi]).all(1).mean())
            # agreement with the stream's own gaze on frames where both exist (degrees)
            both = np.isfinite(g).all(1) & np.isfinite(st["gaze"]).all(1)
            if both.any():
                a1, b1 = _yp(g[both]), _yp(st["gaze"][both])
                diag[name][f"{k}_minus_shipped_pitch_median"] = float(np.median(a1[1] - b1[1]))
        print(name, json.dumps(diag[name]), flush=True)
    for k in names:
        np.savez_compressed(G5 / f"gaze_{k}.npz", **out[k])
    (G5 / "predict_diag.json").write_text(json.dumps(dict(diag=diag, gains=store["gains"], check=store["check"]), indent=1))


# ------------------------------------------------------------------------------------------------ device noise
def _nets(store):
    from tools.gaze_eval.arms import rt3_g2 as R2
    nets = {}
    for key, sd_ in store["models"].items():
        v = key.split("|")[0]
        m = R2.Gate(73, 32, len(R2.CENTERS)) if v == "bins_gate" else R2.EyeNet(147, 32, len(R2.CENTERS))
        m.load_state_dict(sd_["state"])
        m.eval()
        nets[key] = (m, sd_["mu"], sd_["sd"])
    return nets


def _gc(e, store, v):
    yw, pt = _yp(e)
    yw, pt = np.radians(yw / store["gains"][v]["yaw"]), np.radians(np.clip(pt / store["gains"][v]["pitch"], -89, 89))
    return np.stack([np.cos(pt) * np.sin(yw), -np.sin(pt), -np.cos(pt) * np.cos(yw)], -1)


def noise(seed=20261205):
    """Device-path landmark noise added to the host-float stream predictions ("derived"): per model, the difference
    device-path prediction minus float prediction on the SAME device frames (rt3 feats: device rows = eye-net + mesh points of the
    host device-path front end; pair rows = the float landmarks mapped into the same device frame, both slots), yaw and pitch in
    the camera frame, each subject's mean difference removed (a constant offset is absorbed by the learned centre); the 'all'
    fold model. Each stream face frame gets one independent draw (resampled rows, seeded): iid in time, which the real device
    noise is not (tracker smoothing correlates it); bins lines only (V9 / shipped have no paired float features here)."""
    import torch
    from tools.gaze_eval.arms import rt3_g1 as G1
    from tools.gaze_eval.arms import rt3_g2 as R2
    store = torch.load(MODELS_PT, weights_only=False)
    nets = _nets(store)
    X, V, Y, ok, t, n = _table()
    z = np.load(G1.FEATS, allow_pickle=False)
    nd = int((t["kind"] == 1).sum())
    Xp_e = np.concatenate([z["pair__eng_fit"], z["pair__raw_fit"]], 2).astype(np.float64)
    Xp = np.concatenate([Xp_e, Xp_e, X[:nd, :, -1:]], 2)              # size: the device frame's corner distance
    Vp, Hp, rp = z["pair__vis_fit"].astype(np.float64), z["pair__Hr_fit"], z["pair__ray_used"]
    m_ok = ok[:nd] & np.isfinite(Xp).all((1, 2)) & np.isfinite(Vp).all(1) & np.isfinite(Hp).all((1, 2)) & np.isfinite(rp).all(1)
    idx = np.flatnonzero(m_ok)
    sub = np.char.add(t["set"][:nd].astype(str), t["subject"][:nd].astype(str))[idx]
    rng = np.random.default_rng(seed)
    info = {}
    for v in LINES:
        m, mu, sd = nets[f"{v}|all"]
        ed = R2.predict(m, (X[idx] - mu) / sd, V[idx], True, dev="cpu")
        ep = R2.predict(m, (Xp[idx] - mu) / sd, Vp[idx], True, dev="cpu")
        for name, a, b in ((v, ed, ep), (f"{v}_gc", _gc(ed, store, v), _gc(ep, store, v))):
            gd = G1.to_cam(a, t["Hr_fit"][idx], t["ray_used"][idx])
            gp = G1.to_cam(b, Hp[idx], rp[idx])
            dy, dp = _yp(gd)[0] - _yp(gp)[0], _yp(gd)[1] - _yp(gp)[1]
            for u in np.unique(sub):
                k = sub == u
                dy[k] -= dy[k].mean()
                dp[k] -= dp[k].mean()
            good = np.isfinite(dy) & np.isfinite(dp)
            dy, dp = dy[good], dp[good]
            info[name] = dict(rows=int(good.sum()), yaw_sd=float(dy.std()), pitch_sd=float(dp.std()),
                              pitch_p05_p95=[float(np.percentile(dp, 5)), float(np.percentile(dp, 95))])
            src = np.load(G5 / f"gaze_{name}.npz")
            out = {}
            for k_ in src.files:
                g = src[k_].astype(np.float64)
                f = np.isfinite(g).all(1)
                j = rng.integers(0, len(dy), int(f.sum()))
                yw, pt = _yp(g[f])
                yw, pt = np.radians(yw + dy[j]), np.radians(np.clip(pt + dp[j], -89, 89))
                g[f] = np.stack([np.cos(pt) * np.sin(yw), -np.sin(pt), -np.cos(pt) * np.cos(yw)], -1)
                out[k_] = g
            np.savez_compressed(G5 / f"gaze_{name}_dn.npz", **out)
            print(name, info[name], flush=True)
    (G5 / "noise_diag.json").write_text(json.dumps(dict(doc=noise.__doc__, models=info), indent=1))


def noise_g(seed=20261206):
    """Gaussian device noise for every model alike ("derived"): per device set (LBW, MPIIFaceGaze, SJTUgaze, Columbia) the
    within-subject SD of the CV residual (prediction minus label, yaw and pitch, camera frame, each subject's mean removed) on the
    host device-path rows and on the host float rows of the same set (preds_g2_both.npz 'cv'); extra noise SD =
    sqrt(max(0, SD_device^2 - SD_float^2)), averaged over the sets weighted by device rows. Added iid per stream face frame to the
    model's host-float stream gaze (shipped: the stream's own gaze; the stream model is the float control model, its device
    counterpart the quantised shipped pipeline)."""
    from dms import streams as S
    from tools.gaze_eval.arms import rt3_g2 as R2
    _, _, _, ok, t, n = _table()
    z = np.load(R2.BOTH_PREDS)
    sets, kind, sub = t["set"].astype(str), t["kind"], t["subject"].astype(str)
    lab = t["label"]
    rng = np.random.default_rng(seed)
    info = {}
    for name, key in (("shipped", "shipped"), ("V9", "V9"), ("bins_both", "pereye_bins_both"), ("bins_gate", "pereye_bins_gate")):
        P = z[f"{key}__cv"].astype(np.float64)
        per, wsum, acc = {}, 0.0, np.zeros(2)
        for s in ("lbw", "mpiifacegaze", "sjtugaze", "columbia"):
            sd = {}
            for kd in (1, 0):
                m = (sets == s) & (kind == kd) & z["common"] & np.isfinite(P).all(1)
                if m.sum() < 100:
                    break
                r = np.stack([_yp(P[m])[0] - _yp(lab[m])[0], _yp(P[m])[1] - _yp(lab[m])[1]], 1)
                for u in np.unique(sub[m]):
                    k = sub[m] == u
                    r[k] -= r[k].mean(0)
                sd[kd] = r.std(0)
            if len(sd) < 2:
                continue
            extra = np.sqrt(np.maximum(0.0, sd[1] ** 2 - sd[0] ** 2))
            nd = int(((sets == s) & (kind == 1) & z["common"]).sum())
            per[s] = dict(device_sd=sd[1].round(2).tolist(), float_sd=sd[0].round(2).tolist(), extra_sd=extra.round(2).tolist(), rows=nd)
            acc += nd * extra
            wsum += nd
        ex = acc / wsum
        info[name] = dict(extra_sd_yaw=float(ex[0]), extra_sd_pitch=float(ex[1]), per_set=per)
        src = {k: S.load(S.STREAMS / f"{k}.npz")["gaze"] for k in STREAM_NAMES} if name == "shipped" else dict(np.load(G5 / f"gaze_{name}.npz"))
        out = {}
        for k_ in STREAM_NAMES:
            g = src[k_].astype(np.float64).copy()
            f = np.isfinite(g).all(1)
            yw, pt = _yp(g[f])
            yw = np.radians(yw + rng.normal(0, ex[0], f.sum()))
            pt = np.radians(np.clip(pt + rng.normal(0, ex[1], f.sum()), -89, 89))
            g[f] = np.stack([np.cos(pt) * np.sin(yw), -np.sin(pt), -np.cos(pt) * np.cos(yw)], -1)
            out[k_] = g
        np.savez_compressed(G5 / f"gaze_{name}_dg.npz", **out)
        print(name, json.dumps(info[name]), flush=True)
    (G5 / "noise_g_diag.json").write_text(json.dumps(dict(doc=noise_g.__doc__, models=info), indent=1))


# ------------------------------------------------------------------------------------------------ replay
def _subsample(d, k):
    """Keep every k-th observed frame of each stream segment (others become 'no observation'): a lower frame rate."""
    d = dict(d)
    kind = d["kind"].copy()
    obs = np.flatnonzero(kind >= 0)
    seg_key = d["stream"].astype(np.int64) * 1000 + d["seg"]
    j = np.zeros(len(obs), np.int64)
    for u in np.unique(seg_key[obs]):
        m = seg_key[obs] == u
        j[m] = np.arange(m.sum())
    kind[obs[j % k != 0]] = -1
    d["kind"] = kind
    return d


def replay_one(model, bound, workers=8, sub=1):
    """model 'X+m': gaze of X with the left / right / up boundaries matched to a gain-corrected model (decision.gain[0:3] divided
    by the model's yaw / pitch gain), so they sit at the same true degrees as for the uncorrected model."""
    from dms import config as C
    from tools import engine_replay as ER
    match = model.endswith("+m")
    model = model[:-2] if match else model
    gz = None if model == "shipped" else np.load(G5 / f"gaze_{model}.npz")
    real_load = ER.S.load

    def load(p):
        d = real_load(p)
        if gz is not None:
            d["gaze"] = gz[Path(p).stem].astype(np.float64)
        return _subsample(d, sub) if sub > 1 else d

    ER.S.load = load
    try:
        cfg = C.load()
        g = list(cfg["decision"]["gain"])
        g[3] = bound / cfg["decision"]["true_deg"][3]
        if match:
            import torch
            gm = torch.load(MODELS_PT, weights_only=False)["gains"][model.split("_gc")[0]]
            g[0], g[1], g[2] = g[0] / gm["yaw"], g[1] / gm["yaw"], g[2] / gm["pitch"]
        cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
        res = ER.replay(cfg, math.nan, workers)
    finally:
        ER.S.load = real_load
    return summarize(res, sub)


def summarize(res, sub=1):
    lb = res["lbw"]["pooled"]
    out = dict(lbw=dict(false_per_h=lb["false_warnings_per_h"], false=lb["false_warnings"], warnings=lb["warnings"],
                        hours=lb["hours_calibrated"], recall_ge2s=lb["long_glance_recall_ge2s"], recall_ge3s=lb["long_glance_recall_ge3s"]))
    cols = res["d100"]["clip_table_columns"]
    clips = [dict(zip(cols, r)) for r in res["d100"]["clip_table"]]
    cells = {}
    for stem in STEMS + ["all"]:
        cs = [c for c in clips if stem == "all" or c["stem"] == stem]
        ds = [c for c in cs if c["cls"] == "Drive_Safe_heldout"]
        sec = sum(c["seconds"] for c in ds)
        cell = dict(drive_safe_clips=len(ds), drive_safe_h=sec / 3600,
                    drive_safe_per_h=sum(c["warnings"] for c in ds) / (sec / 3600) if sec else None)
        for cl in ("Look_Down",) + TEXT:
            x = [c for c in cs if c["cls"] == cl]
            cell[cl] = dict(clips=len(x), share=float(np.mean([c["warnings"] > 0 for c in x])) if x else None)
        x = [c for c in cs if c["cls"] in TEXT]
        cell["texting"] = dict(clips=len(x), share=float(np.mean([c["warnings"] > 0 for c in x])) if x else None)
        x = [c for c in cs if c["cls"] in ("Look_Left", "Look_Right", "Look_Up", "Look_Down", "Text_Left", "Text_Right", "Operate_Radio",
                                            "Operate_GPS")]
        cell["target8_share"] = float(np.mean([c["warnings"] > 0 for c in x])) if x else None
        cells[stem] = cell
    out["d100"] = cells
    # per-clip warned flags (clip order of the replay: deterministic), for paired comparisons between runs
    out["flags"] = {cl: "".join("1" if c["warnings"] > 0 else "0" for c in clips if c["cls"] == cl)
                    for cl in ("Look_Down",) + TEXT + ("Drive_Safe_heldout",)}
    out["drive_safe_warnings"] = {stem: sum(c["warnings"] for c in clips if c["cls"] == "Drive_Safe_heldout" and (stem == "all" or c["stem"] == stem))
                                  for stem in STEMS + ["all"]}
    out["lbw"]["false_events"] = {k: v["false_events"] for k, v in res["lbw"]["per_drive"].items() if v["false_events"]}
    return out


def replay(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--models", default="shipped,V9," + ",".join(LINES) + "," + ",".join(f"{v}_gc" for v in LINES))
    ap.add_argument("--bounds", default=",".join(str(b) for b in BOUNDS))
    ap.add_argument("--sub", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    path = G5 / f"replay{'_' + a.tag if a.tag else ''}{'_sub' + str(a.sub) if a.sub > 1 else ''}.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    for m in a.models.split(","):
        for b in (float(x) for x in a.bounds.split(",")):
            key = f"{m}|{b:g}"
            if key in allres:
                continue
            t0 = time.time()
            allres[key] = replay_one(m, b, a.workers, a.sub)
            r = allres[key]
            print(key, f"LBW false {r['lbw']['false_per_h']:.2f}/h, DS {r['d100']['all']['drive_safe_per_h']:.1f}/h, "
                  f"Look_Down {r['d100']['all']['Look_Down']['share']:.3f}, texting {r['d100']['all']['texting']['share']:.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            path.write_text(json.dumps(allres, indent=1))


# ------------------------------------------------------------------------------------------------ table
def table():
    allres = json.loads((G5 / "replay.json").read_text())
    sub = json.loads((G5 / "replay_sub2.json").read_text()) if (G5 / "replay_sub2.json").exists() else {}
    diag = json.loads((G5 / "predict_diag.json").read_text())
    noise_diag = json.loads((G5 / "noise_diag.json").read_text()) if (G5 / "noise_diag.json").exists() else {}

    def fits_budget(r):
        return r["lbw"]["false_per_h"] <= TODAY["lbw_false_per_h"] + 1e-9 and r["d100"]["all"]["drive_safe_per_h"] <= TODAY["drive_safe_per_h"] + 1e-9

    def rank(k):
        r = allres[k]["d100"]["all"]
        return (r["Look_Down"]["share"], -r["drive_safe_per_h"], -allres[k]["lbw"]["false_per_h"], r["texting"]["share"])

    host = {k: r for k, r in allres.items() if not k.split("|")[0].endswith(("_dn", "_dg"))}
    elig = sorted((k for k, r in host.items() if fits_budget(r)), key=rank, reverse=True)
    over_lbw = sorted(k for k, r in host.items() if r["lbw"]["false_per_h"] > TODAY["lbw_false_per_h"] + 1e-9)
    noisy = {}
    for k in host:
        m, b = k.split("|")
        for suf in ("_dn", "_dg"):
            kn = f"{m}{suf}|{b}"
            if kn in allres:
                noisy.setdefault(k, {})[suf] = dict(fits_budget=fits_budget(allres[kn]), look_down=allres[kn]["d100"]["all"]["Look_Down"]["share"],
                                                    texting=allres[kn]["d100"]["all"]["texting"]["share"],
                                                    lbw_false_per_h=allres[kn]["lbw"]["false_per_h"],
                                                    drive_safe_per_h=allres[kn]["d100"]["all"]["drive_safe_per_h"])
    fl = json.loads((G5 / "replay_flags.json").read_text()) if (G5 / "replay_flags.json").exists() else {}
    paired = {}
    if "shipped|13.62" in fl:
        ref = fl["shipped|13.62"]["flags"]
        for k, r in fl.items():
            paired[k] = {cl: dict(gained=sum(a == "1" and b == "0" for a, b in zip(r["flags"][cl], ref[cl])),
                                  lost=sum(a == "0" and b == "1" for a, b in zip(r["flags"][cl], ref[cl])), clips=len(ref[cl]))
                         for cl in ref}
            paired[k]["drive_safe_warnings"] = r["drive_safe_warnings"]
            paired[k]["lbw_false_events"] = r["lbw"]["false_events"]
    best_model = {}
    for k in elig:
        best_model.setdefault(k.split("|")[0], k)
    res = dict(what=__doc__.split("\n")[0], label="host float (record float landmarks, h_hyb); '_dn' rows: host float plus resampled "
               "host device-path noise (derived); engine: Python, product configuration, speed unknown; LBW 5 Hz labelled frames on "
               "the 15 Hz index, 100-Driver 7.5 Hz assumed", today=TODAY,
               rule="highest pooled Look_Down warning share with LBW false warnings <= 0.23/h and held-out Drive_Safe warnings <= 17.4/h; "
                    "ties: fewer Drive_Safe warnings, fewer LBW false warnings, higher texting share",
               ranked_eligible=elig, best_bound_per_model=best_model, device_noise_check=noisy, over_lbw_budget=over_lbw,
               paired_vs_today=paired,
               grid=allres, subsampled_half_rate=sub, predict_diag=diag, noise_diag=noise_diag)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    hdr = "model|bound          LBW f/h  DS f/h(all)  LD all  Tx all | " + " | ".join(f"{s}: LD/Tx/DS" for s in STEMS)
    print(hdr)
    for k in sorted(allres, key=lambda x: (x.split("|")[0], float(x.split("|")[1]))):
        r = allres[k]
        a = r["d100"]["all"]
        cells = " | ".join(f"{r['d100'][s]['Look_Down']['share']:.2f}/{r['d100'][s]['texting']['share']:.2f}/{r['d100'][s]['drive_safe_per_h']:.0f}"
                           for s in STEMS)
        print(f"{k:20s} {r['lbw']['false_per_h']:6.2f}  {a['drive_safe_per_h']:8.1f}  {a['Look_Down']['share']:.3f}  {a['texting']['share']:.3f} | {cells}"
              f"{'  *' if k in elig else ''}")
    print("best per model:", best_model)
    print("device-noise checks:", json.dumps(noisy))
    print("paired vs shipped|13.62:", json.dumps(paired))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "rows":
        sys.exit(rows())
    elif st == "noise_g":
        noise_g()
    elif st == "noise":
        noise()
    elif st == "feats":
        feats()
    elif st == "fit":
        fit()
    elif st == "predict":
        predict()
    elif st == "replay":
        replay(sys.argv[1:])
    elif st == "table":
        table()
