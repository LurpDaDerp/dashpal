"""G5 device-path replay (M7.20): candidate gaze heads on the HOST DEVICE-PATH landmarks of devseq's F4 sequence run, written as
gaze channels for the product-engine replay (g5_engine replay). Label: host device-path (landmarks, eye net, head fit inputs from
the F4 host build: R192 parts + E64m, sequence mode with tracking); the engine is the Python product configuration.

Input: build_models/gaze/devseq/seq_f4/<stream>.npz (devseq merge: every planned frame, 'frame' = stream frame index; refused if
its meta is a test run, its classes lack the scored ones or its planned frame count differs from devseq.plan()).

Heads (unseen drivers only: LBW tune drives by the CV fold that never saw the driver, 100-Driver by the all-row fit):
  bins_both, bins_gate  g5_models_r192.pt (Track G: rt3_g2 lines fitted on rt3_glance.setup('r192'); folds cv0-cv5 + 'all').
                        Inputs = rt3_r192's chain on the device landmarks: lm (eye-net merged, 'en') and lm_mesh (R192's own
                        points); ray from R192's outer-corner midpoint with the device lens; rigid fit (relief 0.9) on lm_mesh;
                        rt3_feats.features for both point sets; per eye [en 73 | mesh 73 | log outer-corner px] (147).
  V9_R192               W_ridge_v9r192.npz (cv<fold> for LBW, 'all' for 100-Driver; its own mu / sd): face_coords of the 98 tokens
                        of lm (the firmware's tokens, checked equal to 1e-6) and H = ray_rotation(ray) @ head_R of the FRAME (the F4
                        twin's matrix head and ray, as rt3_v9r192.fh); valid = FF_GAZE and finite.
Frames where the device found no face (or a head has no valid input) get NaN gaze (the engine's unreadable-eye path); stream
frames that are not face frames stay NaN (the stream's kind is kept: this replaces the gaze channel only).

Stages:
  check    the feature / model code against Track G's host chain on LBW device rows of the pool (feats_r192 lm_r / lm_e and the
           pool_k_f4 twin): features vs feats_r192, bins predictions vs preds_glance_r192 (cv), V9_R192 vs preds_glance_r192_V9R192
           (cv); chead ship fits vs the store's 'all' fits on the 100-Driver device frames -> results/rt3/g5_devpath_check.json
  predict  gaze_<head>_dp.npz per stream in build_engine/g5 (then: g5_engine replay --models <head>_dp --tag dp)
  float    the same heads on the host float stream frames -> gaze_<head>_fl.npz (comparison column)
  faceloss sensitivity: device no-face frames as no-face (kind 0) [--pairs] -> g5_devpath.json face_loss_sensitivity
  falseyaw LBW false warnings of --pairs with every head's yaw on the window -> g5_devpath.json lbw_false_warning_yaw
  table    replay_m720dp*.json / replay_m720.json, replay_m720fl*.json / replay_repro_m720.json -> results/rt3/g5_devpath.json and the rule's pick

  .venv/bin/python -B -m tools.gaze_eval.g5_devpath check|predict|float [--procs 6]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tools.gaze_eval import g5_engine as GE

WT = GE.WT
G5 = GE.G5
DEVSEQ = WT / "build_models/gaze/devseq/seq_f4"
STORE = WT / "build_models/gaze/rt3/g5_models_r192.pt"
V9W = WT / "build_models/gaze/rt3/W_ridge_v9r192.npz"
CHEAD = WT / "build_models/gaze/rt3/chead_{}.npz"
CHECK_OUT = WT / "tools/models/gaze/results/rt3/g5_devpath_check.json"
CLASSES = ("Look_Down", "Drive_Safe_heldout", "Text_Left", "Text_Right")
HEADS = ("bins_both", "bins_gate", "V9_R192", "bins_both_ship", "bins_gate_ship", "bins_both_v2ship")
# *_ship: LBW by the same CV-fold models (the ship fit has seen every LBW tune driver), 100-Driver by the C-head ship fit
# (chead_<line>.npz, numpy reference = the firmware arithmetic) instead of the store's all-row refit. bins_both_ship uses the
# old CPU fit chead_bins_both.npz (d3ece5d3: not shipping); bins_both_v2ship the GPU refit chead_bins_both_v2.npz (ships).
SHIP_FILE = {"bins_both_ship": ("bins_both", "chead_bins_both.npz"), "bins_gate_ship": ("bins_gate", "chead_bins_gate.npz"),
             "bins_both_v2ship": ("bins_both", "chead_bins_both_v2.npz")}
CHUNK = 20000
DEV_WH = np.array([640.0, 480.0])


# ------------------------------------------------------------------------------------------------ features (rt3_r192's chain)
def _fit_chunk(args):
    from tools.gaze_eval.arms import rt3_feats as F
    lm, Kc, ray = args
    n = len(lm)
    return F.fits(lm.astype(np.float64), np.full(n, 640.0), np.full(n, 480.0), Kc, ray)


def r192_features(lm_e, lm_r, K, procs=6):
    """rt3_r192.main's features on device landmarks. lm_e (n, 478, 3) eye-net merged, lm_r R192's own points, K (n, 4) the device
    lens as SET_LENS gets it (mpg convention, +0.5). Returns X (n, 2, 147), V (n, 2), Hr (n, 3, 3), ray (n, 3), ok (n,)."""
    from tools.gaze_eval.a1_ceiling import unit
    from tools.gaze_eval.arms import rt3_feats as F
    n = len(lm_r)
    K = np.asarray(K, np.float64)
    ok = np.isfinite(lm_r).all((1, 2)) & np.isfinite(lm_e).all((1, 2)) & np.isfinite(K).all(1)
    mid = 0.5 * (lm_r[:, 33, :2].astype(np.float64) + lm_r[:, 263, :2].astype(np.float64)) * DEV_WH
    ray = np.full((n, 3), np.nan)
    ray[ok] = unit(np.stack([(mid[ok, 0] - K[ok, 2]) / K[ok, 0], (mid[ok, 1] - K[ok, 3]) / K[ok, 1], np.ones(ok.sum())], 1))
    Kc = K - np.array([0, 0, 0.5, 0.5])
    R = np.full((n, 3, 3), np.nan)
    w = np.flatnonzero(ok)
    if len(w):
        cut = np.linspace(0, len(w), max(procs * 8, 1) + 1).astype(int)
        jobs = [(lm_r[w[a:b]], Kc[w[a:b]], ray[w[a:b]]) for a, b in zip(cut[:-1], cut[1:]) if b > a]
        if procs > 1:
            with get_context("fork").Pool(procs) as pool:
                R[w] = np.concatenate(pool.map(_fit_chunk, jobs))
        else:
            R[w] = np.concatenate([_fit_chunk(j) for j in jobs])
        del jobs
    good = ok & np.isfinite(R).all((1, 2))
    W, H = np.full(n, 640.0), np.full(n, 480.0)
    feats = {}
    for tag, lm in (("en", lm_e), ("mesh", lm_r)):
        eng = np.full((n, 2, 15), np.nan)
        raw = np.full((n, 2, 58), np.nan)
        vis = np.full((n, 2), np.nan)
        Hr = np.full((n, 3, 3), np.nan)
        gi = np.flatnonzero(good)
        for a in range(0, len(gi), CHUNK):
            i = gi[a:a + CHUNK]
            e, r_, v, g = F.features(lm[i].astype(np.float64), W[i], H[i], K[i], ray[i], R[i])
            eng[i], raw[i], vis[i], Hr[i] = e, r_, v, g["Hr"]
        feats[tag] = (eng, raw, vis, Hr)
    pd_ = lm_r[:, [33, 263], :2].astype(np.float64) * DEV_WH
    size = np.log(np.linalg.norm(pd_[:, 0] - pd_[:, 1], axis=-1))
    X = np.concatenate([feats["en"][0], feats["en"][1], feats["mesh"][0], feats["mesh"][1], np.repeat(size[:, None, None], 2, 1)], 2)
    V, Hr = feats["en"][2], feats["en"][3]
    ok = good & np.isfinite(X).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Hr).all((1, 2))
    return X, V, Hr, ray, ok, feats


def v9_inputs(lm_e, ray_fw, head_R_fw, flags):
    """V9-R192 inputs on the F4 twin: Fv (n, 98, 2), iod, H (n, 9), ray, valid (rt3_v9r192.fh)."""
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import data as D
    n = len(lm_e)
    ray = np.asarray(ray_fw, np.float64)
    hR = np.asarray(head_R_fw, np.float64).reshape(-1, 3, 3)
    okr = np.isfinite(ray).all(1) & np.isfinite(hR).all((1, 2))
    H = np.full_like(hR, np.nan)
    H[okr] = ray_rotation(ray[okr]) @ hR[okr]
    Fv = np.full((n, 98, 2), np.nan)
    iod = np.full(n, np.nan)
    okl = np.isfinite(lm_e).all((1, 2))
    if okl.any():
        Fv[okl], iod[okl] = D.face_coords(lm_e[okl][:, D.TOK, :2].astype(np.float64) * DEV_WH)
    valid = ((np.asarray(flags).astype(int) & 2) > 0) & np.isfinite(Fv).all((1, 2)) & np.isfinite(H).all((1, 2)) & okr & (iod > 1)
    return Fv, iod, H.reshape(-1, 9), ray, valid


# ------------------------------------------------------------------------------------------------ heads
class _MuSd:
    """The only part of models.Pool that ablate.g_ray uses: inputs() with V9-R192's own mu / sd."""

    def __init__(self, mu, sd):
        import torch
        self.mu, self.sd = torch.as_tensor(mu, dtype=torch.float32), torch.as_tensor(sd, dtype=torch.float32)

    def inputs(self, F, H):
        import torch
        from tools.gaze_eval.arms import data as D
        f = D.features_from_F(F).reshape(len(F), 392)
        return torch.cat([(f - self.mu) / self.sd, H], 1)


def load_heads():
    import torch
    from tools.gaze_eval.arms import rt3_g2 as R2
    store = torch.load(STORE, weights_only=False)
    assert store["front"] == "r192", store["front"]
    nets = {}
    for key, sd_ in store["models"].items():
        v = key.split("|")[0]
        m = R2.Gate(73, 32, len(R2.CENTERS)) if v == "bins_gate" else R2.EyeNet(147, 32, len(R2.CENTERS))
        m.load_state_dict(sd_["state"])
        m.eval()
        nets[key] = (m, sd_["mu"], sd_["sd"])
    with np.load(V9W, allow_pickle=False) as z:
        Wz = {k: z[k] for k in z.files}
    return store, nets, Wz


def bins_predict(nets, line, fk, X, V, Hr, ray):
    from tools.gaze_eval.arms import rt3_g1 as G1
    from tools.gaze_eval.arms import rt3_g2 as R2
    m, mu, sd = nets[f"{line}|{fk}"]
    e = R2.predict(m, (X - mu) / sd, V, True, dev="cpu")
    return G1.to_cam(e, Hr, ray)


def v9_predict(Wz, fk, Fv, H, ray):
    import torch
    from tools.gaze_eval.arms import ablate as AB
    pool = _MuSd(Wz["mu"], Wz["sd"])
    return AB.to_cam(AB.g_ray(pool, torch.as_tensor(Wz[fk]), Fv, H), ray)


def chead_predict(line, X, V, Hr, ray, fname=None):
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import rt3_chead as CH
    path = CHEAD.with_name(fname) if fname else Path(str(CHEAD).format(line))
    with np.load(path, allow_pickle=False) as z:
        ex = {k: z[k] for k in z.files}
    nl = sum(1 for k in ex if k.startswith("W") and k[1:].isdigit())
    e = dict(centers=ex["centers"], W=[ex[f"W{i}"] for i in range(nl)], b=[ex[f"b{i}"] for i in range(nl)])
    if "Wm0" in ex:
        e.update(W_me=[ex[f"Wm{i}"] for i in range(nl)], b_me=[ex[f"bm{i}"] for i in range(nl)], gk=ex["gk"], gb=ex["gb"],
                 n_each=int(ex["n_each"]))
    Rcam = np.einsum("nji,njk->nik", ray_rotation(ray), Hr)
    return CH.reference(e, X.astype(np.float32), V, Rcam.astype(np.float32)).astype(np.float64)


def ang(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def _stats(x):
    x = x[np.isfinite(x)]
    return dict(n=int(len(x)), median=float(np.median(x)) if len(x) else None, p99=float(np.percentile(x, 99)) if len(x) else None,
                max=float(x.max()) if len(x) else None)


# ------------------------------------------------------------------------------------------------ devseq input
def load_devseq(name):
    """The merged devseq result of one stream plus the per-row lens (from the plan) and LBW subject; refuses partial / test files."""
    from tools.gaze_eval import devseq as DS
    p = DEVSEQ / f"{name}.npz"
    if not p.exists():
        raise SystemExit(f"{p}: no merged devseq result (run devseq first; it merges only when every shard is present)")
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        d = {k: z[k] for k in ("frame", "ran", "flags", "lm", "lm_mesh", "ray", "head_R", "eye_ok")}
    seqs = DS.plan(name, tuple(meta["classes"]))
    planned = sum(len(q["frames"]) for q in seqs)
    if meta.get("test") or name.endswith("_test") or not set(CLASSES) <= set(meta["classes"]) or len(d["frame"]) != planned \
            or meta.get("sequences") != len(seqs):
        raise SystemExit(f"{p}: not a complete run (test={meta.get('test')}, classes={meta['classes']}, rows {len(d['frame'])} vs planned "
                         f"{planned}, sequences {meta.get('sequences')} vs {len(seqs)})")
    pos = {int(f): i for i, f in enumerate(d["frame"])}
    lens = np.full((len(d["frame"]), 4), np.nan)
    sid = np.full(len(d["frame"]), -1, np.int64)
    for q in seqs:
        idx = np.fromiter((pos[int(f)] for f in q["frames"]), np.int64, len(q["frames"]))
        lens[idx] = np.asarray(q["lens"][:4], np.float64)
        sid[idx] = q["sid"]
    assert np.isfinite(lens).all()
    d["lens"], d["sid"], d["meta"] = lens, sid, meta
    return d


def lbw_subject_of_sid(name):
    """LBW stream id -> driver (from the rows behind the stream's face frames)."""
    with np.load(G5 / f"rows_{name}.npz", allow_pickle=False) as r:
        fpos, subj = r["face_pos"], r["subject"]
    with np.load(WT / "build_engine/streams" / f"{name}.npz", allow_pickle=False) as st:
        sid = st["stream"]
    out = {}
    f = np.flatnonzero(fpos >= 0)
    for s in np.unique(sid[f]):
        u = np.unique(subj[fpos[f[sid[f] == s]]].astype(str))
        assert len(u) == 1, (s, u)
        out[int(s)] = str(u[0])
    return out


# ------------------------------------------------------------------------------------------------ predict
def predict(procs=6, heads=HEADS):
    store, nets, Wz = load_heads()
    fold_of = store["lbw_fold_of"]
    diag = {}
    for name in GE.STREAM_NAMES:
        t0 = time.time()
        d = load_devseq(name)
        with np.load(WT / "build_engine/streams" / f"{name}.npz", allow_pickle=False) as st:
            kind = st["kind"]
        nf = len(kind)
        face = (d["ran"] == 1) & ((d["flags"].astype(int) & 1) > 0)
        lm_e = np.where(face[:, None, None], d["lm"], np.nan).astype(np.float32)
        lm_r = np.where(face[:, None, None], d["lm_mesh"], np.nan).astype(np.float32)
        X, V, Hr, ray, okb, _ = r192_features(lm_e, lm_r, d["lens"], procs)
        Fv, iod, Hv, ray9, okv = v9_inputs(lm_e, d["ray"], d["head_R"], d["flags"])
        if name == "lbw_tune":
            subj = lbw_subject_of_sid(name)
            fkey = np.array([f"cv{fold_of[subj[int(s)]]}" for s in d["sid"]])
        else:
            fkey = np.full(len(d["frame"]), "all")
        res = {h: np.full((len(d["frame"]), 3), np.nan) for h in HEADS}
        for fk in np.unique(fkey):
            j = fkey == fk
            for line in ("bins_both", "bins_gate"):
                i = np.flatnonzero(j & okb)
                if len(i):
                    res[line][i] = bins_predict(nets, line, fk, X[i], V[i], Hr[i], ray[i])
            i = np.flatnonzero(j & okv)
            if len(i):
                res["V9_R192"][i] = v9_predict(Wz, fk, Fv[i], Hv[i], ray9[i])
            for hs, (line, fn) in SHIP_FILE.items():
                i = np.flatnonzero(j & okb)
                if len(i):
                    res[hs][i] = chead_predict(line, X[i], V[i], Hr[i], ray[i], fn) if fk == "all" else res[line][i]
        k1 = kind[d["frame"]] == 1
        diag[name] = dict(planned=int(len(d["frame"])), stream_face_frames=int(k1.sum()), device_face_on_stream_face=float(face[k1].mean()),
                          seconds=round(time.time() - t0, 1), folds=sorted(set(fkey.tolist())))
        for h in heads:
            g = np.full((nf, 3), np.nan)
            g[d["frame"]] = res[h]
            g[kind != 1] = np.nan
            diag[name][f"{h}_valid_on_stream_face"] = float(np.isfinite(res[h][k1]).all(1).mean())
            out = G5 / f"gaze_{h}_dp.npz"
            prev = {}
            if out.exists():
                with np.load(out, allow_pickle=False) as z:
                    prev = {k: z[k] for k in z.files if k != name}
            prev[name] = g
            tmp = out.with_name(out.stem + ".tmp.npz")
            np.savez_compressed(tmp, **prev)
            os.replace(tmp, out)
        print(name, json.dumps(diag[name]), flush=True)
        del d, X, V, Hr, ray, Fv, Hv, lm_e, lm_r, res
    done = {h: sorted(np.load(G5 / f"gaze_{h}_dp.npz").files) for h in heads}
    for h in heads:
        assert done[h] == sorted(GE.STREAM_NAMES), (h, done[h])
    p = G5 / f"predict_dp_diag{'' if tuple(heads) == HEADS else '_' + '_'.join(heads)}.json"
    p.write_text(json.dumps(dict(diag=diag, label="host device-path (F4 sequence mode)", store=str(STORE), v9=str(V9W)), indent=1))


# ------------------------------------------------------------------------------------------------ host float, same heads
def predict_float(heads=HEADS):
    """The same three heads on the HOST FLOAT stream frames (g5_engine's feats_<stream>.npz: record float landmarks in both slots,
    as the float training rows; V9_R192 on the float tokens and the record matrix head, as g5_engine's V9), same folds ->
    gaze_<head>_fl.npz. The float twin of the device-path pair for the comparison column."""
    store, nets, Wz = load_heads()
    fold_of = store["lbw_fold_of"]
    outs = {h: {} for h in HEADS}
    for name in GE.STREAM_NAMES:
        with np.load(G5 / f"rows_{name}.npz", allow_pickle=False) as r:
            fpos, subj = r["face_pos"], r["subject"].astype(str)
        with np.load(G5 / f"feats_{name}.npz", allow_pickle=False) as z:
            inp = {k: z[k] for k in ("X", "V", "Hr", "ray", "Fv", "Hv", "iod")}
        with np.load(WT / "build_engine/streams" / f"{name}.npz", allow_pickle=False) as st:
            kind = st["kind"]
        n = len(inp["X"])
        fkey = np.array([f"cv{fold_of[s]}" for s in subj]) if name == "lbw_tune" else np.full(n, "all")
        res = {h: np.full((n, 3), np.nan) for h in HEADS}
        okb = np.isfinite(inp["X"]).all((1, 2)) & np.isfinite(inp["V"]).all(1)
        okv = np.isfinite(inp["Fv"]).all((1, 2)) & np.isfinite(inp["Hv"]).all(1) & (inp["iod"] > 1)
        for fk in np.unique(fkey):
            j = fkey == fk
            for line in ("bins_both", "bins_gate"):
                i = np.flatnonzero(j & okb)
                res[line][i] = bins_predict(nets, line, fk, inp["X"][i], inp["V"][i], inp["Hr"][i], inp["ray"][i])
            i = np.flatnonzero(j & okv)
            res["V9_R192"][i] = v9_predict(Wz, fk, inp["Fv"][i], inp["Hv"][i], inp["ray"][i])
            for hs, (line, fn) in SHIP_FILE.items():
                i = np.flatnonzero(j & okb)
                res[hs][i] = chead_predict(line, inp["X"][i], inp["V"][i], inp["Hr"][i], inp["ray"][i], fn) if fk == "all" \
                    else res[line][i]
        fi = np.flatnonzero(fpos >= 0)
        for h in HEADS:
            g = np.full((len(kind), 3), np.nan)
            g[fi] = res[h][fpos[fi]]
            g[kind != 1] = np.nan
            outs[h][name] = g
        print(name, {h: float(np.isfinite(outs[h][name][kind == 1]).all(1).mean()) for h in HEADS}, flush=True)
        del inp, res
    for h in heads:
        out = G5 / f"gaze_{h}_fl.npz"
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez_compressed(tmp, **outs[h])
        os.replace(tmp, out)


# ------------------------------------------------------------------------------------------------ check
def check(procs=6, n_rows=400):
    """Feature / head code against Track G's host chain on LBW device rows (the same rows, the same fold models)."""
    from tools.gaze_eval.arms import devcache as DC
    from tools.gaze_eval.arms import rt3_g1 as G1
    store, nets, Wz = load_heads()
    fold_of = store["lbw_fold_of"]
    t = G1.table(G1.load("eyenet"))
    nd = int((t["kind"] == 1).sum())
    with np.load(WT / "build_models/gaze/rt3/feats_r192.npz", allow_pickle=False) as z:
        ri, sb = z["row_index"], z["subject"].astype(str)
        sel_all = np.flatnonzero((t["set"][:nd] == "lbw") & z["ok"])
        rng = np.random.default_rng(20261206)
        sel = np.sort(rng.choice(sel_all, n_rows, replace=False))
        lm_r, lm_e = z["lm_r"][sel], z["lm_e"][sel]
        ref = {k: z[k][sel] for k in ("en__eng_fit", "en__raw_fit", "mesh__eng_fit", "mesh__raw_fit", "en__vis_fit", "ray_used", "Rfit")}
    assert (t["subject"][:nd][sel].astype(str) == sb[sel]).all()
    K = np.full((len(sel), 4), np.nan)
    v9in = dict(F=np.full((len(sel), 98, 2), np.nan), H=np.full((len(sel), 9), np.nan), ray=np.full((len(sel), 3), np.nan),
                valid=np.zeros(len(sel), bool))
    F4C = WT / "build_models/gaze/devpath/pool_k_f4/lbw"
    for u in np.unique(sb[sel]):
        k = np.flatnonzero(sb[sel] == u)
        with np.load(DC.path("lbw", u), allow_pickle=False) as c:
            pos = {int(r): j for j, r in enumerate(c["row_index"])}
            lens = c["lens"]
            K[k] = np.stack([lens[pos[int(r)]][:4] for r in ri[sel][k]])
        with np.load(F4C / f"{u}.npz", allow_pickle=False) as c:
            pos = {int(r): j for j, r in enumerate(c["row_index"])}
            jj = np.array([pos.get(int(r), -1) for r in ri[sel][k]])
            m = jj >= 0
            Fv, _, Hv, ray9, okv = v9_inputs(c["lm"][jj[m]], c["ray"][jj[m]], c["head_R"][jj[m]], c["flags"][jj[m]])
            feat = c["feat"].reshape(-1, 98, 4)[jj[m], :, :2]
            v9in["F"][k[m]], v9in["H"][k[m]], v9in["ray"][k[m]], v9in["valid"][k[m]] = Fv, Hv, ray9, okv
            v9in.setdefault("tok_vs_feat", []).append(float(np.nanmax(np.abs(Fv[okv] - feat[okv]))) if okv.any() else 0.0)
    X, V, Hr, ray, ok, feats = r192_features(lm_e, lm_r, K, procs)
    out = dict(rows=int(len(sel)), ok=int(ok.sum()), label="host device-path rows of the pool (LBW, non-sealed)")
    out["features_vs_feats_r192_maxabs"] = {
        "en_eng": float(np.nanmax(np.abs(feats["en"][0] - ref["en__eng_fit"]))), "en_raw": float(np.nanmax(np.abs(feats["en"][1] - ref["en__raw_fit"]))),
        "mesh_eng": float(np.nanmax(np.abs(feats["mesh"][0] - ref["mesh__eng_fit"]))),
        "mesh_raw": float(np.nanmax(np.abs(feats["mesh"][1] - ref["mesh__raw_fit"]))),
        "vis": float(np.nanmax(np.abs(feats["en"][2] - ref["en__vis_fit"]))), "ray": float(np.nanmax(np.abs(ray - ref["ray_used"])))}
    fk = np.array([f"cv{fold_of[u]}" for u in sb[sel]])
    with np.load(WT / "build_models/gaze/rt3/preds_glance_r192.npz", allow_pickle=False) as z:
        gl = {line: z[f"{line}__cv"][:nd][sel] for line in ("bins_both", "bins_gate")}
    with np.load(WT / "build_models/gaze/rt3/preds_glance_r192_V9R192.npz", allow_pickle=False) as z:
        gv = z["V9_R192__cv"][:nd][sel]
    for line in ("bins_both", "bins_gate"):
        g = np.full((len(sel), 3), np.nan)
        for f in np.unique(fk):
            i = np.flatnonzero((fk == f) & ok)
            g[i] = bins_predict(nets, line, f, X[i], V[i], Hr[i], ray[i])
        out[f"{line}_vs_preds_glance_r192_cv_deg"] = _stats(ang(g, gl[line]))
    g = np.full((len(sel), 3), np.nan)
    for f in np.unique(fk):
        i = np.flatnonzero((fk == f) & v9in["valid"])
        g[i] = v9_predict(Wz, f, v9in["F"][i], v9in["H"][i], v9in["ray"][i])
    out["V9_R192_vs_preds_glance_r192_V9R192_cv_deg"] = _stats(ang(g, gv))
    out["V9_tokens_vs_firmware_feat_maxabs"] = float(max(v9in.pop("tok_vs_feat")))
    # chead ship fits vs the store's 'all' fits, on 100-Driver device frames of one stream (when devseq has run)
    try:
        d = load_devseq("d100_tune_Day_Cam1")
        face = (d["ran"] == 1) & ((d["flags"].astype(int) & 1) > 0)
        i = np.flatnonzero(face)[:3000]
        X2, V2, Hr2, ray2, ok2, _ = r192_features(d["lm"][i], d["lm_mesh"][i], d["lens"][i], procs)
        i2 = np.flatnonzero(ok2)
        for line in ("bins_both", "bins_gate"):
            a = bins_predict(nets, line, "all", X2[i2], V2[i2], Hr2[i2], ray2[i2])
            b = chead_predict(line, X2[i2], V2[i2], Hr2[i2], ray2[i2])
            out[f"{line}_chead_ship_vs_store_all_deg_d100_Day_Cam1"] = _stats(ang(a, b))
    except SystemExit as e:
        out["chead_check"] = f"skipped: {e}"
    tmp = CHECK_OUT.with_name(CHECK_OUT.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    os.replace(tmp, CHECK_OUT)
    print(json.dumps(out, indent=1))

# ------------------------------------------------------------------------------------------------ table
TABLE_OUT = WT / "tools/models/gaze/results/rt3/g5_devpath.json"
TODAY_KEY = "shipped|13.62"


def _binom_two_sided(k, n):
    from math import comb
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2 ** n)


def _row(r, today):
    a = r["d100"]["all"]
    ld, tx = a["Look_Down"], a["texting"]
    cams, fails = {}, []
    for stem in GE.STEMS:
        c, t = r["d100"][stem], today["d100"][stem]
        cams[stem] = dict(look_down=c["Look_Down"]["share"], look_down_clips=c["Look_Down"]["clips"], drive_safe_per_h=c["drive_safe_per_h"],
                          texting=c["texting"]["share"])
        if c["Look_Down"]["share"] < t["Look_Down"]["share"] - 1e-9:
            fails.append(f"{stem}: Look_Down {c['Look_Down']['share']:.3f} < today {t['Look_Down']['share']:.3f}")
        if (c["drive_safe_per_h"] or 0) > (t["drive_safe_per_h"] or 0) + 1e-9:
            fails.append(f"{stem}: Drive_Safe {c['drive_safe_per_h']:.1f}/h > today {t['drive_safe_per_h']:.1f}/h")
    return dict(lbw_false_per_h=r["lbw"]["false_per_h"], lbw_false=r["lbw"]["false"], lbw_hours=r["lbw"]["hours"],
                drive_safe_per_h=a["drive_safe_per_h"], drive_safe_warnings=r["drive_safe_warnings"]["all"], drive_safe_h=a["drive_safe_h"],
                look_down_share=ld["share"], look_down_warned=int(round(ld["share"] * ld["clips"])), look_down_clips=ld["clips"],
                texting_caught=int(round(tx["share"] * tx["clips"])), texting_clips=tx["clips"], per_camera=cams, camera_cells_worse_than_today=fails)


def _sha8(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()[:8] if p.exists() else "missing"


def _d100_file(h):
    if h.startswith("V9"):
        return f"W_ridge_v9r192.npz 'all' ({_sha8(V9W)})"
    if h in SHIP_FILE:
        f = CHEAD.with_name(SHIP_FILE[h][1])
        tag = "old CPU fit, not shipping" if h == "bins_both_ship" else "ship C head"
        return f"{tag} {f.name} ({_sha8(f)})"
    return f"store g5_models_r192.pt '{h}|all' ({_sha8(STORE)})"


def table(glance=None):
    dp, fl = {}, {}
    for f in sorted(G5.glob("replay_m720dp*.json")):          # device-path grids (several runs, disjoint keys)
        dp.update(json.loads(f.read_text()))
    for f in [G5 / "replay_m720.json"] + sorted(G5.glob("replay_m720fl*.json")):   # host float grids
        fl.update(json.loads(f.read_text()))
    rep = json.loads((G5 / "replay_repro_m720.json").read_text())
    today = rep[TODAY_KEY]
    ok_repro = abs(today["lbw"]["false_per_h"] - GE.TODAY["lbw_false_per_h"]) < 0.005 and \
        abs(today["d100"]["all"]["drive_safe_per_h"] - GE.TODAY["drive_safe_per_h"]) < 0.05 and \
        abs(today["d100"]["all"]["Look_Down"]["share"] - GE.TODAY["look_down_share"]) < 0.0005
    rows = {}
    for k, r in dp.items():
        m, b = k.split("|")
        h = m[:-3]
        if h.startswith("shipped"):
            continue
        kf = f"{h}_fl|{b}"
        row = dict(head=h, bound=float(b), device_path=_row(r, today), host_float=_row(fl[kf], today) if kf in fl else None,
                   lbw_model=("W_ridge_v9r192.npz cv<fold>" if h.startswith("V9") else "g5_models_r192.pt cv<fold>"),
                   d100_model=_d100_file(h))
        if kf in fl:
            fd, ff = r["flags"]["Look_Down"], fl[kf]["flags"]["Look_Down"]
            row["look_down_device_minus_float"] = dict(
                share=row["device_path"]["look_down_share"] - row["host_float"]["look_down_share"],
                gained=sum(x == "1" and y == "0" for x, y in zip(fd, ff)), lost=sum(x == "0" and y == "1" for x, y in zip(fd, ff)))
            g_, l_ = row["look_down_device_minus_float"]["gained"], row["look_down_device_minus_float"]["lost"]
            row["look_down_device_minus_float"]["sign_test_p_two_sided"] = _binom_two_sided(min(g_, l_), g_ + l_)
        ref = today["flags"]["Look_Down"]
        cur = r["flags"]["Look_Down"]
        assert len(ref) == len(cur)
        g = sum(x == "1" and y == "0" for x, y in zip(cur, ref))
        lo = sum(x == "0" and y == "1" for x, y in zip(cur, ref))
        row["look_down_vs_today"] = dict(gained=g, lost=lo, sign_test_p_two_sided=_binom_two_sided(min(g, lo), g + lo))
        rt, ct = today["flags"]["Text_Left"] + today["flags"]["Text_Right"], r["flags"]["Text_Left"] + r["flags"]["Text_Right"]
        row["texting_vs_today"] = dict(gained=sum(x == "1" and y == "0" for x, y in zip(ct, rt)), lost=sum(x == "0" and y == "1" for x, y in zip(ct, rt)))
        rows[k] = row

    def budget(x):
        return x["lbw_false_per_h"] <= GE.TODAY["lbw_false_per_h"] + 1e-9 and x["drive_safe_per_h"] <= GE.TODAY["drive_safe_per_h"] + 1e-9

    elig = [k for k, r in rows.items() if budget(r["device_path"])]
    glance = glance or {}
    def rank(k):
        r = rows[k]
        d = r["device_path"]
        # (2) Look_Down share, (3) glance detection on unseen data (per head), then within a head: fewer Drive_Safe warnings,
        # fewer LBW false warnings, more texting caught (g5_engine.table's ties)
        return (d["look_down_share"], glance.get(r["head"], 0.0), -d["drive_safe_per_h"], -d["lbw_false_per_h"], d["texting_caught"])
    elig.sort(key=rank, reverse=True)
    top = elig[:1]
    res = dict(what=__doc__.split("\n")[0], label="engine: Python product configuration, speed unknown; gaze channel: host device-path (F4 "
               "sequence mode: R192 + E64m, tracker per sequence, every observed frame) or host float (record float landmarks), same heads "
               "and folds; LBW 5 Hz labelled frames on the 15 Hz index, 100-Driver 7.5 Hz assumed, Cam1-3, unseen drivers only",
               today=dict(key=TODAY_KEY, label="host float (stream gaze)", reproduces_thresholds=ok_repro, row=_row(today, today)),
               rule="(1) LBW false warnings <= 0.23/h and Drive_Safe <= 17.4/h (device path); (2) highest Look_Down share (device path); "
                    "(3) glance detection on unseen data; (4) error; within one head: fewer Drive_Safe, fewer LBW false, more texting",
               glance_tiebreak=glance, eligible_ranked=elig, picked=top, rows=rows)
    tmp = TABLE_OUT.with_name(TABLE_OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, TABLE_OUT)
    print(f"today {TODAY_KEY}: reproduces THRESHOLDS {ok_repro}")
    print("head|bound          dev: LBW/h  DS/h   LD (n/N)        tx n/N  | float: LBW/h DS/h  LD    tx  | LD vs today +/- p | cams worse")
    for k in sorted(rows, key=lambda x: (rows[x]["head"], rows[x]["bound"])):
        r = rows[k]
        d, f = r["device_path"], r["host_float"] or {}
        print(f"{r['head']:9s}@{r['bound']:<5g} {d['lbw_false_per_h']:5.2f} {d['drive_safe_per_h']:5.1f}  {d['look_down_share']:.3f} "
              f"({d['look_down_warned']}/{d['look_down_clips']})  {d['texting_caught']}/{d['texting_clips']} | "
              f"{f.get('lbw_false_per_h', float('nan')):5.2f} {f.get('drive_safe_per_h', float('nan')):5.1f} {f.get('look_down_share', float('nan')):.3f} "
              f"{f.get('texting_caught', -1)} | +{r['look_down_vs_today']['gained']}/-{r['look_down_vs_today']['lost']} "
              f"p={r['look_down_vs_today']['sign_test_p_two_sided']:.3f} | dev-fl LD {r.get('look_down_device_minus_float', {}).get('share', float('nan')):+.3f} | "
              f"{'; '.join(d['camera_cells_worse_than_today']) or '-'}"
              f"{'  *' if k in elig else ''}")
    print("picked:", top)


# ------------------------------------------------------------------------------------------------ sensitivity: device face loss
def _device_noface(name):
    """Stream frames the device ran without finding a face (devseq merged file)."""
    with np.load(DEVSEQ / f"{name}.npz", allow_pickle=False) as z:
        fr, ran, fl = z["frame"], z["ran"], z["flags"]
    return fr[(ran == 1) & ((fl.astype(int) & 1) == 0)]


def replay_faceloss(model, bound, workers=6):
    """g5_engine.replay_one with one change: stream face frames where the device found no face become no-face frames (kind 0),
    as the firmware would report them, instead of face frames with NaN gaze."""
    import math
    from dms import config as Cf
    from tools import engine_replay as ER
    gz = np.load(G5 / f"gaze_{model}.npz")
    nof = {n: _device_noface(n) for n in GE.STREAM_NAMES}
    real_load = ER.S.load
    changed = {}

    def load(pth):
        d = real_load(pth)
        stem = Path(pth).stem
        d["gaze"] = gz[stem].astype(np.float64)
        k = d["kind"].copy()
        m = nof[stem][k[nof[stem]] == 1]
        k[m] = 0
        changed[stem] = int(len(m))
        d["kind"] = k
        return d

    ER.S.load = load
    try:
        cfg = Cf.load()
        g = list(cfg["decision"]["gain"])
        g[3] = bound / cfg["decision"]["true_deg"][3]
        cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
        res = ER.replay(cfg, math.nan, workers)
    finally:
        ER.S.load = real_load
    out = GE.summarize(res)
    out["frames_set_no_face"] = changed
    return out


def faceloss(pairs, workers=6):
    tab = json.loads(TABLE_OUT.read_text())
    today = json.loads((G5 / "replay_repro_m720.json").read_text())[TODAY_KEY]
    sens = tab.get("face_loss_sensitivity", {})
    for key in pairs:
        m, b = key.split("|")
        t0 = time.time()
        r = replay_faceloss(m, float(b), workers)
        row = _row(r, today)
        ref, cur = today["flags"]["Look_Down"], r["flags"]["Look_Down"]
        g_ = sum(x == "1" and y == "0" for x, y in zip(cur, ref))
        l_ = sum(x == "0" and y == "1" for x, y in zip(cur, ref))
        base = tab["rows"][key]["device_path"]
        sens[key] = dict(device_path_face_loss=row, frames_set_no_face=r["frames_set_no_face"], lbw_false_events=r["lbw"]["false_events"],
                         look_down_vs_today=dict(gained=g_, lost=l_, sign_test_p_two_sided=_binom_two_sided(min(g_, l_), g_ + l_)),
                         change_vs_nan_gaze=dict(lbw_false_per_h=row["lbw_false_per_h"] - base["lbw_false_per_h"],
                                                 drive_safe_per_h=row["drive_safe_per_h"] - base["drive_safe_per_h"],
                                                 look_down_share=row["look_down_share"] - base["look_down_share"],
                                                 texting_caught=row["texting_caught"] - base["texting_caught"]))
        print(key, f"face loss: LBW {row['lbw_false_per_h']:.2f}/h DS {row['drive_safe_per_h']:.1f}/h LD {row['look_down_share']:.3f} "
              f"({row['look_down_warned']}/{row['look_down_clips']}) tx {row['texting_caught']}/{row['texting_clips']} ({time.time() - t0:.0f} s)",
              flush=True)
    tab["face_loss_sensitivity"] = sens
    tab["face_loss_note"] = ("sensitivity: stream face frames where the device found no face replayed as no-face frames (kind 0) instead of "
                             "face frames with NaN gaze; everything else as the device-path rows")
    tmp = TABLE_OUT.with_name(TABLE_OUT.name + ".tmp")
    tmp.write_text(json.dumps(tab, indent=1) + "\n")
    os.replace(tmp, TABLE_OUT)


# ------------------------------------------------------------------------------------------------ LBW false warnings, yaw
def lbw_false_yaw(keys):
    """Each LBW false warning of the given device-path pairs: drive, time, type, duration, direction, and the yaw (camera frame,
    deg) of every head over the warning's glance window [t - duration, t], raw and minus that head's drive median (the engine
    learns a centre), device path and host float; label: the frames' labelled deviation (lab_dev, deg)."""
    tab = json.loads(TABLE_OUT.read_text())
    dp = {}
    for f in sorted(G5.glob("replay_m720dp*.json")):
        dp.update(json.loads(f.read_text()))
    with np.load(WT / "build_engine/streams/lbw_tune.npz", allow_pickle=False) as st:
        t, sid, kind, labdev = st["t"], st["stream"], st["kind"], st["lab_dev"]
    chans = {}
    for h in ("V9_R192", "bins_gate_ship", "bins_both_v2ship"):
        for v in ("dp", "fl"):
            with np.load(G5 / f"gaze_{h}_{v}.npz", allow_pickle=False) as z:
                chans[f"{h}_{v}"] = z["lbw_tune"]
    yaw = {k: GE._yp(g)[0] for k, g in chans.items()}
    out = []
    for key in keys:
        for drive, evs in dp[key]["lbw"]["false_events"].items():
            for typ, te, dur, det in evs:
                dm = sid == int(drive)
                w = dm & (t >= te - dur - 1e-6) & (t <= te + 1e-6)
                e = dict(pair=key, drive=int(drive), t=te, type=typ, duration_s=dur, direction=det or "(VATS)", frames=int(w.sum()),
                         lab_dev_max=float(np.nanmax(labdev[w & (kind >= 0)])) if (w & (kind >= 0)).any() else None)
                for k, y in yaw.items():
                    yw = y[w]
                    med = float(np.nanmedian(y[dm])) if np.isfinite(y[dm]).any() else float("nan")
                    e[k] = dict(yaw_median=float(np.nanmedian(yw)) if np.isfinite(yw).any() else None,
                                yaw_minus_drive_median=float(np.nanmedian(yw) - med) if np.isfinite(yw).any() else None,
                                drive_yaw_sd=float(np.nanstd(y[dm])), valid_share=float(np.isfinite(yw).mean()) if len(yw) else None)
                out.append(e)
    tab["lbw_false_warning_yaw"] = out
    tmp = TABLE_OUT.with_name(TABLE_OUT.name + ".tmp")
    tmp.write_text(json.dumps(tab, indent=1) + "\n")
    os.replace(tmp, TABLE_OUT)
    for e in out:
        print(e["pair"], e["drive"], e["t"], e["type"], e["duration_s"], e["direction"], "lab_dev_max", e["lab_dev_max"])
        for k in yaw:
            print("   ", f"{k:20s}", {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in e[k].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("check", "predict", "float", "table", "faceloss", "falseyaw"))
    ap.add_argument("--pairs", default="V9_R192_dp|8,V9_R192_dp|6,bins_gate_ship_dp|10")
    ap.add_argument("--glance", default="", help="head=value,... glance detection on unseen data (tie-break 3)")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--heads", default=",".join(HEADS))
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(2)
    if a.stage == "check":
        check(a.procs)
    elif a.stage == "float":
        predict_float(tuple(a.heads.split(",")))
    elif a.stage == "faceloss":
        faceloss(a.pairs.split(","))
    elif a.stage == "falseyaw":
        lbw_false_yaw(a.pairs.split(","))
    elif a.stage == "table":
        table({kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.glance.split(",") if kv})
    else:
        predict(a.procs, tuple(a.heads.split(",")))


if __name__ == "__main__":
    main()
