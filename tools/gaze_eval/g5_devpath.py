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

  .venv/bin/python -B -m tools.gaze_eval.g5_devpath check|predict|float [--procs 6]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context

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
HEADS = ("bins_both", "bins_gate", "V9_R192")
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


def chead_predict(line, X, V, Hr, ray):
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import rt3_chead as CH
    with np.load(str(CHEAD).format(line), allow_pickle=False) as z:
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
def predict(procs=6):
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
        k1 = kind[d["frame"]] == 1
        diag[name] = dict(planned=int(len(d["frame"])), stream_face_frames=int(k1.sum()), device_face_on_stream_face=float(face[k1].mean()),
                          seconds=round(time.time() - t0, 1), folds=sorted(set(fkey.tolist())))
        for h in HEADS:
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
    done = {h: sorted(np.load(G5 / f"gaze_{h}_dp.npz").files) for h in HEADS}
    for h in HEADS:
        assert done[h] == sorted(GE.STREAM_NAMES), (h, done[h])
    p = G5 / "predict_dp_diag.json"
    p.write_text(json.dumps(dict(diag=diag, label="host device-path (F4 sequence mode)", store=str(STORE), v9=str(V9W)), indent=1))


# ------------------------------------------------------------------------------------------------ host float, same heads
def predict_float():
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
        fi = np.flatnonzero(fpos >= 0)
        for h in HEADS:
            g = np.full((len(kind), 3), np.nan)
            g[fi] = res[h][fpos[fi]]
            g[kind != 1] = np.nan
            outs[h][name] = g
        print(name, {h: float(np.isfinite(outs[h][name][kind == 1]).all(1).mean()) for h in HEADS}, flush=True)
        del inp, res
    for h in HEADS:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("check", "predict", "float"))
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(2)
    if a.stage == "check":
        check(a.procs)
    elif a.stage == "float":
        predict_float()
    else:
        predict(a.procs)


if __name__ == "__main__":
    main()
