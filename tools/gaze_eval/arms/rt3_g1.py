"""Run-through 3, G0 + G1 first table: single-stream gaze models (eye-in-head e from head-frame eye features, g = R e) against
V9 and the shipped model on the same rows. Labels: device rows "host device-path", float rows "host float".

Rows: build_models/gaze/rt3/feats.npz (rt3_feats.py; non-sealed only): device rows of LBW, MPIIFaceGaze, SJTUgaze, Columbia
(V9's device rows) and float rows of all seven training sets (<= 400 per subject). IVGaze is not in yet (G3), so there is no
leave-IVGaze-out fold.
Training mix (as V9): set weight sqrt(float rows of the set in training); in adapter sets 70 % of it on device rows, 30 % on
float rows; MobilePoG, Gaze4HRI, RGBDGaze float only. No landmark-noise augmentation in this first table (V9 has it).
Folds: data.fold_table / run.folds (10 CV folds, 8 SJTUgaze LOCO folds = camera x subject half, 5 LODO sets) plus LBW held
out, all subject-grouped. Inner lambda (ridge): 3 subject groups of the training subjects, scored on device rows.
Arms (target e = Hr^T Rn(ray) g, Hr = Rn(ray) R_cam, R = rigid mesh fit with relief 0.9 unless marked 'mat'):
  ridge_eng       ridge on the 30 engineered features (both eyes) -> e (3), 93 weights
  ridge_eng_mat   the same with R = MediaPipe matrix head (reference line)
  eyeball         physical model, 3 parameters (eyeball centre depth cz and height cy, radius r, in eye widths) fitted per fold
                  by Nelder-Mead on training rows; per-eye directions fused with weights vis^2
  mlp             146 inputs (engineered + raw) -> 64 -> 64 -> 3, cosine loss
  pereye          one shared MLP per eye (73 inputs -> 32 -> 32 -> 3, eye 1 mirrored), fused e = unit(sum vis_k^2 e_k)
References on the same rows: V9 (build_models/gaze/arms/preds_v9.npz, its own folds, same fold rules) and the shipped model
(device cache gaze; float: control_s0 float ONNX). Writes tools/models/gaze/results/rt3/g1_table.json and
build_models/gaze/rt3/preds_g1.npz.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from scipy.optimize import minimize

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import g10_head as H
from tools.gaze_eval.arms.held_out import decompose
from tools.gaze_eval.arms.run import folds

FEATS = D.WT / "build_models/gaze/rt3/feats.npz"
OUT = D.WT / "tools/models/gaze/results/rt3/g1_table.json"
PREDS = D.WT / "build_models/gaze/rt3/preds_g1.npz"
LAMS = 10.0 ** np.arange(-6, 2.5, 1.0)
DEV_SHARE = 0.7
FLOAT_ONLY = ("mobilepog", "gaze4hri", "rgbdgaze")
DEVSETS = ("lbw", "mpiifacegaze", "sjtugaze", "columbia")
SEED = 20261205


EYENET = D.WT / "build_models/gaze/rt3/feats_eyenet.npz"


def load(eyes="mesh"):
    """eyes = 'mesh' (the 256 mesh's eye points) or 'eyenet' (device rows' eye, lid and iris features from rt3_eyenet.py: E64m
    a16w8 points; head fit unchanged). Float rows keep the float landmarks either way. Rows the eye net could not run are dropped
    from both lines (same rows)."""
    z = np.load(FEATS, allow_pickle=False)
    blk = {}
    for k in z.files:
        if "__" in k:
            kind, key = k.split("__", 1)
            blk.setdefault(kind, {})[key] = z[k]
    if EYENET.exists():
        en = np.load(EYENET, allow_pickle=False)
        dv = blk["device"]
        assert (en["row_index"] == dv["row_index"]).all() and (en["subject"] == dv["subject"]).all()
        bad = ~(en["ok"] & np.isfinite(en["device__eng_fit"]).all((1, 2)))
        for key in ("eng_fit", "raw_fit", "vis_fit"):
            if eyes == "eyenet":
                dv[key] = en[f"device__{key}"].copy()
            dv[key][bad] = np.nan
    return blk


def table(blk):
    """Concatenate device + float rows into one training table with kind 1 / 0."""
    dv, fl = blk["device"], blk["float"]
    keys = [k for k in dv if k in fl and k not in ("lm",)]
    t = {k: np.concatenate([dv[k], fl[k]]) for k in keys}
    t["kind"] = np.concatenate([np.ones(len(dv["label"]), int), np.zeros(len(fl["label"]), int)])
    return t


def targets(t, tag):
    Hr = t[f"Hr_{tag}"]
    y = np.einsum("nij,nj->ni", ray_rotation(t["ray"]), t["label"])
    return np.einsum("nji,nj->ni", Hr, y)


def to_cam(e, Hr, ray):
    g = np.einsum("nij,nj->ni", Hr, e)
    return np.einsum("nji,nj->ni", ray_rotation(ray), g)


def weights(t, tr):
    w = np.zeros(len(tr))
    for s in np.unique(t["set"][tr]):
        mf = tr & (t["set"] == s) & (t["kind"] == 0)
        md = tr & (t["set"] == s) & (t["kind"] == 1)
        base = math.sqrt(max(mf.sum(), 1))
        if md.any() and mf.any():
            w[mf], w[md] = (1 - DEV_SHARE) * base / mf.sum(), DEV_SHARE * base / md.sum()
        elif mf.any():
            w[mf] = base / mf.sum()
        elif md.any():
            w[md] = base / md.sum()
    return w / w.sum()


def angerr(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


# ------------------------------------------------------------------------------------------------ ridge
def ridge(X, Y, w, t, tr, ok):
    m = tr & ok
    mu, sd = X[m].mean(0), X[m].std(0) + 1e-9
    Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1)
    keys = np.char.add(np.char.add(t["set"].astype(str), ":"), t["subject"].astype(str))
    subs = np.random.default_rng(SEED).permutation(sorted(set(keys[m].tolist())))
    gof = {s: i % 3 for i, s in enumerate(subs)}
    grp = np.array([gof.get(k, -1) for k in keys])

    def solve(mm, lam):
        Zw = Z[mm] * w[mm, None]
        A = Zw.T @ Z[mm]
        reg = lam * A.diagonal().mean() * np.eye(len(A))
        reg[-1, -1] = 0
        return np.linalg.solve(A + reg, Zw.T @ Y[mm])

    err = np.zeros(len(LAMS))
    for q in range(3):
        te = m & (grp == q) & (t["kind"] == 1)
        if not te.any():
            te = m & (grp == q)
        for li, lam in enumerate(LAMS):
            Wq = solve(m & (grp != q), lam)
            err[li] += angerr(Z[te] @ Wq, Y[te]).mean()
    lam = float(LAMS[int(np.argmin(err))])
    return dict(W=solve(m, lam), mu=mu, sd=sd, lam=lam)


def ridge_pred(mdl, X):
    return np.concatenate([(X - mdl["mu"]) / mdl["sd"], np.ones((len(X), 1))], 1) @ mdl["W"]


# ------------------------------------------------------------------------------------------------ eyeball model
def eyeball_g_ray(t, idx, prm, tag="fit"):
    cz, cy, r = prm
    Hr, c, o, We, iris, vis = (t[f"{k}_{tag}"][idx] for k in ("Hr", "c", "o", "We", "iris", "vis"))
    acc = np.zeros((len(idx), 3))
    for k in range(2):
        Ch = o[:, k] + np.stack([np.zeros(len(idx)), cy * We[:, k], cz * We[:, k]], -1)
        Cr = c + np.einsum("nij,nj->ni", Hr, Ch)
        d = (iris[:, k] - Cr[:, :2]) / (r * We[:, k])[:, None]
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        d = np.where(n > 0.99, d / np.maximum(n, 1e-9) * 0.99, d)
        e = np.concatenate([d, -np.sqrt(np.clip(1 - (d ** 2).sum(-1, keepdims=True), 0, 1))], -1)
        acc += (vis[:, k] ** 2)[:, None] * e
    return acc / np.linalg.norm(acc, axis=-1, keepdims=True)


def eyeball_fit(t, tr, ok, w):
    rng = np.random.default_rng(SEED)
    cand = np.flatnonzero(tr & ok)
    idx = rng.choice(cand, min(30000, len(cand)), replace=False, p=w[cand] / w[cand].sum())
    y = np.einsum("nij,nj->ni", ray_rotation(t["ray"][idx]), t["label"][idx])
    f = lambda q: float(np.nanmean(angerr(eyeball_g_ray(t, idx, q), y))) if q[2] > 0.05 else 1e3  # noqa: E731
    r = minimize(f, x0=np.array([0.35, 0.0, 0.40]), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=300))
    return r.x


# ------------------------------------------------------------------------------------------------ MLPs
class MLP(torch.nn.Module):
    def __init__(self, n_in, h):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU(),
                                       torch.nn.Linear(h, 3))
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, 0.0, -1.0]))

    def forward(self, x):
        return self.net(x)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def train_mlp(Xtr, Ytr, wtr, kind, Vtr=None, steps=2500, batch=4096, dev="cuda"):
    """kind 'full': Xtr (n, F); 'pereye': Xtr (n, 2, F) and Vtr (n, 2) visibility."""
    torch.manual_seed(SEED)
    X = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
    Y = torch.as_tensor(Ytr, dtype=torch.float32, device=dev)
    p = torch.as_tensor(wtr / wtr.sum(), dtype=torch.float32, device=dev)
    V = torch.as_tensor(Vtr, dtype=torch.float32, device=dev) if Vtr is not None else None
    m = MLP(X.shape[-1], 64 if kind == "full" else 32).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=dev).manual_seed(SEED)
    for _ in range(steps):
        j = torch.multinomial(p, batch, replacement=True, generator=g)
        out = fwd(m, X[j], kind, None if V is None else V[j])
        loss = (1 - torch.nn.functional.cosine_similarity(out, Y[j], dim=-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    m.eval()
    return m


MIRROR = torch.tensor([-1.0, 1.0, 1.0])


def fwd(m, X, kind, V):
    if kind == "full":
        return torch.nn.functional.normalize(m(X), dim=-1)
    e0 = torch.nn.functional.normalize(m(X[:, 0]), dim=-1)
    e1 = torch.nn.functional.normalize(m(X[:, 1]), dim=-1) * MIRROR.to(X.device)
    w = V ** 2
    return torch.nn.functional.normalize(w[:, :1] * e0 + w[:, 1:] * e1, dim=-1)


@torch.no_grad()
def pred_mlp(m, X, kind, V=None, dev="cuda"):
    out = []
    for i in range(0, len(X), 65536):
        x = torch.as_tensor(X[i:i + 65536], dtype=torch.float32, device=dev)
        v = None if V is None else torch.as_tensor(V[i:i + 65536], dtype=torch.float32, device=dev)
        out.append(fwd(m, x, kind, v).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# ------------------------------------------------------------------------------------------------ references
def v9_lookup(t):
    """V9 predictions (cv, loco, lodo, lbw_held_out) for every table row, from preds_v9.npz and the V9 row order."""
    from tools.gaze_eval.arms.v8 import device_pool
    p = load_protocol()
    d, _ = D.load_pool()
    dv, _ = device_pool(p)
    z = np.load(D.WT / "build_models/gaze/arms/preds_v9.npz")
    kind = z["kind"]
    sets = np.concatenate([d["set"], dv["set"]]).astype(str)
    subs = np.concatenate([d["subject"], dv["subject"]]).astype(str)
    rix = np.concatenate([d["row_index"], dv["row_index"]]).astype(np.int64)
    pos = {(int(k), a, b, int(c)): i for i, (k, a, b, c) in enumerate(zip(kind, sets, subs, rix))}
    j = np.array([pos.get((int(k), a, b, int(c)), -1) for k, a, b, c in zip(t["kind"], t["set"].astype(str), t["subject"].astype(str),
                                                                             t["row_index"])])
    out = {}
    for key in ("cv", "loco", "lodo", "lbw_held_out"):
        a = np.full((len(j), 3), np.nan)
        a[j >= 0] = z[key][j[j >= 0]]
        out[key] = a
    return out, int((j < 0).sum())


# ------------------------------------------------------------------------------------------------ scoring
def blk(pred, lab, sub, m):
    m = m & np.isfinite(pred).all(1) & np.isfinite(lab).all(1)
    if m.sum() < 20:
        return None
    pg = S.pitch_gain_r(pred[m], lab[m])
    yp, _ = G.yaw_pitch_deg(pred[m])
    yl, _ = G.yaw_pitch_deg(lab[m])
    return dict(subject_mean=S.error_block(G.ang_err(pred[m], lab[m]), sub[m])["subject_mean"], frames=int(m.sum()),
                subjects=int(len(np.unique(sub[m]))), pitch_gain=pg["pitch_gain"], pitch_r=pg["pitch_r"],
                yaw_gain=float(np.polyfit(yl, yp, 1)[0]), no_label_baseline=nolabel(pred[m], lab[m], sub[m]))


def nolabel(pred, lab, sub):
    """The device's no-label baseline (as sealed_c.py / held_out.decompose): per-driver median of yaw and pitch removed from the
    prediction and from the label; error of the relative gaze (subject mean) and the pitch gain / r of the relative pitch.
    Predicts alert behaviour (alerts use relative gaze); never the headline."""
    yp, pp = G.yaw_pitch_deg(pred)
    yl, pl = G.yaw_pitch_deg(lab)
    for u in np.unique(sub):
        k = sub == u
        yp[k] -= np.median(yp[k]); pp[k] -= np.median(pp[k])
        yl[k] -= np.median(yl[k]); pl[k] -= np.median(pl[k])
    e = G.ang_err(G.vec_from_yaw_pitch(yp, pp), G.vec_from_yaw_pitch(yl, pl))
    return dict(subject_mean=S.error_block(e, sub)["subject_mean"], pitch_gain=float(np.polyfit(pl, pp, 1)[0]),
                pitch_r=float(np.corrcoef(pl, pp)[0, 1]))


def report(preds, t, common):
    """preds: {arm: {cv, loco, lodo, lbw_held_out: (n, 3) camera-frame}}; scored on `common` rows only."""
    lab, sub, sets, cam, kind = t["label"], t["subject"].astype(str), t["set"].astype(str), t["camera"].astype(str), t["kind"]
    out = {}
    for arm, P in preds.items():
        r = dict(cv={}, cv_sjtu_per_camera={}, loco={}, lodo={})
        for s in D.TRAIN_SETS:
            kd = 0 if s in FLOAT_ONLY else 1
            r["cv"][s] = blk(P["cv"], lab, sub, common & (sets == s) & (kind == kd))
        for c in D.SJTU_CAMS:
            r["cv_sjtu_per_camera"][c] = blk(P["cv"], lab, sub, common & (sets == "sjtugaze") & (kind == 1) & (cam == c))
            r["loco"][c] = blk(P["loco"], lab, sub, common & (sets == "sjtugaze") & (kind == 1) & (cam == c))
        mm = common & (sets == "sjtugaze") & (kind == 1)
        r["loco_pooled_pitch"] = S.pitch_gain_r(P["loco"][mm], lab[mm]) if mm.any() else None
        for s in D.LODO_SETS:
            kd = 0 if s in FLOAT_ONLY else 1
            r["lodo"][s] = blk(P["lodo"], lab, sub, common & (sets == s) & (kind == kd))
        r["lbw_held_out"] = blk(P["lbw_held_out"], lab, sub, common & (sets == "lbw") & (kind == 1))
        # device rows of subjects the F4a eye net never trained on (protocol validation subjects): the fair eye-net comparison
        un = t["eyenet_unseen"]
        r["cv_eyenet_unseen"] = {s: blk(P["cv"], lab, sub, common & un & (sets == s) & (kind == 1)) for s in DEVSETS}
        r["loco_eyenet_unseen_pooled"] = blk(P["loco"], lab, sub, common & un & (sets == "sjtugaze") & (kind == 1))
        r["lodo_eyenet_unseen"] = {s: blk(P["lodo"], lab, sub, common & un & (sets == s) & (kind == 1)) for s in ("mpiifacegaze", "sjtugaze")}
        r["lbw_held_out_eyenet_unseen"] = blk(P["lbw_held_out"], lab, sub, common & un & (sets == "lbw") & (kind == 1))
        r["loco_aggregate"] = float(np.mean([x["subject_mean"] for x in r["loco"].values() if x]))
        r["lodo_aggregate"] = float(np.mean([x["subject_mean"] for x in r["lodo"].values() if x]))
        out[arm] = r
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--eyes", choices=("mesh", "eyenet"), default="mesh")
    a_ = ap.parse_args()
    global OUT, PREDS
    if a_.eyes == "eyenet":
        OUT = OUT.with_name("g1_table_eyenet.json")
        PREDS = PREDS.with_name("preds_g1_eyenet.npz")
    torch.set_num_threads(6)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    blk_ = load(a_.eyes)
    t = table(blk_)
    p = load_protocol()
    for s in np.unique(t["set"]):
        assert not set(t["subject"][t["set"] == s].tolist()) & set(p["sets"][s]["subjects"]["sealed"]), f"{s}: sealed row"
    n = len(t["label"])
    t["eyenet_unseen"] = np.zeros(n, bool)
    for s_ in DEVSETS:
        t["eyenet_unseen"] |= (t["set"] == s_) & np.isin(t["subject"].astype(str), p["sets"][s_]["subjects"]["validation"])
    Xe = {tag: t[f"eng_{tag}"].reshape(n, -1).astype(np.float64) for tag in ("fit", "mat")}
    Xr = t["raw_fit"].reshape(n, -1).astype(np.float64)
    Y = {tag: targets(t, tag) for tag in ("fit", "mat")}
    ok = {tag: np.isfinite(Xe[tag]).all(1) & np.isfinite(Y[tag]).all(1) for tag in ("fit", "mat")}
    ok["fit"] &= np.isfinite(Xr).all(1) & np.isfinite(t["vis_fit"]).all(1)
    fl = folds(t)
    fl["lodo_lbw"] = (t["set"] != "lbw", t["set"] == "lbw")
    arms = ("ridge_eng", "ridge_eng_mat", "eyeball", "mlp", "pereye") if a_.eyes == "mesh" else ("ridge_eng", "eyeball", "mlp", "pereye")
    preds = {a: {k: np.full((n, 3), np.nan) for k in ("cv", "loco", "lodo", "lbw_held_out")} for a in arms}
    epred = {a: np.full((n, 3), np.nan) for a in arms}           # head-frame e of the CV folds (head / eye split)
    info = dict(lambdas={}, eyeball_params={}, params={})
    # standardisation of the MLP inputs per fold
    Xm = np.concatenate([Xe["fit"], Xr], 1)
    Xp = np.concatenate([t["eng_fit"], t["raw_fit"]], 2).astype(np.float64)        # (n, 2, 73)
    pair = blk_["pair"]
    npair = len(pair["label"])
    pair_pred = {a: np.full((npair, 3), np.nan) for a in ("ridge_eng", "eyeball", "mlp", "pereye")}
    pXe = pair["eng_fit"].reshape(npair, -1).astype(np.float64)
    pXm = np.concatenate([pXe, pair["raw_fit"].reshape(npair, -1)], 1)
    pXp = np.concatenate([pair["eng_fit"], pair["raw_fit"]], 2).astype(np.float64)
    nd = int((t["kind"] == 1).sum())
    for fname, (tr, te) in fl.items():
        kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
        w = weights(t, tr & ok["fit"])
        for arm, tag in (("ridge_eng", "fit"), ("ridge_eng_mat", "mat"))[:2 if a_.eyes == "mesh" else 1]:
            wm = weights(t, tr & ok[tag])
            mdl = ridge(Xe[tag], Y[tag], wm, t, tr, ok[tag])
            idx = np.flatnonzero(te & ok[tag])
            e = ridge_pred(mdl, Xe[tag][idx])
            e /= np.linalg.norm(e, axis=-1, keepdims=True)
            preds[arm][kd][idx] = to_cam(e, t[f"Hr_{tag}"][idx], t["ray"][idx])
            if kd == "cv":
                epred[arm][idx] = e
            info["lambdas"].setdefault(arm, {})[fname] = mdl["lam"]
            if arm == "ridge_eng" and kd == "cv":
                pm = np.isin(np.arange(npair), idx[idx < nd]) & np.isfinite(pXe).all(1)
                if pm.any():
                    ep = ridge_pred(mdl, pXe[pm])
                    ep /= np.linalg.norm(ep, axis=-1, keepdims=True)
                    pair_pred[arm][pm] = to_cam(ep, pair["Hr_fit"][pm], pair["ray_used"][pm])
        prm = eyeball_fit(t, tr, ok["fit"], w)
        info["eyeball_params"][fname] = prm.tolist()
        idx = np.flatnonzero(te & ok["fit"])
        g = eyeball_g_ray(t, idx, prm)
        preds["eyeball"][kd][idx] = np.einsum("nji,nj->ni", ray_rotation(t["ray"][idx]), g)
        if kd == "cv":
            epred["eyeball"][idx] = np.einsum("nji,nj->ni", t["Hr_fit"][idx], g)
            pm = np.isin(np.arange(npair), idx[idx < nd]) & np.isfinite(pair["Hr_fit"]).all((1, 2)) & np.isfinite(pair["vis_fit"]).all(1)
            if pm.any():
                gp = eyeball_g_ray(pair, np.flatnonzero(pm), prm)
                pair_pred["eyeball"][pm] = np.einsum("nji,nj->ni", ray_rotation(pair["ray_used"][pm]), gp)
        trm = tr & ok["fit"]
        mu, sd = Xm[trm].mean(0), Xm[trm].std(0) + 1e-9
        mlp = train_mlp((Xm[trm] - mu) / sd, Y["fit"][trm], w[trm], "full", dev=dev)
        mup, sdp = Xp[trm].reshape(-1, 73).mean(0), Xp[trm].reshape(-1, 73).std(0) + 1e-9
        pe = train_mlp((Xp[trm] - mup) / sdp, Y["fit"][trm], w[trm], "pereye", Vtr=t["vis_fit"][trm], dev=dev)
        info["params"] = dict(mlp=n_params(mlp), pereye=n_params(pe), ridge_eng=31 * 3, eyeball=3)
        for arm, m_, X_, V_, mu_, sd_ in (("mlp", mlp, Xm, None, mu, sd), ("pereye", pe, Xp, t["vis_fit"], mup, sdp)):
            e = pred_mlp(m_, (X_[idx] - mu_) / sd_, "full" if arm == "mlp" else "pereye", None if V_ is None else V_[idx], dev=dev)
            preds[arm][kd][idx] = to_cam(e, t["Hr_fit"][idx], t["ray"][idx])
            if kd == "cv":
                epred[arm][idx] = e
                pm = np.isin(np.arange(npair), idx[idx < nd]) & np.isfinite(pXm).all(1)
                if pm.any():
                    XX = pXm[pm] if arm == "mlp" else pXp[pm]
                    ep = pred_mlp(m_, (XX - mu_) / sd_, "full" if arm == "mlp" else "pereye",
                                  None if arm == "mlp" else pair["vis_fit"][pm], dev=dev)
                    pair_pred[arm][pm] = to_cam(ep, pair["Hr_fit"][pm], pair["ray_used"][pm])
        print(fname, "done", flush=True)
    v9, missing = v9_lookup(t)
    preds["V9"] = v9
    ship = t["shipped"]
    preds["shipped"] = {k: ship for k in ("cv", "loco", "lodo", "lbw_held_out")}
    common = np.ones(n, bool)
    for a, P in preds.items():
        common &= np.isfinite(P["cv"]).all(1)
    common &= ok["mat"] & ok["fit"]                   # same rows for the mesh and eye-net runs
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, labels=dict(device="host device-path", float="host float"),
               rows=dict(device=nd, float=int(n - nd), common=int(common.sum()), v9_unmatched=missing),
               info=info, table=report(preds, t, common))
    # head / eye split on SJTUgaze device CV rows (head truth; MPIIFaceGaze head truth excluded, G1.0)
    sj = common & (t["set"] == "sjtugaze") & (t["kind"] == 1) & np.isfinite(t["Rt"]).all((1, 2))
    Rt = t["Rt"][sj]
    C, conv = S.head_convention(Rt)
    Rt = Rt @ C
    Rcam_fit = np.einsum("nji,njk->nik", ray_rotation(t["ray"][sj]), t["Hr_fit"][sj])   # Rn^T Hr
    hs = dict(convention=conv, head_fit_vs_truth=H.stats(Rcam_fit, Rt, t["subject"][sj]),
              head_matrix_vs_truth=H.stats(t["Rmat"][sj], Rt, t["subject"][sj]), arms={})
    lab = t["label"][sj]
    for arm in ("ridge_eng", "eyeball", "mlp", "pereye"):
        e = epred[arm][sj]
        e_cam_pred = np.einsum("nij,nj->ni", Rcam_fit, e)
        e_true = np.einsum("nji,nj->ni", Rt, lab)
        gsw = np.einsum("nij,nj->ni", Rt, e)
        hs["arms"][arm] = dict(device=blk(preds[arm]["cv"][sj], lab, t["subject"][sj], np.ones(len(lab), bool)),
                               true_head_swapped=blk(gsw, lab, t["subject"][sj], np.ones(len(lab), bool)),
                               eye_in_head_err_mean=float(np.mean(angerr(e, e_true))),
                               eye_in_head_pitch_bias=float(np.mean(G.yaw_pitch_deg(e)[1] - G.yaw_pitch_deg(e_true)[1])),
                               check_g=float(np.nanmax(angerr(e_cam_pred, preds[arm]["cv"][sj]))))
    # the same split after removing each subject's head-truth offset: truth re-zeroed per subject to the fit's mean (a constant
    # rotation per subject, from head poses only: mean of R_fit R_truth^T projected to SO(3)); shows whether the eye-in-head bias
    # is the head-zero convention
    sub_sj = t["subject"][sj].astype(str)
    Rt2 = Rt.copy()
    for u in np.unique(sub_sj):
        k = sub_sj == u
        M_ = np.einsum("nij,nkj->ik", Rcam_fit[k], Rt[k]) / k.sum()
        U_, _, Vt_ = np.linalg.svd(M_)
        Dl = U_ @ np.diag([1, 1, np.linalg.det(U_ @ Vt_)]) @ Vt_
        Rt2[k] = Dl @ Rt[k]
    hs["head_fit_vs_truth_offset_removed"] = H.stats(Rcam_fit, Rt2, t["subject"][sj])
    hs["arms_head_offset_removed"] = {}
    for arm in ("ridge_eng", "eyeball", "mlp", "pereye"):
        e = epred[arm][sj]
        e_true = np.einsum("nji,nj->ni", Rt2, lab)
        gsw = np.einsum("nij,nj->ni", Rt2, e)
        hs["arms_head_offset_removed"][arm] = dict(
            true_head_swapped=blk(gsw, lab, t["subject"][sj], np.ones(len(lab), bool)),
            eye_in_head_err_mean=float(np.mean(angerr(e, e_true))),
            eye_in_head_pitch_bias=float(np.mean(G.yaw_pitch_deg(e)[1] - G.yaw_pitch_deg(e_true)[1])),
            eye_in_head_yaw_bias=float(np.mean(G.yaw_pitch_deg(e)[0] - G.yaw_pitch_deg(e_true)[0])))
    res["head_eye_split_sjtugaze"] = hs
    # stage-bias check (PROTOCOL 6), device rows of the CV folds
    stage = {}
    dmask = common[:nd]
    for arm in ("ridge_eng", "eyeball", "mlp", "pereye"):
        gd = preds[arm]["cv"][:nd]
        gp = pair_pred[arm]
        lab = t["label"][:nd]
        both = dmask & np.isfinite(gp).all(1)
        ra = t["ray_annot"][:nd]
        okr = dmask & np.isfinite(ra).all(1)
        g_ray = np.einsum("nij,nj->ni", ray_rotation(t["ray"][:nd][okr]), gd[okr])
        g_ann = np.full_like(gd, np.nan)
        g_ann[okr] = np.einsum("nji,nj->ni", ray_rotation(ra[okr]), g_ray)

        def bias(g, m):
            yp, pp = G.yaw_pitch_deg(g[m])
            yl, pl = G.yaw_pitch_deg(lab[m])
            return float(np.mean(yp - yl)), float(np.mean(pp - pl))
        st = dict(front_end=[a - b for a, b in zip(bias(gd, both), bias(gp, both))],
                  ray=[a - b for a, b in zip(bias(gd, okr), bias(g_ann, okr))],
                  device_err_common=float(np.mean(angerr(gd[both], lab[both]))), float_landmark_err_common=float(np.mean(angerr(gp[both], lab[both]))))
        flags = []
        for ax in (0, 1):
            v = [st["front_end"][ax], st["ray"][ax]]
            big = [x for x in v if abs(x) > 2.0]
            if any(x > 0 for x in big) and any(x < 0 for x in big):
                flags.append("yaw" if ax == 0 else "pitch")
        st["cancelling_axes"] = flags
        stage[arm] = st
    res["stage_bias"] = stage
    # decomposition (offset / spread / no-label relative) on device CV rows per adapter set
    res["decomposition_cv"] = {s: {a: decompose(preds[a]["cv"][common & (t["set"] == s) & (t["kind"] == 1)],
                                                t["label"][common & (t["set"] == s) & (t["kind"] == 1)],
                                                t["subject"][common & (t["set"] == s) & (t["kind"] == 1)])
                                   for a in preds} for s in DEVSETS}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    np.savez(PREDS, **{f"{a}__{k}": v.astype(np.float32) for a, P in preds.items() for k, v in P.items()}, common=common,
             kind=t["kind"], set=t["set"], subject=t["subject"], row_index=t["row_index"])
    print(json.dumps({a: {s: (r["cv"][s] or {}).get("subject_mean") for s in r["cv"]} | {"loco": r["loco_aggregate"], "lodo": r["lodo_aggregate"]}
                      for a, r in res["table"].items()}, indent=0, default=float))


if __name__ == "__main__":
    main()
