"""Run-through 3, IVGaze arm: IVGaze train_fit rows in training with the pitch loss masked (pitch convention unresolved, rt3_g3.py
and the normalisation check), for the per-eye binned lines on the 256 front (bins, bins_both).

IVGaze training rows (host float): the protocol train_fit subjects (80; never the validation or sealed subjects), float-cache
landmarks (FaceLandmarker on the crops; the cache's face share 0.743 matches the 448 px grey-padded run's 0.724, rt3_g3 pad, so the
cache stands in for padded landmarking), at most 200 rows per subject (evenly spaced, design choice). Both point-set slots carry the
float landmarks (as every float row). Lens: the adapter's pseudo-K (224 px crop centre, f from the eye depth); head = rigid mesh fit
(relief 0.9) with that lens; the gaze target is expressed in the annotated ray's frame (protocol ray policy 'annot'), i.e. ray used
for the target and the output = x_ray_annot, ray used for the features = the landmark ray of the pseudo camera. Loss: yaw only on
these rows (x-z cosine), no pitch-bin terms (rt3_g2.train pmask). Set weight as any float-only set (sqrt of its rows).
Scored:
  harm   the G1 table (CV, LOCO, LODO, leave-LBW-out; same rows) with IVGaze added to every fold's training, against the same lines
         without it (preds_g2.npz / preds_g2_both.npz);
  in-car the IVGaze validation subjects' device-path rows (rt3_g3 'eyes' cache, eye-net points, annotated ray), ship fits with and
         without IVGaze: yaw-only error (pitch masked), yaw gain / r, full angle alongside.
Writes tools/models/gaze/results/rt3/ivarm.json.

    flock .../gpu.lock .venv/bin/python -B -m tools.gaze_eval.arms.rt3_ivarm
"""
from __future__ import annotations

import json

import numpy as np
import torch

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation, unit
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_eyenet as EN
from tools.gaze_eval.arms import rt3_feats as F
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g1b as B
from tools.gaze_eval.arms import rt3_g2 as G2
from tools.gaze_eval.arms import rt3_g3 as G3
from tools.gaze_eval.arms import rt3_glance as GL
from tools.gaze_eval.arms.run import folds

OUT = D.WT / "tools/models/gaze/results/rt3/ivarm.json"
PER_SUBJECT = 200
KEYS = GL.KEYS


def iv_train_rows():
    subs = G3.subjects("train_fit")
    d = A.load("ivgaze", subs)
    ok = np.isfinite(d["lm"]).all((1, 2)) & np.isfinite(d["label"]).all(1) & np.isfinite(d["ray_annot"]).all(1) & np.isfinite(d["K"]).all(1)
    sel = []
    for u in subs:
        r = np.flatnonzero(ok & (d["subject"] == u))
        if len(r):
            sel.append(r[np.linspace(0, len(r) - 1, min(PER_SUBJECT, len(r))).round().astype(int)])
    i = np.unique(np.concatenate(sel))
    lm = d["lm"][i].astype(np.float64)
    n = len(i)
    W, H = d["w"][i].astype(np.float64), d["h"][i].astype(np.float64)
    K = d["K"][i].astype(np.float64)
    mid = 0.5 * (lm[:, 33, :2] + lm[:, 263, :2]) * np.stack([W, H], 1)
    ray = unit(np.stack([(mid[:, 0] - K[:, 2]) / K[:, 0], (mid[:, 1] - K[:, 3]) / K[:, 1], np.ones(n)], 1))
    R = F.fits(lm, W, H, K - np.array([0, 0, 0.5, 0.5]), ray)
    eng, raw, vis, Hr = B.featurize(lm, W, H, K, ray, R)
    pxy = lm[:, [33, 263], :2] * np.stack([W, H], 1)[:, None]
    size = np.log(np.linalg.norm(pxy[:, 0] - pxy[:, 1], axis=-1))
    X = np.concatenate([eng, raw], 2).astype(np.float64)
    return dict(Xe=X, Xb=np.concatenate([X, X, np.repeat(size[:, None, None], 2, 1)], 2), V=vis.astype(np.float64), Hr=Hr,
                ray_t=d["ray_annot"][i].astype(np.float64), label=d["label"][i].astype(np.float64), subject=d["subject"][i].astype(str))


def iv_val_rows():
    """The IVGaze validation subjects' device-path rows, as rt3_g3.run."""
    z = np.load(G3.IV, allow_pickle=False)
    meta = {k: [] for k in ("label", "ray_annot", "ray")}
    for u in G3.subjects("validation"):
        f = G3.SHIPPED / f"{u}.npz"
        if not f.exists():
            continue
        c = np.load(f, allow_pickle=False)
        i = EN.valid_rows(c)
        for k in meta:
            meta[k].append(c[k][i].astype(np.float64))
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    nv = len(z["ok"])
    W, H = np.full(nv, 640.0), np.full(nv, 480.0)
    R = np.full((nv, 3, 3), np.nan)
    okr = z["ok"] & np.isfinite(z["lm_mesh"]).all((1, 2))
    R[okr] = F.fits(z["lm_mesh"][okr].astype(np.float64), W[okr], H[okr], z["K"][okr] - np.array([0, 0, 0.5, 0.5]), meta["ray"][okr])
    e_en, r_en, v_en, h_en = B.featurize(z["lm"], W, H, z["K"], meta["ray"], R)
    e_me, r_me, _, _ = B.featurize(z["lm_mesh"], W, H, z["K"], meta["ray"], R)
    px = z["lm_mesh"][:, [33, 263], :2].astype(np.float64) * [640.0, 480.0]
    size = np.log(np.linalg.norm(px[:, 0] - px[:, 1], axis=-1))
    Xe = np.concatenate([e_en, r_en], 2).astype(np.float64)
    Xb = np.concatenate([Xe, np.concatenate([e_me, r_me], 2), np.repeat(size[:, None, None], 2, 1)], 2)
    ok = np.isfinite(Xb).all((1, 2)) & np.isfinite(v_en).all(1) & np.isfinite(meta["ray_annot"]).all(1) & np.isfinite(meta["label"]).all(1)
    return dict(Xe=Xe, Xb=Xb, V=v_en.astype(np.float64), Hr=h_en, ray_annot=meta["ray_annot"], label=meta["label"],
                subject=z["subject"].astype(str), ok=ok)


def yaw_block(g, lab, sub):
    m = np.isfinite(g).all(1) & np.isfinite(lab).all(1)
    yp, _ = G.yaw_pitch_deg(g[m])
    yl, _ = G.yaw_pitch_deg(lab[m])
    e = np.abs(((yp - yl) + 180) % 360 - 180)
    return dict(rows=int(m.sum()), yaw_only_error=S.error_block(e, sub[m])["subject_mean"], yaw_gain=float(np.polyfit(yl, yp, 1)[0]),
                yaw_r=float(np.corrcoef(yl, yp)[0, 1]), full_angle=S.error_block(G.ang_err(g[m], lab[m]), sub[m])["subject_mean"])


def main():
    torch.set_num_threads(8)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p, t, n, nd, Xe, Xb = GL.setup("256")
    iv = iv_train_rows()
    ni = len(iv["label"])
    print("ivgaze train rows", ni, "subjects", len(set(iv["subject"].tolist())), flush=True)
    va = iv_val_rows()
    # extended table: G1 rows + IVGaze rows (kind 0, set ivgaze)
    Vv = np.concatenate([t["vis_fit"].astype(np.float64), iv["V"]])
    Hr = np.concatenate([t["Hr_fit"], iv["Hr"]])
    ray_t = np.concatenate([t["ray_used"], iv["ray_t"]])
    lab = np.concatenate([t["label"], iv["label"]])
    XE = np.concatenate([Xe, iv["Xe"]])
    XB = np.concatenate([Xb, iv["Xb"]])
    Y = np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray_t), lab))
    ok = np.isfinite(XB).all((1, 2)) & np.isfinite(Vv).all(1) & np.isfinite(Y).all(1)
    pm = np.concatenate([np.ones(n), np.zeros(ni)])
    tx = dict(set=np.concatenate([t["set"], np.full(ni, "ivgaze")]), kind=np.concatenate([t["kind"], np.zeros(ni, int)]))
    fl = folds(t)
    fl["lodo_lbw"] = (t["set"] != "lbw", t["set"] == "lbw")
    lines = ("bins", "bins_both")
    preds = {f"{v}_iv": {k: np.full((n, 3), np.nan) for k in KEYS} for v in lines}
    for fname, (tr, te) in fl.items():
        kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
        trx = np.concatenate([tr, np.ones(ni, bool)]) & ok
        w = G1.weights(tx, trx)
        idx = np.flatnonzero(te & ok[:n])
        for v in lines:
            X = XE if v == "bins" else XB
            k = X.shape[-1]
            mu, sd = X[trx].reshape(-1, k).mean(0), X[trx].reshape(-1, k).std(0) + 1e-9
            m = G2.train((X[trx] - mu) / sd, Y[trx], w[trx], Vv[trx], True, dev=dev, pmask=pm[trx])
            e = G2.predict(m, (X[idx] - mu) / sd, Vv[idx], True, dev=dev)
            preds[f"{v}_iv"][kd][idx] = G1.to_cam(e, Hr[idx], ray_t[idx])
        print(fname, "done", flush=True)
    # reference lines without IVGaze
    g2 = np.load(G2.PREDS, allow_pickle=False)
    gb = np.load(G2.BOTH_PREDS, allow_pickle=False)
    preds["bins"] = {k: g2[f"pereye_bins__{k}"].astype(np.float64) for k in KEYS}
    preds["bins_both"] = {k: gb[f"pereye_bins_both__{k}"].astype(np.float64) for k in KEYS}
    for a in ("V9", "shipped"):
        preds[a] = {k: g2[f"{a}__{k}"].astype(np.float64) for k in KEYS}
    cm = gb["common"].copy()
    for a, Pp in preds.items():
        cm &= np.isfinite(Pp["cv"]).all(1)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, label="host device-path (device rows); host float (float rows, IVGaze training rows)",
               ivgaze_train=dict(rows=int(ni), subjects=int(len(set(iv["subject"].tolist())))), rows=dict(common=int(cm.sum())),
               table=G1.report(preds, t, cm), incar={})
    # ship fits with / without IVGaze -> IVGaze validation subjects (device path)
    idx = np.flatnonzero(va["ok"])
    base_ok = ok.copy()
    for v in lines:
        for with_iv in (False, True):
            trx = base_ok & (np.ones(n + ni, bool) if with_iv else np.concatenate([np.ones(n, bool), np.zeros(ni, bool)]))
            w = G1.weights(tx, trx)
            X, Xv = (XE, va["Xe"]) if v == "bins" else (XB, va["Xb"])
            k = X.shape[-1]
            mu, sd = X[trx].reshape(-1, k).mean(0), X[trx].reshape(-1, k).std(0) + 1e-9
            m = G2.train((X[trx] - mu) / sd, Y[trx], w[trx], Vv[trx], True, dev=dev, pmask=pm[trx] if with_iv else None)
            e = G2.predict(m, (Xv[idx] - mu) / sd, va["V"][idx], True, dev=dev)
            g = np.full((len(va["ok"]), 3), np.nan)
            g[idx] = G.cam_from_ray(np.einsum("nij,nj->ni", va["Hr"][idx], e), va["ray_annot"][idx])
            res["incar"][f"{v}{'_iv' if with_iv else ''}"] = yaw_block(g, va["label"], va["subject"])
            print("incar", v, with_iv, res["incar"][f"{v}{'_iv' if with_iv else ''}"], flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    for a, r in res["table"].items():
        print(a, {s: round(r["cv"][s]["subject_mean"], 2) for s in ("lbw", "mpiifacegaze", "sjtugaze", "columbia", "mobilepog", "gaze4hri", "rgbdgaze")},
              "loco", round(r["loco_aggregate"], 2), round(r["loco_pooled_pitch"]["pitch_gain"], 2), "lodo", round(r["lodo_aggregate"], 2),
              "lbwheld", round(r["lbw_held_out"]["subject_mean"], 2), flush=True)


if __name__ == "__main__":
    main()
