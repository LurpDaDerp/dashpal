"""Run-through 3, G3: IVGaze. Non-sealed subjects only (protocol train_pool; the device-path part uses the 20 validation subjects, the
only IVGaze subjects with a shipped device-path cache).

  pad    face-found share of the float FaceLandmarker (gaze-deploy data/mp.py Detector, IMAGE mode, the float cache's task file) on
         the 224 px crops as stored and after padding each crop to 448 x 448 (crop centred; constant grey 128, and edge-replicated),
         20 rows per train_pool subject (evenly spaced, design choice). Host float. Also the device path's own face share (shipped
         cache frame_ok, every cached row of the 20 validation subjects; the device render already places the crop inside a
         640 x 480 frame). Writes tools/models/gaze/results/rt3/g3_pad.json.
  eyes   the eye net's points on the shipped IVGaze device-path rows (rt3_eyenet.work on those caches) -> build_models/gaze/rt3/g3_iv.npz
  run    leave-IVGaze-out (IVGaze was never in any training set): ship fits (all non-sealed training rows, no folds) of the best lines
         (pereye_bins, pereye base on eye-net points, pereye_bins_both) scored on the IVGaze device-path rows, with the device's ray
         replaced by the annotated ray for the camera frame (protocol ray policy 'annot': crop position unknown). Shipped on the same
         rows the same way. Pitch convention check: pooled and within-subject pitch gain / r against the main label and against the
         published label, yaw for contrast; rule (design choice): the convention counts as resolved only if every line's
         within-subject pitch r against the main label is >= 0.5 with a positive gain; otherwise pitch is masked (yaw-only error
         reported as the IVGaze headline, full angle alongside, never used to choose). Writes tools/models/gaze/results/rt3/g3_ivgaze.json.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g3 pad
    .venv-models/bin/python -B -m tools.gaze_eval.arms.rt3_g3 eyes
    flock .../gpu.lock .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g3 run
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D

GD = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy")
PAD_OUT = D.WT / "tools/models/gaze/results/rt3/g3_pad.json"
IV = D.WT / "build_models/gaze/rt3/g3_iv.npz"
OUT = D.WT / "tools/models/gaze/results/rt3/g3_ivgaze.json"
SHIPPED = D.WT / "build_models/gaze/devpath/shipped/ivgaze"
PER_SUBJECT = 20
PAD = 448


def subjects(role):
    p = load_protocol()
    s = p["sets"]["ivgaze"]["subjects"]
    out = sorted(s[role])
    assert not set(out) & set(s["sealed"])
    return out


# ------------------------------------------------------------------------------------------------ pad
_DET = {}


def _init():
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(GD))
    from data.mp import Detector
    _DET["d"] = Detector(mode="image", blendshapes=False)


def _detect(path_key):
    import cv2
    from tools.gaze_eval import adapters as A
    rgb = A.read_src("ivgaze", path_key)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    out = {}
    for tag, img in (("raw", bgr),
                     ("pad_grey", cv2.copyMakeBorder(bgr, (PAD - h) // 2, PAD - h - (PAD - h) // 2, (PAD - w) // 2, PAD - w - (PAD - w) // 2,
                                                     cv2.BORDER_CONSTANT, value=(128, 128, 128))),
                     ("pad_replicate", cv2.copyMakeBorder(bgr, (PAD - h) // 2, PAD - h - (PAD - h) // 2, (PAD - w) // 2,
                                                          PAD - w - (PAD - w) // 2, cv2.BORDER_REPLICATE))):
        r = _DET["d"].detect(img)
        if r is None:
            out[tag] = None
            continue
        lm = np.asarray(r["lm"] if isinstance(r, dict) and "lm" in r else r["landmarks"], np.float64)
        if tag != "raw":
            H2, W2 = img.shape[:2]
            lm = lm.copy()
            lm[:, 0] = (lm[:, 0] * W2 - (PAD - w) // 2) / w
            lm[:, 1] = (lm[:, 1] * H2 - (PAD - h) // 2) / h
        out[tag] = lm.astype(np.float32)
    return out


def pad():
    from tools.gaze_eval import adapters as A
    subs = subjects("train_pool")
    d = A.load("ivgaze", subs)
    pick = []
    for u in subs:
        r = np.flatnonzero(d["subject"] == u)
        if len(r):
            pick += list(r[np.linspace(0, len(r) - 1, min(PER_SUBJECT, len(r))).round().astype(int)])
    pick = np.array(sorted(set(pick)))
    with ProcessPoolExecutor(10, mp_context=get_context("spawn"), initializer=_init) as ex:
        res = list(ex.map(_detect, [str(d["src"][i]) for i in pick], chunksize=8))
    sub = d["subject"][pick].astype(str)
    cache_found = np.isfinite(d["lm"][pick][:, 33, 0])
    out = dict(label="host float (FaceLandmarker IMAGE mode, the float cache's task file); rows: 20 per train_pool subject",
               rows=int(len(pick)), subjects=int(len(set(sub))), pad_px=PAD, found={})
    found = {}
    for tag in ("raw", "pad_grey", "pad_replicate"):
        f = np.array([r[tag] is not None for r in res])
        found[tag] = f
        out["found"][tag] = dict(share=float(f.mean()), subject_mean=float(np.mean([f[sub == u].mean() for u in np.unique(sub)])))
    out["found"]["float_cache"] = dict(share=float(cache_found.mean()))
    # landmark agreement padded vs raw where both found (outer-corner-normalised, mean over the 478 points)
    for tag in ("pad_grey", "pad_replicate"):
        both = found["raw"] & found[tag]
        if both.any():
            dif = []
            for k in np.flatnonzero(both):
                a, b = res[k]["raw"][:, :2] * 224.0, res[k][tag][:, :2] * 224.0
                iod = np.linalg.norm(a[33] - a[263])
                dif.append(float(np.linalg.norm(a - b, axis=1).mean() / iod))
            out["found"][tag]["raw_vs_pad_mean_dist_iod_median"] = float(np.median(dif))
    # device path face share on the shipped caches (validation subjects)
    dev = {}
    for u in subjects("validation"):
        f = SHIPPED / f"{u}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=False)
            dev[u] = (int(z["frame_ok"].astype(bool).sum()), int(len(z["frame_ok"])),
                      int(((z["flags"].astype(int) & 2) > 0).sum()))
    tot = np.array(list(dev.values()))
    out["device_path_shipped"] = dict(label="host device-path, shipped cache, every cached row of the validation subjects",
                                      subjects=len(dev), rows=int(tot[:, 1].sum()), face_share=float(tot[:, 0].sum() / tot[:, 1].sum()),
                                      valid_gaze_share=float(tot[:, 2].sum() / tot[:, 1].sum()))
    PAD_OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ eyes
def eyes():
    from tools.gaze_eval.arms import rt3_eyenet as EN
    jobs = [("ivgaze", u, str(SHIPPED / f"{u}.npz")) for u in subjects("validation") if (SHIPPED / f"{u}.npz").exists()]
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(EN.work, jobs))
    keys = ("lm", "lm_mesh", "lm_pair", "K", "pts", "ok", "row_index")
    out = {k: np.concatenate([r[k] for r in res]) for k in keys}
    out["subject"] = np.concatenate([np.full(len(r["ok"]), r["sub"]) for r in res])
    np.savez(IV, **out)
    print("ivgaze eye-net rows", len(out["ok"]), int(out["ok"].sum()))


# ------------------------------------------------------------------------------------------------ run
def run():
    import torch
    from tools.gaze_eval import geometry as G
    from tools.gaze_eval import score as S
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import rt3_eyenet as EN
    from tools.gaze_eval.arms import rt3_feats as F
    from tools.gaze_eval.arms import rt3_g1 as G1
    from tools.gaze_eval.arms import rt3_g1b as B
    from tools.gaze_eval.arms import rt3_g2 as G2
    torch.set_num_threads(6)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = load_protocol()
    # IVGaze device-path rows (shipped caches of the validation subjects, rows rt3_eyenet ran on)
    z = np.load(IV, allow_pickle=False)
    meta = {k: [] for k in ("label", "label_pub", "ray_annot", "ray", "gaze")}
    for u in subjects("validation"):
        f = SHIPPED / f"{u}.npz"
        if not f.exists():
            continue
        c = np.load(f, allow_pickle=False)
        i = EN.valid_rows(c)
        for k in meta:
            meta[k].append(c[k][i].astype(np.float64))
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    nv = len(z["ok"])
    assert len(meta["label"]) == nv
    W, H = np.full(nv, 640.0), np.full(nv, 480.0)
    ray = meta["ray"]
    R = np.full((nv, 3, 3), np.nan)
    okr = z["ok"] & np.isfinite(z["lm_mesh"]).all((1, 2))
    R[okr] = F.fits(z["lm_mesh"][okr].astype(np.float64), W[okr], H[okr], z["K"][okr] - np.array([0, 0, 0.5, 0.5]), ray[okr])
    e_en, r_en, v_en, h_en = B.featurize(z["lm"], W, H, z["K"], ray, R)
    e_me, r_me, v_me, _ = B.featurize(z["lm_mesh"], W, H, z["K"], ray, R)
    px = z["lm_mesh"][:, [33, 263], :2].astype(np.float64) * [640.0, 480.0]
    size_iv = np.log(np.linalg.norm(px[:, 0] - px[:, 1], axis=-1))
    Xiv = np.concatenate([e_en, r_en], 2).astype(np.float64)
    Xiv_b = np.concatenate([Xiv, np.concatenate([e_me, r_me], 2), np.repeat(size_iv[:, None, None], 2, 1)], 2)
    Viv = v_en.astype(np.float64)
    okiv = np.isfinite(Xiv_b).all((1, 2)) & np.isfinite(Viv).all(1) & np.isfinite(meta["ray_annot"]).all(1) & np.isfinite(meta["label"]).all(1)
    sub_iv = z["subject"].astype(str)
    # training table (all non-sealed training rows; IVGaze is not among them)
    blk_ = G1.load("eyenet")
    mesh = G1.load("mesh")["device"]
    t = G1.table(blk_)
    n = len(t["label"])
    nd = int((t["kind"] == 1).sum())
    assert "ivgaze" not in set(t["set"].tolist())
    P = np.load(B.PREP, allow_pickle=False)
    pd_ = P["lm_dev"][:, [33, 263], :2].astype(np.float64) * [640.0, 480.0]
    pf_ = P["lm_fl"][:, [33, 263], :2].astype(np.float64) * np.stack([P["W_fl"], P["H_fl"]], 1)[:, None]
    size = np.log(np.concatenate([np.linalg.norm(pd_[:, 0] - pd_[:, 1], axis=-1), np.linalg.norm(pf_[:, 0] - pf_[:, 1], axis=-1)]))
    Xe = np.concatenate([t["eng_fit"], t["raw_fit"]], 2).astype(np.float64)
    Xme = Xe.copy()
    Xme[:nd] = np.concatenate([mesh["eng_fit"], mesh["raw_fit"]], 2)
    Xb = np.concatenate([Xe, Xme, np.repeat(size[:, None, None], 2, 1)], 2)
    Vv = t["vis_fit"].astype(np.float64)
    Y = np.einsum("nji,nj->ni", t["Hr_fit"], np.einsum("nij,nj->ni", ray_rotation(t["ray_used"]), t["label"]))
    ok = np.isfinite(Xb).all((1, 2)) & np.isfinite(Vv).all(1) & np.isfinite(Y).all(1)
    w = G1.weights(t, ok)
    preds = {}
    idx = np.flatnonzero(okiv)
    for name, both, nb in (("pereye_bins", False, True), ("pereye_base", False, False), ("pereye_bins_both", True, True)):
        Xt, Xv = (Xb, Xiv_b) if both else (Xe, Xiv)
        k = Xt.shape[-1]
        mu, sd = Xt[ok].reshape(-1, k).mean(0), Xt[ok].reshape(-1, k).std(0) + 1e-9
        m = G2.train((Xt[ok] - mu) / sd, Y[ok], w[ok], Vv[ok], nb, dev=dev)
        e = G2.predict(m, (Xv[idx] - mu) / sd, Viv[idx], nb, dev=dev)
        g_ray = np.einsum("nij,nj->ni", h_en[idx], e)
        g = np.full((nv, 3), np.nan)
        g[idx] = G.cam_from_ray(g_ray, meta["ray_annot"][idx])
        preds[name] = g
        print(name, "fit", flush=True)
    gs = np.full((nv, 3), np.nan)
    gs[idx] = G.cam_from_ray(np.einsum("nij,nj->ni", ray_rotation(ray[idx]), meta["gaze"][idx]), meta["ray_annot"][idx])
    preds["shipped"] = gs
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, label="host device-path (shipped IVGaze caches, validation subjects); "
               "camera frame by the annotated ray", rows=int(okiv.sum()), subjects=int(len(set(sub_iv[okiv].tolist()))), lines={})
    lab, pub = meta["label"], meta["label_pub"]
    resolved = True
    for name, g in preds.items():
        m = okiv & np.isfinite(g).all(1)
        yp, pp = G.yaw_pitch_deg(g[m])
        out = {}
        for ltag, L in (("main", lab), ("published", pub)):
            yl, pl = G.yaw_pitch_deg(L[m])
            pw, yw = pp.copy(), yp.copy()
            plw, ylw = pl.copy(), yl.copy()
            for u in np.unique(sub_iv[m]):
                q = sub_iv[m] == u
                pw[q] -= pw[q].mean(); plw[q] -= plw[q].mean(); yw[q] -= yw[q].mean(); ylw[q] -= ylw[q].mean()
            out[ltag] = dict(pitch_gain=float(np.polyfit(pl, pp, 1)[0]), pitch_r=float(np.corrcoef(pl, pp)[0, 1]),
                             pitch_gain_within=float(np.polyfit(plw, pw, 1)[0]), pitch_r_within=float(np.corrcoef(plw, pw)[0, 1]),
                             yaw_gain=float(np.polyfit(yl, yp, 1)[0]), yaw_r=float(np.corrcoef(yl, yp)[0, 1]),
                             yaw_r_within=float(np.corrcoef(ylw, yw)[0, 1]), label_pitch_sd=float(pl.std()), label_yaw_sd=float(yl.std()))
        yl, pl = G.yaw_pitch_deg(lab[m])
        yaw_only = np.abs(((yp - yl) + 180) % 360 - 180)
        out["error_full_angle"] = S.error_block(G.ang_err(g[m], lab[m]), sub_iv[m])["subject_mean"]
        out["error_yaw_only_abs"] = S.error_block(yaw_only, sub_iv[m])["subject_mean"]
        out["rows"] = int(m.sum())
        out["no_label_baseline"] = G1.nolabel(g[m], lab[m], sub_iv[m])
        if not (out["main"]["pitch_r_within"] >= 0.5 and out["main"]["pitch_gain_within"] > 0):
            resolved = False
        res["lines"][name] = out
    res["pitch_convention_resolved"] = resolved
    res["decision"] = ("pitch usable" if resolved else "pitch masked: IVGaze headline = yaw-only error; full angle reported alongside, "
                       "never used to choose; IVGaze stays out of training (a pitch-masked loss would be needed to train on it)")
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: {kk: (vv if not isinstance(vv, dict) else {a: round(b, 3) if isinstance(b, float) else b for a, b in vv.items()})
                          for kk, vv in v.items()} for k, v in res["lines"].items()}, indent=1, default=float)[:5000])
    print("resolved", resolved)


if __name__ == "__main__":
    {"pad": pad, "eyes": eyes, "run": run}[sys.argv[1]]()
