"""Run-through 3, G1: single-stream eye features in the head frame (host device-path and host float rows), cached once.

Rows (non-sealed only):
  device  the amendment-6 training-pool caches (LBW, MPIIFaceGaze, SJTUgaze, Columbia; valid and labelled rows, exactly V9's
          device rows), host device-path; plus, for the stage check, the FLOAT landmarks of the same rows mapped into the same
          device frame (geometry.device_landmarks with the row's similarity; ray from those landmarks), kind 'pair' (never
          trained on);
  float   gdref records of every training set (LBW, MPIIFaceGaze, SJTUgaze, Columbia, MobilePoG, Gaze4HRI, RGBDGaze), the rows
          data.load_set keeps, at most 400 per subject (evenly spaced, design choice for cost), host float.
Head R (camera frame), two versions per row:
  fit     the rigid mesh fit with the device's real lens (record K for float rows) on the 200 rigid points, model depth relief
          x 0.9 (G1.0 fix (e), g10_relief.fit, s chosen on SJTUgaze head truth);
  matrix  MediaPipe's geometry pipeline re-expressed on the landmark ray (device: cache head_R; float: record matrix).
Geometry (both eyes; eye 1 mirrored x -> -x in the head frame so the two eyes share one layout):
  token pixel rays rotated into the face-ray frame (virtual camera looking at the outer-corner midpoint, roll-free),
  P = (x/z, y/z, z_lm / fx) with z_lm the landmark depth in pixels (MediaPipe convention, same scale as x; device z matches
  float z, scratch zcheck); head frame Ph = Hh^T (P - c), Hh = Rn(ray) R_cam, c = outer-corner midpoint; per eye o = corner
  midpoint, W_e = 3-D corner distance.
Engineered features per eye (ADDENDUM_3B 1.2: iris against the corners or an eyeball centre, never against lid points; lid
heights separate):
  iris_plane (2)  iris centre relative to o, in the head frame, by solving the in-plane part Hh[:2,:2] (iris taken on the
                  corner-midpoint depth plane: device iris z is noisy, r 0.6 against float), / W_e;
  eyeball (2)     x, y of the eyeball-model direction with fixed physiological defaults (centre o + (0, 0, 0.35) W_e, radius
                  0.40 W_e; ~10 / 12 mm for a 30 mm eye, design choice), in the head frame;
  upper (5), lower (5)  lid point heights above the head-frame corner line (y), / W_e;
  iris_ratio (1)  vertical / horizontal extent of the 4 iris edge points in the image.
Raw per eye: the 16 eye-contour points (head frame, 3-D, relative to o, / W_e) and the 5 iris points (in-plane solve, 2-D).
Visibility per eye: image corner distance / W_e. Writes build_models/gaze/rt3/feats.npz.
"""
from __future__ import annotations

import json
import zlib

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval.a1_ceiling import ray_rotation, unit
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import g10_head as H
from tools.gaze_eval.arms import g10_relief as RL

OUT = D.WT / "build_models/gaze/rt3/feats.npz"
RELIEF = 0.9
PER_SUBJECT_FLOAT = 400
EYES = [dict(outer=33, inner=133, upper=[161, 160, 159, 158, 157], lower=[163, 144, 145, 153, 154], iris=[468, 469, 470, 471, 472],
             contour=[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]),
        dict(outer=263, inner=362, upper=[388, 387, 386, 385, 384], lower=[390, 373, 374, 380, 381], iris=[473, 474, 475, 476, 477],
             contour=[263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])]
EYE_C, EYE_R = 0.35, 0.40
CHUNK = 20000          # rows per features()/fits() call in build() (rows are independent; bounds the (n, 478, 3) float64 temporaries)
DEV_KEYS = ("label", "flags", "feat", "head_R", "ray", "lm", "lens", "head_R_truth", "ray_annot", "camera", "row_index", "gaze",
            "sim")


def ray_points(lm, W, Hh, K, ray):
    """lm (n, 478, 3) normalised; K (n, 4) for pixel = lm * (W, H); -> P (n, 478, 3) in the face-ray frame."""
    u, v = lm[..., 0] * W[:, None], lm[..., 1] * Hh[:, None]
    d = np.stack([(u - K[:, 2:3]) / K[:, 0:1], (v - K[:, 3:4]) / K[:, 1:2], np.ones_like(u)], -1)
    q = np.einsum("nij,nkj->nki", ray_rotation(ray), d)
    return np.concatenate([q[..., :2] / q[..., 2:3], (lm[..., 2] * W[:, None] / K[:, 0:1])[..., None]], -1)


def eye_geometry(P, Hr):
    """Per eye: head-frame contour, o (head), oq (ray-frame corner midpoint), We, iris image points, vis. Hr = Rn(ray) R_cam."""
    c = 0.5 * (P[:, 33] + P[:, 263])
    Ph = np.einsum("nji,nkj->nki", Hr, P - c[:, None])          # Hr^T (P - c)
    A2 = Hr[:, :2, :2]
    out = []
    for k, e in enumerate(EYES):
        o = 0.5 * (Ph[:, e["outer"]] + Ph[:, e["inner"]])
        We = np.linalg.norm(Ph[:, e["outer"]] - Ph[:, e["inner"]], axis=-1)
        oq = 0.5 * (P[:, e["outer"]] + P[:, e["inner"]])
        rel = (Ph - o[:, None]) / We[:, None, None]
        iris_img = P[:, e["iris"], :2]
        dlt = iris_img - oq[:, None, :2]
        ip = np.linalg.solve(A2[:, None], dlt[..., None])[..., 0] / We[:, None, None]   # in-plane solve per iris point
        vis = np.linalg.norm(P[:, e["outer"], :2] - P[:, e["inner"], :2], axis=-1) / We
        sgn = -1.0 if k == 1 else 1.0
        rel = rel * np.array([sgn, 1, 1])
        ip = ip * np.array([sgn, 1])
        out.append(dict(rel=rel, o=o, oq=oq, We=We, iris_img=iris_img, ip=ip, vis=vis, c=c))
    return out


def eyeball_dirs(geo, Hr, cz=EYE_C, cy=0.0, r=EYE_R):
    """Eyeball-model gaze per eye in the ray frame: centre o + (0, cy, cz) W_e (head frame), iris on a sphere of radius r W_e."""
    outs = []
    for g in geo:
        Ch = g["o"] + np.stack([np.zeros_like(g["We"]), cy * g["We"], cz * g["We"]], -1)
        Cr = g["c"] + np.einsum("nij,nj->ni", Hr, Ch)
        d = (g["iris_img"][:, 0] - Cr[:, :2]) / (r * g["We"])[:, None]
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        d = np.where(n > 0.99, d / n * 0.99, d)
        outs.append(np.concatenate([d, -np.sqrt(1 - (d ** 2).sum(-1, keepdims=True))], -1))
    return outs


def features(lm, W, Hh, K, ray, Rcam):
    P = ray_points(lm, W, Hh, K, ray)
    Hr = ray_rotation(ray) @ Rcam
    geo = eye_geometry(P, Hr)
    eb = eyeball_dirs(geo, Hr)
    eng, raw = [], []
    for k, (g, e) in enumerate(zip(geo, EYES)):
        rel = g["rel"]
        idx = {t: i for i, t in enumerate(range(478))}
        po, pi = rel[:, e["outer"]], rel[:, e["inner"]]
        def h(t):
            x, y = rel[:, t, 0], rel[:, t, 1]
            a = (x - po[:, 0]) / (pi[:, 0] - po[:, 0] + 1e-9)
            return y - (po[:, 1] + a * (pi[:, 1] - po[:, 1]))
        ehead = np.einsum("nji,nj->ni", Hr, eb[k]) * np.array([-1.0 if k == 1 else 1.0, 1, 1])
        ii = g["iris_img"]
        ratio = np.linalg.norm(ii[:, 2] - ii[:, 4], axis=-1) / (np.linalg.norm(ii[:, 1] - ii[:, 3], axis=-1) + 1e-9)
        eng.append(np.concatenate([g["ip"][:, 0], ehead[:, :2], np.stack([h(t) for t in e["upper"]], 1),
                                   np.stack([h(t) for t in e["lower"]], 1), ratio[:, None]], 1))
        raw.append(np.concatenate([rel[:, e["contour"]].reshape(len(rel), -1), g["ip"].reshape(len(rel), -1)], 1))
        del idx
    vis = np.stack([g["vis"] for g in geo], 1)
    geo_out = dict(Hr=Hr, c=geo[0]["c"], o=np.stack([g["o"] for g in geo], 1), We=np.stack([g["We"] for g in geo], 1),
                   iris=np.stack([g["iris_img"][:, 0] for g in geo], 1))
    return np.stack(eng, 1).astype(np.float32), np.stack(raw, 1).astype(np.float32), vis.astype(np.float32), geo_out


def fits(lm, W, Hh, K, ray):
    """Rigid mesh fit (relief 0.9) per row -> R_cam (n, 3, 3). K here in the mpgraph convention used by g10_relief (K_cv)."""
    out = np.full((len(lm), 3, 3), np.nan)
    for i in range(len(lm)):
        m, iod = RL.ray_frame_points(lm[i], W[i], Hh[i], K[i], ray[i])
        if np.isfinite(m).all() and iod > 0:
            out[i] = RL.fit(m, iod, RELIEF, ray[i])[0]
    return out


# ------------------------------------------------------------------------------------------------ rows
def _concat_parts(parts):
    """Concatenate per-part dicts key by key, dropping each key's parts as soon as it is joined."""
    keys = list(parts[0])
    return {k: np.concatenate([q.pop(k) for q in parts]) for k in keys}


def device_rows(p):
    """Landmarks (lm, lm_pair) stay float32 (the cache dtype and geometry.device_landmarks' output); build() up-casts per chunk,
    which is exact."""
    ft = D.fold_table(p)
    parts = []
    for s, sub, _ in DC.plan(p):
        with np.load(DC.path(s, sub), allow_pickle=False) as z:   # read each array once
            c = {k: z[k] for k in DEV_KEYS}
        lab = c["label"].astype(np.float64)
        valid = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(c["feat"]).all(1) & np.isfinite(c["head_R"]).all(1) \
            & np.isfinite(c["ray"]).all(1) & np.isfinite(lab).all(1) & np.isfinite(c["lm"]).all((1, 2))
        i = np.flatnonzero(valid)
        if not len(i):
            continue
        lens = c["lens"][i].astype(np.float64)
        K_mpg = lens[:, :4]
        K_cv = K_mpg - np.array([0, 0, 0.5, 0.5])
        n = len(i)
        W, Hh = np.full(n, 640.0), np.full(n, 480.0)
        d = dict(lm=c["lm"][i], W=W, H=Hh, K=K_mpg, Kfit=K_cv, ray=c["ray"][i].astype(np.float64),
                 Rmat=c["head_R"][i].reshape(-1, 3, 3).astype(np.float64), label=lab[i], Rt=c["head_R_truth"][i].astype(np.float64),
                 ray_annot=c["ray_annot"][i].astype(np.float64), camera=c["camera"][i].astype(str), row_index=c["row_index"][i].astype(np.int64),
                 subject=np.full(n, str(sub)), set=np.full(n, s), shipped=c["gaze"][i].astype(np.float64),
                 fold=np.full(n, ft[s][str(sub)]))
        # paired float landmarks in the same device frame (stage check)
        a = A.load(s, [sub])
        pos = {int(r): j for j, r in enumerate(a["row_index"])}
        lmf = np.full(d["lm"].shape, np.nan, np.float32)
        row_index, sim = c["row_index"], c["sim"]
        for k, ii in enumerate(i):
            j = pos.get(int(row_index[ii]))
            if j is None or not np.isfinite(a["lm"][j]).all():
                continue
            lmf[k] = G.device_landmarks(a["lm"][j], a["w"][j], a["h"][j], a["K"][j], a["dist"][j], G.Similarity(*sim[ii]))
        d["lm_pair"] = lmf
        del a, c, pos
        parts.append(d)
        print("device", s, sub, n, flush=True)
    return _concat_parts(parts)


def float_rows(p):
    parts = []
    ft = D.fold_table(p)
    for s in D.TRAIN_SETS:
        keys = ["lm", "w", "h", "detected", "K", "matrix", "camera"] + list(D.LABEL_KEYS.get(s, ("gaze_cam",)))
        rec, _ = D.R.load_record(D.RECORDS[s], keys, roles=("open", "tune", "train"))
        subj = np.array([D.norm_id(s, x) for x in rec["subject"]])
        assert not set(subj.tolist()) & set(p["sets"][s]["subjects"]["sealed"])
        keep = np.isin(subj, p["sets"][s]["subjects"]["train_pool"])
        w, h = rec["w"].astype(np.float64), rec["h"].astype(np.float64)
        K = rec["K"].astype(np.float64)
        nomK = ~np.isfinite(K).all(1)
        K[nomK] = D.R.nominal_K(w[nomK], h[nomK])
        g = D._labels(s, rec)
        ok = keep & rec["detected"].astype(bool) & np.isfinite(g).all(1) & np.isfinite(rec["matrix"]).all((1, 2)) \
            & np.isfinite(rec["lm"][:, [33, 263, 468, 473], 0]).all(1)
        sel = []
        for u in np.unique(subj[ok]):
            r = np.flatnonzero(ok & (subj == u))
            if len(r) > PER_SUBJECT_FLOAT:
                step = len(r) / PER_SUBJECT_FLOAT
                off = np.random.default_rng([D.SEED, zlib.crc32(s.encode()), zlib.crc32(u.encode())]).random() * step
                r = r[np.floor(off + np.arange(PER_SUBJECT_FLOAT) * step).astype(int).clip(0, len(r) - 1)]
            sel.append(r)
        i = np.concatenate(sel)
        lm = rec["lm"][i]                # record dtype (float32); build() up-casts per chunk
        mid = 0.5 * (lm[:, 33, :2].astype(np.float64) + lm[:, 263, :2].astype(np.float64)) * np.stack([w[i], h[i]], 1)
        ray = D.ray_from_px(mid, K[i])
        n = len(i)
        parts.append(dict(lm=lm, W=w[i], H=h[i], K=K[i], Kfit=K[i] - np.array([0, 0, 0.5, 0.5]), ray=ray,
                          Rmat=H.matrix_head_cam(rec["matrix"][i], ray), label=g[i], Rt=np.full((n, 3, 3), np.nan),
                          ray_annot=np.full((n, 3), np.nan), camera=rec["camera"][i].astype(str), row_index=rec["row_index"][i].astype(np.int64),
                          subject=subj[i], set=np.full(n, s), shipped=D.shipped_float(s, rec["row_index"][i]),
                          fold=np.array([ft[s][x] for x in subj[i]])))
        del rec
        print("float", s, n, flush=True)
    return _concat_parts(parts)


def build(d, lmkey="lm"):
    lm = d[lmkey]
    ok = np.isfinite(lm).all((1, 2))
    n = len(lm)
    ray = d["ray"].copy()
    if lmkey == "lm_pair":           # the float landmarks' own ray in the device frame
        mid = 0.5 * (lm[:, 33, :2].astype(np.float64) + lm[:, 263, :2].astype(np.float64)) * np.stack([d["W"], d["H"]], 1)
        ray = np.full((n, 3), np.nan)
        ray[ok] = unit(np.stack([(mid[ok, 0] - d["K"][ok, 2]) / d["K"][ok, 0], (mid[ok, 1] - d["K"][ok, 3]) / d["K"][ok, 1],
                                 np.ones(ok.sum())], 1))
    Rfit = np.full((n, 3, 3), np.nan)
    oi = np.flatnonzero(ok)
    for a in range(0, len(oi), CHUNK):
        j = oi[a:a + CHUNK]
        Rfit[j] = fits(lm[j].astype(np.float64), d["W"][j], d["H"][j], d["Kfit"][j], ray[j])
    out = dict(ray_used=ray, Rfit=Rfit)
    for tag, Rc in (("fit", Rfit), ("mat", d["Rmat"] if lmkey == "lm" else np.full_like(Rfit, np.nan))):
        good = ok & np.isfinite(Rc).all((1, 2))
        eng = np.full((n, 2, 15), np.nan, np.float32)
        raw = np.full((n, 2, 58), np.nan, np.float32)
        vis = np.full((n, 2), np.nan, np.float32)
        geo = dict(Hr=np.full((n, 3, 3), np.nan), c=np.full((n, 3), np.nan), o=np.full((n, 2, 3), np.nan), We=np.full((n, 2), np.nan),
                   iris=np.full((n, 2, 2), np.nan))
        gi = np.flatnonzero(good)
        for a in range(0, len(gi), CHUNK):      # chunked exactly like rt3_g1b.featurize
            j = gi[a:a + CHUNK]
            e, r, v, g = features(lm[j].astype(np.float64), d["W"][j], d["H"][j], d["K"][j], ray[j], Rc[j])
            eng[j], raw[j], vis[j] = e, r, v
            for k in geo:
                geo[k][j] = g[k]
            del e, r, v, g
        out.update({f"eng_{tag}": eng, f"raw_{tag}": raw, f"vis_{tag}": vis, **{f"{k}_{tag}": v for k, v in geo.items()}})
    return out


def main():
    p = load_protocol()
    dv = device_rows(p)
    fl = float_rows(p)
    blocks = {}
    for kind, d, key in (("device", dv, "lm"), ("pair", dv, "lm_pair"), ("float", fl, "lm")):
        b = build(d, key)
        meta = {k: d[k] for k in ("label", "Rt", "ray_annot", "camera", "row_index", "subject", "set", "shipped", "fold", "Rmat")}
        meta["ray"] = d["ray"]
        blocks[kind] = {**meta, **b}
        print("built", kind, len(d["label"]), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    flat = {f"{kind}__{k}": v for kind, b in blocks.items() for k, v in b.items()}
    np.savez(OUT, **flat, info=np.array(json.dumps(dict(doc=__doc__, relief=RELIEF, per_subject_float=PER_SUBJECT_FLOAT))))


if __name__ == "__main__":
    main()
