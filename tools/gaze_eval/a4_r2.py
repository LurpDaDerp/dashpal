"""Addendum 4, R2: synthetic rows that carry the measured landmark discrepancy (the user's request).

The discrepancy model (one model for every use below):
  For a real re-rendered row (a4 caches, ideal and noise arms, IOD 120 / 90 / 60 / 45 / 32, 46 non-sealed subjects) the
  discrepancy is the device landmarks minus the full-resolution float landmarks of the same frame (a4_curve.b_landmarks: the
  record's FaceLandmarker points from the full-resolution image mapped into the device frame), for all 478 points of both the
  eye-net merged set (lm) and R192's own points (lm_mesh), in the face frame: pixel offsets rotated by the outer-corner line
  (points 33 -> 263) and divided by that IOD. A synthetic device row = clean landmarks + one donor's discrepancy, rotated and
  scaled into the recipient's face frame. The donor is drawn among the DONOR_K real rows of the same camera arm nearest in
  (log IOD / 0.1, eye-in-head yaw / 7.5 deg, pitch / 7.5 deg) from another subject. So the model keeps, empirically, the mean
  shift, spread, direction, the correlation between points of one eye, between eyes and between the eye net and the mesh, and
  the pixel-grid stepping, as functions of face size and gaze. Head-pose input: the bins_gate features take their head fit from
  the synthetic R192 points (r192_features), so head-fit noise comes with the transplanted rigid points.

Stages:
  bank     the discrepancies and the keys per arm -> build_models/gaze/a4/r2/bank_<arm>.npz
  predict  the prediction test: every real row rebuilt synthetically (its own full-resolution points + a donor from another
           subject), scored with the held-out E1 (and bins_gate alone, whose inputs are then wholly synthetic; V9 takes the
           row's real device head pose, the only real far input), against the same rows' measured device-path scores, per set,
           scale and arm -> tools/models/gaze/results/a4/r2_predict.json
           --variant r2b: population mean offset for the row's (scale bin, 10-deg gaze cell, arm) over the other subjects
           plus one donor's remainder (offset minus that donor subject's mean in the scale bin and arm) -> r2b_predict.json;
           diagnostics --variant own (the row's own offset: closure of the rebuild) and self (another row of the same
           subject and scale bin, nearest in gaze) -> r2b_diag_<variant>.json
  synth    training rows: rt3_synth's clean synthetic faces (build_models/gaze/rt3/synth_single.npz: real non-sealed source
           faces, eye-in-head drawn flat over +/-40 / +/-32 deg, rendered landmarks) with IOD 32..120, each given one donor per
           arm; weights flatten the face size (8 px bins) and the eye-in-head yaw and pitch (8 deg bins) -> r2/synth.npz
  bins     bins_gate refits 'syn25' / 'syn50' (cv0..9, lodo x 4, loco x 8): aug's rows and weights scaled to 1 - share, the
           synthetic rows at share (flattened weights). A synthetic row enters a fold only if both its source face and its
           donor are on the fold's training side. V9 stays aug's (a4_r1 SYN lines) -> build_models/gaze/a4/r1/bins_syn<share>/

    .venv/bin/python -B -m tools.gaze_eval.a4_r2 bank|predict|synth|bins [--variant r2|r2b|own|self] [--share 25|50] [--measure]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from tools.gaze_eval import a4_curve as AC
from tools.gaze_eval import a4_r1 as R1
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol

R2D = AC.ROOT / "r2"
OUT = AC.RES / "r2_predict.json"
SYNTH = AC.WT / "build_models/gaze/rt3/synth_single.npz"
DONOR_K = 40
KEYSCALE = np.array([0.1, 7.5, 7.5])
SEED = 20261207
DEV_WH = np.array([G.DEV_W, G.DEV_H], np.float64)
IOD_RANGE = (32.0, 120.0)


def face_frame(px):
    """(n, 478, 2) px -> (cos, sin, iod) of the outer-corner line."""
    v = px[:, 263] - px[:, 33]
    iod = np.linalg.norm(v, axis=-1)
    return v[:, 0] / iod, v[:, 1] / iod, iod


def to_face(d, c, s, iod):
    x, y = d[..., 0], d[..., 1]
    return np.stack([c[:, None] * x + s[:, None] * y, -s[:, None] * x + c[:, None] * y], -1) / iod[:, None, None]


def from_face(r, c, s, iod):
    x, y = r[..., 0] * iod[:, None], r[..., 1] * iod[:, None]
    return np.stack([c[:, None] * x - s[:, None] * y, s[:, None] * x + c[:, None] * y], -1)


def eye_dir(Hr, ray, label):
    e = R1._Y(Hr, ray, label)
    y, p = G.yaw_pitch_deg(e)
    return np.asarray(y, np.float64).ravel(), np.asarray(p, np.float64).ravel()


# ------------------------------------------------------------------------------------------------ bank
def bank(log=print):
    p = load_protocol()
    subs, ft = R1.subjects(p)
    for arm in R1.ARMS2:
        parts = []
        for mode in R1.MODES:
            for s, u in subs:
                cp = AC.cell_path("dev", arm, mode, s, u)
                ip = R1.INP / arm / str(mode) / s / f"{u}.npz"
                if not (cp.exists() and ip.exists()):
                    continue
                with np.load(cp, allow_pickle=False) as z:
                    c = {k: z[k] for k in z.files if k != "meta"}
                with np.load(ip, allow_pickle=False) as z:
                    inp = {k: z[k] for k in ("Hr", "rayb", "label")}
                b = AC.b_landmarks(c)
                face = (c["flags"].astype(int) & 1) > 0
                bp = b[..., :2].astype(np.float64) * DEV_WH
                ep, mp = c["lm"][..., :2].astype(np.float64) * DEV_WH, c["lm_mesh"][..., :2].astype(np.float64) * DEV_WH
                ok = face & np.isfinite(bp).all((1, 2)) & np.isfinite(ep).all((1, 2)) & np.isfinite(mp).all((1, 2))
                bfin = np.isfinite(bp).all((1, 2))
                cc, ss, iod = face_frame(np.where(bfin[:, None, None], bp, 1.0 + np.arange(478)[None, :, None]))
                ey, epit = eye_dir(inp["Hr"], inp["rayb"], inp["label"].astype(np.float64))
                ok &= np.isfinite(ey) & np.isfinite(epit) & (iod > 1)
                n = len(ok)
                parts.append(dict(De=to_face(ep - bp, cc, ss, iod).astype(np.float32), Dr=to_face(mp - bp, cc, ss, iod).astype(np.float32),
                                  b=b, lens=c["lens"][:, :4].astype(np.float64), head_R=c["head_R"], flags=c["flags"], ok=ok,
                                  liod=np.where(bfin, np.log(np.maximum(iod, 1e-6)), np.nan), ey=ey, ep=epit, label=c["label"],
                                  subject=c["subject"].astype(str), camera=c["camera"].astype(str),
                                  row_index=c["row_index"].astype(np.int64), set=np.full(n, s), mode=np.full(n, mode),
                                  fold=np.full(n, ft[s][u])))
        B = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        R1._save(R2D / f"bank_{arm}.npz", **B)
        log(f"bank {arm}: {len(B['ok'])} rows, {int(B['ok'].sum())} donors", flush=True)


def load_bank(arm):
    with np.load(R2D / f"bank_{arm}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def pick_donors(Bk, liod, ey, ep, own_subj, rng, same=None):
    """One donor index per recipient: among the DONOR_K nearest bank donors (same arm) in the scaled key space, another subject.
    same = the recipients' own bank indices: the donor is then another row of the SAME subject and scale bin (diagnostic)."""
    from scipy.spatial import cKDTree
    di = np.flatnonzero(Bk["ok"])
    key = np.stack([Bk["liod"][di], Bk["ey"][di], Bk["ep"][di]], 1) / KEYSCALE
    tree = cKDTree(key)
    q = np.stack([liod, ey, ep], 1) / KEYSCALE
    _, nb = tree.query(q, k=DONOR_K)
    dsub = np.char.add(np.char.add(Bk["set"][di].astype(str), ":"), Bk["subject"][di].astype(str))
    order = rng.random((len(q), DONOR_K)).argsort(1)
    cand = np.take_along_axis(nb, order, 1)
    if same is None:
        good = dsub[cand] != np.asarray(own_subj)[:, None]
    else:
        sm = np.asarray(same)
        good = (dsub[cand] == np.asarray(own_subj)[:, None]) & (di[cand] != sm[:, None]) & \
            (Bk["mode"][di[cand]] == Bk["mode"][sm][:, None])
    first = good.argmax(1)
    out = di[cand[np.arange(len(q)), first]]
    out[~good.any(1)] = -1
    return out


def synth_points(clean, De, Dr):
    """clean (n, 478, 3) normalised; De / Dr (n, 478, 2) face-frame donor discrepancies -> (lm_e, lm_r) normalised."""
    cp = clean[..., :2].astype(np.float64) * DEV_WH
    c, s, iod = face_frame(cp)
    lm_e, lm_r = clean.astype(np.float64).copy(), clean.astype(np.float64).copy()
    lm_e[..., :2] = (cp + from_face(De.astype(np.float64), c, s, iod)) / DEV_WH
    lm_r[..., :2] = (cp + from_face(Dr.astype(np.float64), c, s, iod)) / DEV_WH
    return lm_e.astype(np.float32), lm_r.astype(np.float32)


# ------------------------------------------------------------------------------------------------ R2b: offsets without the donor's face
MODE_LIOD = np.log(np.array(R1.MODES, np.float64))   # nominal scale of each re-render mode (120, 90, 60, 45, 32)
MINC = 30                                             # rows a gaze cell needs, else the scale bin's mean is used


def gaze_cell(ey, ep):
    """10-deg eye-in-head cells: yaw 8 bins over -40..40, pitch 7 bins over -35..35 (clipped)."""
    a = np.clip(((np.nan_to_num(ey) + 40.0) / 10.0).astype(int), 0, 7)
    b = np.clip(((np.nan_to_num(ep) + 35.0) / 10.0).astype(int), 0, 6)
    return a * 7 + b


NCELL = 56


def decompose(Bk):
    """(i) each donor subject's mean offset in its scale bin (mode) and arm; returns the remainder (ii) for every bank row
    (NaN where the row is not a donor) and the row's (subject, mode) group id."""
    ok = Bk["ok"]
    sub = np.char.add(np.char.add(Bk["set"].astype(str), ":"), Bk["subject"].astype(str))
    key = np.char.add(np.char.add(sub, "#"), Bk["mode"].astype(str))
    _, g = np.unique(key, return_inverse=True)
    D = np.concatenate([Bk["De"].reshape(len(ok), -1), Bk["Dr"].reshape(len(ok), -1)], 1).astype(np.float64)
    ng = g.max() + 1
    S = np.zeros((ng, D.shape[1]))
    n = np.bincount(g[ok], minlength=ng).astype(np.float64)
    np.add.at(S, g[ok], D[ok])
    M = S / np.maximum(n, 1)[:, None]
    Rm = D - M[g]
    Rm[~ok] = np.nan
    return Rm.astype(np.float32), sub


def pop_table(Bk, rows):
    """Population mean offset per (mode, gaze cell) over the bank rows `rows` (bool), the mode mean where a cell has fewer
    than MINC rows: (5, NCELL, 956) float64."""
    D = np.concatenate([Bk["De"].reshape(len(rows), -1), Bk["Dr"].reshape(len(rows), -1)], 1)
    c = gaze_cell(Bk["ey"], Bk["ep"])
    T = np.zeros((len(R1.MODES), NCELL, D.shape[1]))
    for i, md in enumerate(R1.MODES):
        m = rows & (Bk["mode"] == md)
        mm = D[m].astype(np.float64).mean(0)
        S = np.zeros((NCELL, D.shape[1]))
        np.add.at(S, c[m], D[m].astype(np.float64))
        n = np.bincount(c[m], minlength=NCELL)
        T[i] = np.where((n >= MINC)[:, None], S / np.maximum(n, 1)[:, None], mm[None])
    return T


def table_at(T, liod, ey, ep):
    """T interpolated linearly in log IOD between the modes' nominal scales (clipped at both ends), at each row's cell."""
    order = np.argsort(MODE_LIOD)
    x = MODE_LIOD[order]
    Ts = T[order]
    li = np.clip(liod, x[0], x[-1])
    k = np.clip(np.searchsorted(x, li) - 1, 0, len(x) - 2)
    f = (li - x[k]) / (x[k + 1] - x[k])
    c = gaze_cell(ey, ep)
    return (1 - f)[:, None] * Ts[k, c] + f[:, None] * Ts[k + 1, c]


def r2b_offsets(T, Rm, liod, ey, ep, don):
    """Population mean for the row's (scale, gaze cell) plus the donor's remainder -> (De, Dr) (n, 478, 2)."""
    O = table_at(T, liod, ey, ep) + Rm[don].astype(np.float64)
    return O[:, :956].reshape(-1, 478, 2), O[:, 956:].reshape(-1, 478, 2)


# ------------------------------------------------------------------------------------------------ prediction test
def predict(procs=8, variant="r2", log=print):
    """variant r2: the donor's whole offset; r2b: the population mean offset for the row's (scale bin, gaze cell, arm) over
    the other subjects (the recipient's own rows left out) plus one donor's remainder (offset minus its subject's mean in
    that scale bin and arm)."""
    from tools.gaze_eval import g5_devpath as GD
    nets, Wz = AC._load_nets()
    rng = np.random.default_rng(SEED)
    res = dict(doc=__doc__.split("Stages:")[0], variant=variant, minc=MINC, cells="10 deg eye-in-head, yaw 8 x pitch 7", arms={})
    for arm in R1.ARMS2:
        Bk = load_bank(arm)
        real = R1.load_inp(arm)
        assert (real["row_index"] == Bk["row_index"]).all() and (real["subject"] == Bk["subject"]).all()
        n = len(Bk["ok"])
        sub = np.char.add(np.char.add(Bk["set"].astype(str), ":"), Bk["subject"].astype(str))
        rec = np.flatnonzero(np.isfinite(Bk["b"]).all((1, 2)) & np.isfinite(Bk["ey"]) & np.isfinite(Bk["liod"]))
        t0 = time.time()
        if variant == "own":       # the row's own offset: closure of the rebuild (must reproduce the measured error)
            rec = rec[Bk["ok"][rec]]
            don = rec.copy()
        else:
            don = pick_donors(Bk, Bk["liod"][rec], Bk["ey"][rec], Bk["ep"][rec], sub[rec], rng,
                              same=rec if variant == "self" else None)
            rec, don = rec[don >= 0], don[don >= 0]
        if variant in ("r2", "own", "self"):
            lm_e, lm_r = synth_points(Bk["b"][rec], Bk["De"][don], Bk["Dr"][don])
        else:
            Rm, _ = decompose(Bk)
            De = np.zeros((len(rec), 478, 2))
            Dr = np.zeros((len(rec), 478, 2))
            for u in np.unique(sub[rec]):        # population table without the recipient subject
                T = pop_table(Bk, Bk["ok"] & (sub != u))
                j = np.flatnonzero(sub[rec] == u)
                r = rec[j]
                De[j], Dr[j] = r2b_offsets(T, Rm, np.log(Bk["mode"][r].astype(np.float64)), Bk["ey"][r], Bk["ep"][r], don[j])
            del Rm
            lm_e, lm_r = synth_points(Bk["b"][rec], De, Dr)
        X, V, Hr, rayb, okb, _ = GD.r192_features(lm_e, lm_r, Bk["lens"][rec], procs)
        Fv, _, Hv, ray9, okv = GD.v9_inputs(lm_e, rayb, Bk["head_R"][rec], np.full(len(rec), 3))
        syn = {}
        for k, a in (("X", X), ("V", V), ("Hr", Hr), ("rayb", rayb), ("Fv", Fv), ("Hv", Hv), ("ray9", ray9)):
            syn[k] = np.full((n,) + a.shape[1:], np.nan)
            syn[k][rec] = a
        syn["okb"], syn["okv"] = np.zeros(n, bool), np.zeros(n, bool)
        syn["okb"][rec], syn["okv"][rec] = okb, okv
        log(f"predict {arm}: {len(rec)} synthetic rows, {time.time() - t0:.0f} s", flush=True)
        fk = np.array([f"cv{f}" for f in Bk["fold"]])
        hr = AC.heads(real, fk, nets, Wz)
        hs = AC.heads(syn, fk, nets, Wz)
        lab = Bk["label"].astype(np.float64)
        key = np.char.add(np.char.add(sub, "#"), Bk["row_index"].astype(str))
        A = res["arms"][arm] = {}
        for s in R1.SETS:
            A[s] = {}
            for ln in ("E1", "bins"):
                er, es = R1.err_rows(hr[ln], lab), R1.err_rows(hs[ln], lab)
                both = np.isfinite(er) & np.isfinite(es) & (Bk["set"] == s)
                A[s][ln] = {}
                for md in R1.MODES:
                    m = both & (Bk["mode"] == md)
                    if m.sum() < 10:
                        continue
                    mr, ms_ = AC.metrics(hr[ln][m], lab[m], sub[m]), AC.metrics(hs[ln][m], lab[m], sub[m])
                    dr, ds = R1.subj_means(er, sub, m), R1.subj_means(es, sub, m)
                    A[s][ln][str(md)] = dict(rows=int(m.sum()), measured=mr["err"], synthetic=ms_["err"],
                                             prediction_error=R1.boot([ds[u] - dr[u] for u in dr if u in ds], rng),
                                             pitch_gain=[mr.get("pitch_gain"), ms_.get("pitch_gain")],
                                             yaw_gain=[mr.get("yaw_gain"), ms_.get("yaw_gain")])
                A[s][ln]["pairs"] = {}
                for a_, b_ in ((120, 60), (60, 32), (90, 45), (60, 45)):
                    ma, mb = both & (Bk["mode"] == a_), both & (Bk["mode"] == b_)
                    k2 = np.intersect1d(key[ma], key[mb])
                    if len(k2) < 10:
                        continue
                    out = {}
                    for nm, e in (("measured", er), ("synthetic", es)):
                        ea, eb = R1.subj_means(e, sub, ma & np.isin(key, k2)), R1.subj_means(e, sub, mb & np.isin(key, k2))
                        out[nm] = R1.boot([eb[u] - ea[u] for u in ea if u in eb], rng)
                    A[s][ln]["pairs"][f"{a_}->{b_}"] = dict(out, rows=int(len(k2)))
    out = OUT if variant == "r2" else OUT.with_name(f"{variant}_predict.json" if variant == "r2b" else f"r2b_diag_{variant}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(AC._clean(res), indent=1))
    os.replace(tmp, out)
    log(f"wrote {out}", flush=True)


# ------------------------------------------------------------------------------------------------ training rows
def flat_weights(iod, ey, ep):
    w = np.ones(len(iod))
    for x, lo, hi, step in ((iod, IOD_RANGE[0], IOD_RANGE[1], 8.0), (ey, -40.0, 40.0, 8.0), (ep, -32.0, 32.0, 8.0)):
        nb = int(np.ceil((hi - lo) / step))
        bins = np.clip(((x - lo) / step).astype(int), 0, nb - 1)
        cnt = np.bincount(bins, minlength=nb).astype(np.float64)
        w /= cnt[bins]
    return w / w.sum()


def synth(procs=8, measure=False, log=print):
    from tools.gaze_eval import g5_devpath as GD
    from tools.gaze_eval.arms import data as D
    from tools.gaze_eval.arms import rt3_feats as F
    p = load_protocol()
    ft = D.fold_table(p)
    with np.load(SYNTH, allow_pickle=False) as z:
        iod = z["iod_px"]
        keep = np.flatnonzero((iod >= IOD_RANGE[0]) & (iod <= IOD_RANGE[1]))
        if measure:
            keep = keep[:2000]
        S = {k: z[k][keep] for k in ("lm", "K", "label", "iod_px", "e_new", "src_set", "src_subject", "src_row")}
    with np.load(F.OUT, allow_pickle=False) as z:
        cam = z["float__camera"].astype(str)[S["src_row"]]
    src_fold = np.array([ft.get(a, {}).get(str(b), -1) for a, b in zip(S["src_set"].astype(str), S["src_subject"].astype(str))])
    rng = np.random.default_rng(SEED + 1)
    own = np.char.add(np.char.add(S["src_set"].astype(str), ":"), S["src_subject"].astype(str))
    parts = []
    for arm in R1.ARMS2:
        Bk = load_bank(arm)
        t0 = time.time()
        don = pick_donors(Bk, np.log(S["iod_px"]), S["e_new"][:, 0], S["e_new"][:, 1], own, rng)
        j = np.flatnonzero(don >= 0)
        out = {k: [] for k in ("X", "V", "Hr", "rayb", "okb")}
        for c0 in range(0, len(j), 10000):
            jj = j[c0:c0 + 10000]
            lm_e, lm_r = synth_points(S["lm"][jj], Bk["De"][don[jj]], Bk["Dr"][don[jj]])
            X, V, Hr, rayb, okb, _ = GD.r192_features(lm_e, lm_r, S["K"][jj], procs)
            for k, a in (("X", X), ("V", V), ("Hr", Hr), ("rayb", rayb), ("okb", okb)):
                out[k].append(a)
        o = {k: np.concatenate(v) for k, v in out.items()}
        Y = R1._Y(o["Hr"], o["rayb"], S["label"][j].astype(np.float64))
        ok = o["okb"] & np.isfinite(Y).all(1) & np.isfinite(o["X"]).all((1, 2)) & np.isfinite(o["V"]).all(1)
        dj = don[j][ok]
        parts.append(dict(X=o["X"][ok], V=o["V"][ok], Y=Y[ok], arm=np.full(int(ok.sum()), arm), iod=S["iod_px"][j][ok],
                          ey=S["e_new"][j, 0][ok], ep=S["e_new"][j, 1][ok], src_set=S["src_set"][j][ok].astype(str),
                          src_fold=src_fold[j][ok], src_cam=cam[j][ok], don_set=Bk["set"][dj].astype(str),
                          don_fold=Bk["fold"][dj], don_cam=Bk["camera"][dj].astype(str)))
        log(f"synth {arm}: {int(ok.sum())} rows of {len(keep)}, {time.time() - t0:.0f} s", flush=True)
    Z = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    Z["w"] = flat_weights(Z["iod"], Z["ey"], Z["ep"])
    if measure:
        return
    R1._save(R2D / "synth.npz", **Z)
    log(f"synth rows {len(Z['w'])}", flush=True)


def synth_train_mask(Z, fk):
    if fk.startswith("cv"):
        k = int(fk[2:])
        return (Z["src_fold"] != k) & (Z["don_fold"] != k)
    if fk.startswith("lodo_"):
        s = fk[5:]
        return (Z["src_set"] != s) & (Z["don_set"] != s)
    _, c, h = fk.split("_")
    h = int(h)
    bad_s = (Z["src_set"] == "sjtugaze") & ((Z["src_cam"] == c) | (Z["src_fold"] % 2 == h))
    bad_d = (Z["don_set"] == "sjtugaze") & ((Z["don_cam"] == c) | (Z["don_fold"] % 2 == h))
    return ~bad_s & ~bad_d


def bins(share, measure=False, log=print):
    import torch
    from tools.gaze_eval.arms import rt3_g1 as G1
    from tools.gaze_eval.arms import rt3_g2 as G2
    from tools.gaze_eval.arms import rt3_g5export as EX
    from tools.gaze_eval.arms import rt3_glance as GL
    torch.set_num_threads(int(os.environ.get("RT3_THREADS", "5")))
    dev = "cpu" if measure or not torch.cuda.is_available() else "cuda"
    line = f"syn{share}"
    sh = share / 100.0
    _, t, n, nd, Xe, Xb = GL.setup("r192")
    del Xe
    V = t["vis_fit"].astype(np.float64)
    Y = R1._Y(t["Hr_fit"], t["ray_used"], t["label"])
    d = dict(set=t["set"].astype(str), kind=t["kind"].astype(int), fold=t["fold"].astype(int), camera=t["camera"].astype(str),
             grp=np.zeros(n, int))
    A = [R1.load_inp(arm) for arm in R1.ARMS2]
    Xa = np.concatenate([a["X"] for a in A])
    X = np.concatenate([Xb, Xa])
    V = np.concatenate([V] + [a["V"] for a in A])
    Y = np.concatenate([Y] + [R1._Y(a["Hr"], a["rayb"], a["label"].astype(np.float64)) for a in A])
    add = dict(set=np.concatenate([a["set"] for a in A]), kind=np.ones(len(Xa), int), fold=np.concatenate([a["fold"] for a in A]),
               camera=np.concatenate([a["camera"] for a in A]), grp=np.concatenate([R1._grp(a["mode"]) for a in A]))
    d = {k: np.concatenate([d[k], add[k]]) for k in d}
    ok = np.isfinite(X).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Y).all(1)
    Z = dict(np.load(R2D / "synth.npz", allow_pickle=False))
    fl = R1._all_folds(d)
    k_ = X.shape[-1]
    odir = R1.FITS / f"bins_{line}"
    odir.mkdir(parents=True, exist_ok=True)
    native = {}
    for fk in R1.CV + R1.LODO + R1.LOCO:
        fp = odir / f"{fk}.pt"
        trm = fl[fk][0] & ok
        zm = synth_train_mask(Z, fk)
        if not fp.exists() or measure:
            wr = R1.bal_weights(d["set"][trm], d["kind"][trm], d["grp"][trm], G1.DEV_SHARE) * (1 - sh)
            ws = Z["w"][zm] / Z["w"][zm].sum() * sh
            Xt = np.concatenate([X[trm], Z["X"][zm]])
            Yt = np.concatenate([Y[trm], Z["Y"][zm]])
            Vt = np.concatenate([V[trm], Z["V"][zm]])
            w = np.concatenate([wr, ws])
            mu, sd = Xt.reshape(-1, k_).mean(0), Xt.reshape(-1, k_).std(0) + 1e-9
            t0 = time.time()
            with EX.gpu_lock(dev):
                m = G2.train((Xt - mu) / sd, Yt, w, Vt, True, steps=200 if measure else 2500, dev=dev, gate=True)
                part = dict(state={a: b.detach().cpu() for a, b in m.state_dict().items()}, mu=mu, sd=sd, rows=int(trm.sum()),
                            synth_rows=int(zm.sum()), share=sh)
                del m
                if dev == "cuda":
                    torch.cuda.empty_cache()
            log(f"bins {line} {fk}: {int(trm.sum())} real + {int(zm.sum())} synthetic rows, {time.time() - t0:.0f} s", flush=True)
            if measure:
                return
            tmp = fp.with_name(fp.name + ".tmp")
            torch.save(part, tmp)
            os.replace(tmp, fp)
        if fk.startswith("cv"):
            te = np.flatnonzero(fl[fk][1][:n] & ok[:n] & (d["kind"][:n] == 1))
            nets = {f"bins_gate|{fk}": R1._net(torch.load(fp, weights_only=False))}
            native[fk] = (te, R1._bins(nets, fk, X[te], V[te], t["Hr_fit"][te], t["ray_used"][te]))
    pr = np.full((n, 3), np.nan)
    for te, g in native.values():
        pr[te] = g
    R1._save(R1.FITS / f"native_bins_{line}.npz", pred=pr, set=t["set"].astype(str), subject=t["subject"].astype(str),
             row_index=t["row_index"].astype(np.int64), kind=t["kind"].astype(int))
    log(f"bins {line} done", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("bank", "predict", "synth", "bins"))
    ap.add_argument("--variant", choices=("r2", "r2b", "own", "self"), default="r2")
    ap.add_argument("--share", type=int, choices=(25, 50), default=25)
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.stage == "bank":
        bank()
    elif a.stage == "predict":
        predict(a.procs, a.variant)
    elif a.stage == "synth":
        synth(a.procs, a.measure)
    else:
        bins(a.share, a.measure)


if __name__ == "__main__":
    main()
