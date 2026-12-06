"""Run-through 3: the R192 (10 fps path) device-path front end on the 43,311 pool rows of rt3_feats.py (host device-path).

Per row (same order as rt3_feats.device_rows):
  frame    the protocol render of the cached row (geometry.render with the cached similarity), device I420 (frontend.i420_image);
  ROI      stills, no tracking history: the tracking ROI of the shipped 256 cache landmarks of the same frame (where the device
           tracked the face), then R192 is run once more on the tracking ROI of its own first output (self-tracked; design choice,
           so the final landmarks sit on R192's own ROI as on a tracked video);
  mesh     R192 (build_models/student/export/R192_float_a16w8.tflite, 192 px), firmware decoder; presence >= 0.5 (MIN_PRESENCE);
  eye net  E64m a16w8 crops placed by R192's eye corners with tools/models/eye/build_data.py's rule (64 x 64, 2.3 x corner
           distance, along the corner line, right eye mirrored, device Y plane), its 21 points substituted for R192's eye, lid
           and iris points (iris edges by the angle rule of rt3_eyenet);
  head     the rigid mesh fit (relief 0.9) on R192's landmarks with the device lens; ray from R192's outer-corner midpoint.
Features (rt3_feats.features) for the eye-net-substituted landmarks ('en') and for R192's own points ('mesh').
Writes build_models/gaze/rt3/feats_r192.npz.

    .venv-models/bin/python -B -m tools.gaze_eval.arms.rt3_r192 [--procs 12] [--only set:subject]
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval.a1_ceiling import unit
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import rt3_eyenet as EN
from tools.gaze_eval.arms import rt3_feats as F

sys.path.insert(0, str(D.WT / "tools/models/student"))
sys.path.insert(0, str(D.WT / "tools/models"))
sys.path.insert(0, str(D.WT / "tools/models/eye"))
import build_data as BD  # noqa: E402
import common as C  # noqa: E402
from tools.models.student import frontend as FE  # noqa: E402

R192 = D.WT / "build_models/student/export/R192_float_a16w8.tflite"
OUT = D.WT / "build_models/gaze/rt3/feats_r192.npz"


# The per-row adapter columns work() reads (A.load keeps the whole record row; the workers need only these).
ADAPTER_KEYS = ("row_index", "src", "K", "dist")
LOAD_BATCH = 3     # subjects per A.load call in adapter_rows (bounds the per-row copies A.load makes)
CHUNK = 20_000   # rows per F.fits / F.features call in main (both are row-independent)
CACHE_KEYS = ("label", "flags", "feat", "head_R", "ray", "lm", "row_index", "sim", "lens")   # EN.valid_rows + work()


def adapter_rows(s, subs):
    """A.load in the parent, LOAD_BATCH subjects per call (not one call per subject in every worker job: each A.load reads the
    whole set record, ~1.2 GB peak for LBW / SJTUgaze; SJTUgaze also makes float64 copies of every kept row, so a whole-set
    call goes past 2 GB). Every ADAPTER_KEYS column is per row, so each subject's rows equal A.load(s, [sub]) row for row.
    Returns {subject: {set, row_index, src, K, dist}} with only this subject's rows, in A.load's row order."""
    subs = [str(x) for x in subs]
    out = {}
    for b0 in range(0, len(subs), LOAD_BATCH):
        part = subs[b0:b0 + LOAD_BATCH]
        a = A.load(s, part)
        sub_col = np.asarray(a["subject"]).astype(str)
        for sub in part:
            m = np.flatnonzero(sub_col == sub)
            out[sub] = dict(set=a["set"], **{k: np.asarray(a[k])[m].copy() for k in ADAPTER_KEYS})
        del a, sub_col
    return out


def work(job):
    """job = (set, subject) or (set, subject, adapter_rows(set, ...)[subject]) (the parent's pre-sliced adapter rows)."""
    s, sub = job[0], job[1]
    with np.load(DC.path(s, sub), allow_pickle=False) as z:      # read each cache array once (no lazy per-row indexing)
        c = {k: z[k] for k in CACHE_KEYS}
    idx = EN.valid_rows(c)
    a = job[2] if len(job) > 2 else A.load(s, [sub])
    pos = {int(r): j for j, r in enumerate(a["row_index"])}
    net = FE.Mesh(R192)
    it = C.interpreter(EN.MODEL)
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    n = len(idx)
    lm_r = np.full((n, 478, 3), np.nan, np.float32)   # float32 only is returned (same rounding as the former astype)
    lm_e = np.full((n, 478, 3), np.nan, np.float32)
    c_ri, c_sim, c_lm = c["row_index"], c["sim"], c["lm"]
    for k, ii in enumerate(idx):
        j = pos.get(int(c_ri[ii]))
        if j is None:
            continue
        sim = G.Similarity(*c_sim[ii])
        frame = G.render(A.read_src(a["set"], str(a["src"][j])), np.asarray(a["K"][j], np.float64), np.asarray(a["dist"][j], np.float64), sim)
        im = FE.i420_image(frame)
        roi = FE.track_roi(c_lm[ii].astype(np.float64))
        lmn, pres = None, 0.0
        for _ in range(2):
            o, logit = net.lm(FE.crop(im, roi, net.px))
            lmn, pres = FE.decode(o, logit, roi)
            if pres < FE.MIN_PRESENCE or not np.isfinite(lmn).all():
                break
            roi = FE.track_roi(lmn)
        if pres < FE.MIN_PRESENCE or not np.isfinite(lmn).all():
            continue
        lmn = np.asarray(lmn, np.float64)
        lm_r[k] = lmn
        yp = BD.y_of(frame)
        dv = lmn[:, :2] * [G.DEV_W, G.DEV_H] - 0.5
        new_lm = lmn.copy()
        for side, e in EN.SIDES:
            cc, ex, w = BD.eye_frame(dv, side)
            mirror = side == "R"
            crop, _ = BD.crop(yp, cc, ex, w, mirror)
            it.set_tensor(di["index"], C.quantize_input(crop[None, :, :, None].astype(np.float32) / 255.0, di))
            it.invoke()
            t = C.dequant(it.get_tensor(do["index"]), do).reshape(21, 2).astype(np.float64)
            fp = EN.to_frame(t, cc, ex, w, mirror)
            cont = BD.EYE_R if side == "R" else BD.EYE_L
            iris = F.EYES[e]["iris"]
            nw = np.empty((21, 2))
            nw[:17] = fp[:17]
            mo = EN.edge_order(BD.to_crop_units(dv[iris], cc, ex, w, mirror))
            for q in range(4):
                nw[17 + mo[q]] = fp[17 + q]
            ids = list(cont) + list(iris)
            new_lm[ids, 0] = (nw[:, 0] + 0.5) / G.DEV_W
            new_lm[ids, 1] = (nw[:, 1] + 0.5) / G.DEV_H
        lm_e[k] = new_lm
    print("r192", s, sub, n, int(np.isfinite(lm_r[:, 0, 0]).sum()), flush=True)
    return dict(s=s, sub=str(sub), lm_r=lm_r, lm_e=lm_e,
                K=c["lens"][idx][:, :4].astype(np.float64), row_index=c["row_index"][idx].astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if args.only:
        r = work(tuple(args.only.split(":")))
        print("rows", len(r["row_index"]), "ok", int(np.isfinite(r["lm_r"][:, 0, 0]).sum()))
        return
    p = load_protocol()
    jobs = [(s, str(sub)) for s, sub, _ in DC.plan(p)]
    rows = {}
    for s in dict.fromkeys(j[0] for j in jobs):                  # adapter rows loaded in the parent, not in every job
        rows[s] = adapter_rows(s, [sub for s_, sub in jobs if s_ == s])
    jobs = [(s, sub, rows[s][sub]) for s, sub in jobs]
    del rows
    with np.load(F.OUT, allow_pickle=False) as z:
        z_ri, z_sb = z["device__row_index"], z["device__subject"]
    N = len(z_ri)
    lm_r = np.empty((N, 478, 3), np.float32)                     # filled as the workers' results arrive (job order)
    lm_e = np.empty((N, 478, 3), np.float32)
    ri_l, sb_l, K_l = [], [], []
    o = 0
    with ProcessPoolExecutor(args.procs, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        del jobs
        for q in range(len(futs)):
            r = futs[q].result()
            futs[q] = None
            m = len(r["row_index"])
            lm_r[o:o + m], lm_e[o:o + m] = r["lm_r"], r["lm_e"]
            ri_l.append(r["row_index"])
            sb_l.append(np.full(m, r["sub"]))
            K_l.append(r["K"])
            o += m
            del r
    ri = np.concatenate(ri_l)
    sb = np.concatenate(sb_l)
    K = np.concatenate(K_l)
    del ri_l, sb_l, K_l
    assert o == N and (ri == z_ri).all() and (sb == z_sb).all()
    n = len(ri)
    W, H = np.full(n, 640.0), np.full(n, 480.0)
    ok = np.isfinite(lm_r).all((1, 2)) & np.isfinite(lm_e).all((1, 2))
    mid = 0.5 * (lm_r[:, 33, :2].astype(np.float64) + lm_r[:, 263, :2].astype(np.float64)) * [640.0, 480.0]
    ray = np.full((n, 3), np.nan)
    ray[ok] = unit(np.stack([(mid[ok, 0] - K[ok, 2]) / K[ok, 0], (mid[ok, 1] - K[ok, 3]) / K[ok, 1], np.ones(ok.sum())], 1))
    R = np.full((n, 3, 3), np.nan)
    Kc = K - np.array([0, 0, 0.5, 0.5])
    for c0 in range(0, n, CHUNK):                                # float64 copies of one chunk at a time
        sl = slice(c0, c0 + CHUNK)
        w = np.flatnonzero(ok[sl]) + c0
        if len(w):
            R[w] = F.fits(lm_r[w].astype(np.float64), W[w], H[w], Kc[w], ray[w])
    out = dict(ok=ok, row_index=ri, subject=sb, ray_used=ray, Rfit=R, lm_r=lm_r, lm_e=lm_e)
    for tag, lm in (("en", lm_e), ("mesh", lm_r)):
        good = ok & np.isfinite(R).all((1, 2))
        eng = np.full((n, 2, 15), np.nan, np.float32)
        raw = np.full((n, 2, 58), np.nan, np.float32)
        vis = np.full((n, 2), np.nan, np.float32)
        Hr = np.full((n, 3, 3), np.nan)
        for c0 in range(0, n, CHUNK):
            w = np.flatnonzero(good[c0:c0 + CHUNK]) + c0
            if not len(w):
                continue
            e, r_, v, g = F.features(lm[w].astype(np.float64), W[w], H[w], K[w], ray[w], R[w])
            eng[w], raw[w], vis[w], Hr[w] = e, r_, v, g["Hr"]
            del e, r_, v, g
        out.update({f"{tag}__eng_fit": eng, f"{tag}__raw_fit": raw, f"{tag}__vis_fit": vis, f"{tag}__Hr_fit": Hr})
    tmp = OUT.with_name(OUT.stem + ".tmp.npz")                   # atomic: a crash cannot leave a half-written OUT
    np.savez(tmp, **out)
    os.replace(tmp, OUT)
    print("rows", n, "R192 ok", int(ok.sum()))


if __name__ == "__main__":
    main()
