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


def work(job):
    s, sub = job
    c = np.load(DC.path(s, sub), allow_pickle=False)
    idx = EN.valid_rows(c)
    a = A.load(s, [sub])
    pos = {int(r): j for j, r in enumerate(a["row_index"])}
    net = FE.Mesh(R192)
    it = C.interpreter(EN.MODEL)
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    n = len(idx)
    lm_r = np.full((n, 478, 3), np.nan)
    lm_e = np.full((n, 478, 3), np.nan)
    for k, ii in enumerate(idx):
        j = pos.get(int(c["row_index"][ii]))
        if j is None:
            continue
        sim = G.Similarity(*c["sim"][ii])
        frame = G.render(A.read_src(a["set"], str(a["src"][j])), np.asarray(a["K"][j], np.float64), np.asarray(a["dist"][j], np.float64), sim)
        im = FE.i420_image(frame)
        roi = FE.track_roi(c["lm"][ii].astype(np.float64))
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
    return dict(s=s, sub=str(sub), lm_r=lm_r.astype(np.float32), lm_e=lm_e.astype(np.float32),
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
    with ProcessPoolExecutor(args.procs, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(work, jobs))
    z = np.load(F.OUT, allow_pickle=False)
    ri = np.concatenate([r["row_index"] for r in res])
    sb = np.concatenate([np.full(len(r["row_index"]), r["sub"]) for r in res])
    assert (ri == z["device__row_index"]).all() and (sb == z["device__subject"]).all()
    lm_r = np.concatenate([r["lm_r"] for r in res]).astype(np.float64)
    lm_e = np.concatenate([r["lm_e"] for r in res]).astype(np.float64)
    K = np.concatenate([r["K"] for r in res])
    n = len(ri)
    W, H = np.full(n, 640.0), np.full(n, 480.0)
    ok = np.isfinite(lm_r).all((1, 2)) & np.isfinite(lm_e).all((1, 2))
    mid = 0.5 * (lm_r[:, 33, :2] + lm_r[:, 263, :2]) * [640.0, 480.0]
    ray = np.full((n, 3), np.nan)
    ray[ok] = unit(np.stack([(mid[ok, 0] - K[ok, 2]) / K[ok, 0], (mid[ok, 1] - K[ok, 3]) / K[ok, 1], np.ones(ok.sum())], 1))
    R = np.full((n, 3, 3), np.nan)
    R[ok] = F.fits(lm_r[ok], W[ok], H[ok], K[ok] - np.array([0, 0, 0.5, 0.5]), ray[ok])
    out = dict(ok=ok, row_index=ri, subject=sb, ray_used=ray, Rfit=R, lm_r=lm_r.astype(np.float32), lm_e=lm_e.astype(np.float32))
    for tag, lm in (("en", lm_e), ("mesh", lm_r)):
        good = ok & np.isfinite(R).all((1, 2))
        eng = np.full((n, 2, 15), np.nan, np.float32)
        raw = np.full((n, 2, 58), np.nan, np.float32)
        vis = np.full((n, 2), np.nan, np.float32)
        Hr = np.full((n, 3, 3), np.nan)
        e, r_, v, g = F.features(lm[good], W[good], H[good], K[good], ray[good], R[good])
        eng[good], raw[good], vis[good], Hr[good] = e, r_, v, g["Hr"]
        out.update({f"{tag}__eng_fit": eng, f"{tag}__raw_fit": raw, f"{tag}__vis_fit": vis, f"{tag}__Hr_fit": Hr})
    np.savez(OUT, **out)
    print("rows", n, "R192 ok", int(ok.sum()))


if __name__ == "__main__":
    main()
