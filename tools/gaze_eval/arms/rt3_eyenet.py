"""Run-through 3, G1 eye-net line: the F4a eye network's points (E64m a16w8, host LiteRT, quantised) in place of the 256 mesh's eye,
lid and iris points, on the same device-path rows as rt3_feats.py (host device-path).

Per row of the device block (amendment-6 training-pool caches, valid and labelled rows, same order as rt3_feats.device_rows):
  frame   the protocol render of the cached row (geometry.render with the cached similarity), device Y plane (BT.601 full range),
          exactly tools/models/eye/build_data.py _row_val;
  crop    placed by the shipped 256 model's cached device-path landmarks (no R192 device-path cache exists for these rows):
          centre = corner midpoint, x along the corner line, side 2.3 x corner distance, 64 x 64 bilinear, right eye (33/133)
          mirrored (build_data.crop);
  points  the network's 21 points (16 contour in build_data.EYE_R / EYE_L order, iris centre, 4 iris edges sorted by angle) mapped
          back to the device frame; the 4 edges are given the mesh indices whose own edges sort to the same place (angle rule).
  z       the eye net has no depth: each point keeps the mesh's z of the same index (lids/corners device z tracks float z, scratch
          zcheck; the iris is used 2-D in rt3_feats).
Head R stays the mesh's rigid fit (relief 0.9, device__Rfit of feats.npz). Features: rt3_feats.features on the substituted landmarks.
Writes build_models/gaze/rt3/feats_eyenet.npz (device__eng_fit / raw_fit / vis_fit, pts_px, row keys) and a point-error check
against the float landmarks of the same rows (pair block), split by whether the subject was in the eye net's training data.

    .venv-models/bin/python -B -m tools.gaze_eval.arms.rt3_eyenet [--procs 12]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import rt3_feats as F

sys.path.insert(0, str(D.WT / "tools" / "models"))
sys.path.insert(0, str(D.WT / "tools" / "models" / "eye"))
import build_data as BD  # noqa: E402
import common as C  # noqa: E402

MODEL = D.WT / "build_models/eye/train/E64m/E64m_a16w8_minmax.tflite"
OUT = D.WT / "build_models/gaze/rt3/feats_eyenet.npz"
RES = D.WT / "tools/models/gaze/results/rt3/eyenet_points.json"
SIDES = (("R", 0), ("L", 1))          # build_data side -> rt3_feats eye index (eye0 = 33/133, eye1 = 263/362)
CACHE_KEYS = ("label", "flags", "feat", "head_R", "ray", "lm", "row_index", "sim", "lens")   # the cache members work() reads
ADAPTER_KEYS = ("row_index", "lm", "w", "h", "K", "dist", "src")                            # the A.load keys work() reads


def valid_rows(c):
    lab = c["label"].astype(np.float64)
    v = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(c["feat"]).all(1) & np.isfinite(c["head_R"]).all(1) \
        & np.isfinite(c["ray"]).all(1) & np.isfinite(lab).all(1) & np.isfinite(c["lm"]).all((1, 2))
    return np.flatnonzero(v)                                             # rt3_feats.device_rows mask


def to_frame(t, c, ex, w, mirror):
    ey = np.array([-ex[1], ex[0]])
    u = -t[:, 0] if mirror else t[:, 0]
    return c + (u[:, None] * ex + t[:, 1:2] * ey) * w


def edge_order(pts_crop):
    ang = np.arctan2(pts_crop[1:, 1] - pts_crop[0, 1], pts_crop[1:, 0] - pts_crop[0, 0])
    return np.argsort(np.mod(ang + np.pi / 4, 2 * np.pi))


def subject_rows(s, subs):
    """A.load once for these subjects of set s, split per subject: {sub: rows} with the keys work() reads (ADAPTER_KEYS + set).
    Every one of those keys is per row, so each subject's rows equal A.load(s, [sub]) row for row. One record read per set in
    the parent instead of one whole-record read (about 1.3 GB transient for LBW / SJTUgaze) per subject in every worker."""
    a = A.load(s, [str(x) for x in subs])
    sj = np.asarray(a["subject"]).astype(str)
    out = {}
    for sub in subs:
        m = sj == str(sub)
        out[str(sub)] = dict(set=a["set"], **{k: np.asarray(a[k])[m] for k in ADAPTER_KEYS})
    return out


def work(job):
    """job = (set, subject[, cache file or None[, rows or None]]): optional third item another cache file (default DC.path),
    optional fourth item the subject's adapter rows from subject_rows (default: A.load(set, [subject]) here).
    Returns dict(s, sub, lm, lm_mesh, lm_pair, K float64, pts float64, ok bool, row_index int64), one entry per valid cache row."""
    s, sub = job[:2]
    cpath = job[2] if len(job) > 2 and job[2] is not None else DC.path(s, sub)
    with np.load(cpath, allow_pickle=False) as z:          # each member read once (no lazy-archive indexing in the row loop)
        c = {k: z[k] for k in CACHE_KEYS}
    idx = valid_rows(c)
    a = job[3] if len(job) > 3 and job[3] is not None else A.load(s, [sub])
    pos = {int(r): j for j, r in enumerate(a["row_index"])}
    it = C.interpreter(MODEL)
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    n = len(idx)
    lm_mesh = c["lm"][idx].astype(np.float64)
    lm_new = lm_mesh.copy()
    lm_pair = np.full_like(lm_mesh, np.nan)
    pts = np.full((n, 2, 21, 2), np.nan)
    ok = np.zeros(n, bool)
    for k, ii in enumerate(idx):
        j = pos.get(int(c["row_index"][ii]))
        if j is None:
            continue
        sim = G.Similarity(*c["sim"][ii])
        if np.isfinite(a["lm"][j]).all():
            lm_pair[k] = G.device_landmarks(a["lm"][j], a["w"][j], a["h"][j], a["K"][j], a["dist"][j], sim)
        img = A.read_src(a["set"], str(a["src"][j]))
        yp = BD.y_of(G.render(img, np.asarray(a["K"][j], np.float64), np.asarray(a["dist"][j], np.float64), sim))
        dv = c["lm"][ii][:, :2].astype(np.float64) * [G.DEV_W, G.DEV_H] - 0.5     # mpgraph -> OpenCV pixel convention
        for side, e in SIDES:
            cc, ex, w = BD.eye_frame(dv, side)
            mirror = side == "R"
            im, _ = BD.crop(yp, cc, ex, w, mirror)
            it.set_tensor(di["index"], C.quantize_input(im[None, :, :, None].astype(np.float32) / 255.0, di))
            it.invoke()
            t = C.dequant(it.get_tensor(do["index"]), do).reshape(21, 2).astype(np.float64)
            fp = to_frame(t, cc, ex, w, mirror)
            pts[k, e] = fp
            cont = BD.EYE_R if side == "R" else BD.EYE_L
            iris = F.EYES[e]["iris"]
            new = np.empty((21, 2))
            new[:16] = fp[:16]
            new[16] = fp[16]
            mesh_crop = BD.to_crop_units(dv[iris], cc, ex, w, mirror)
            mo = edge_order(mesh_crop)                      # mesh edge index at sorted place q
            for q in range(4):
                new[17 + mo[q]] = fp[17 + q]
            ids = list(cont) + list(iris)
            lm_new[k, ids, 0] = (new[:, 0] + 0.5) / G.DEV_W
            lm_new[k, ids, 1] = (new[:, 1] + 0.5) / G.DEV_H
        ok[k] = True
    print("eyenet", s, sub, n, int(ok.sum()), flush=True)
    return dict(s=s, sub=str(sub), lm=lm_new, lm_mesh=lm_mesh, lm_pair=lm_pair, K=c["lens"][idx][:, :4].astype(np.float64), pts=pts,
                ok=ok, row_index=c["row_index"][idx].astype(np.int64))


def point_check(lm_mesh, lm_net, lm_pair, sets, subs, trained):
    """Iris-centre and lid errors against the float landmarks of the same rows, in true (float) eye widths."""
    out = {}
    for name, lm in (("mesh", lm_mesh), ("eyenet", lm_net)):
        px = lambda L: L[..., :2] * [640.0, 480.0]  # noqa: E731
        P, T = px(lm), px(lm_pair)
        rows = {}
        for e in F.EYES:
            w = np.linalg.norm(T[:, e["outer"]] - T[:, e["inner"]], axis=-1)
            ir = np.linalg.norm(P[:, e["iris"][0]] - T[:, e["iris"][0]], axis=-1) / w
            up = np.linalg.norm(P[:, e["upper"]] - T[:, e["upper"]], axis=-1).mean(1) / w
            lo = np.linalg.norm(P[:, e["lower"]] - T[:, e["lower"]], axis=-1).mean(1) / w
            for k, v in (("iris", ir), ("upper", up), ("lower", lo)):
                rows.setdefault(k, []).append(v)
        res = {}
        for s in np.unique(sets):
            for tr in (True, False):
                m = (sets == s) & (trained == tr)
                vals = {k: np.concatenate([x[m] for x in v]) for k, v in rows.items()}
                fin = np.isfinite(vals["iris"])
                if fin.sum():
                    res[f"{s}|{'eyenet_train' if tr else 'not_eyenet_train'}"] = {
                        k: round(float(np.nanmedian(x)), 4) for k, x in vals.items()} | {"eyes": int(fin.sum())}
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--only", default="", help="set:subject timing run, nothing written")
    args = ap.parse_args()
    p = load_protocol()
    jobs = [(s, str(sub)) for s, sub, _ in DC.plan(p)]
    if args.only:
        r = work(tuple(args.only.split(":")))
        print("rows", len(r["ok"]), "ok", int(r["ok"].sum()))
        return
    with np.load(F.OUT, allow_pickle=False) as z:          # each member read once
        ri0, sb0, st0 = z["device__row_index"], z["device__subject"], z["device__set"]
        ray, Rfit, eng0 = z["device__ray_used"], z["device__Rfit"], z["device__eng_fit"]
    n0 = len(ri0)
    # worker results go straight into preallocated arrays in job order (no list of all results, no concatenation copies);
    # lm_mesh is the cache's float32 lm, so float32 storage is exact
    lm = np.empty((n0, 478, 3))
    lm_mesh = np.empty((n0, 478, 3), np.float32)
    lm_pair = np.empty((n0, 478, 3))
    pts = np.empty((n0, 2, 21, 2))
    K = np.empty((n0, 4))
    ok = np.empty(n0, bool)
    ri = np.empty(n0, np.int64)
    sbl, stl = [], []
    o = 0

    def put(r):
        nonlocal o
        m = len(r["ok"])
        if not m:
            return
        assert o + m <= n0, "row order differs from feats.npz"
        sl = slice(o, o + m)
        lm[sl], lm_pair[sl], pts[sl], K[sl], ok[sl], ri[sl] = r["lm"], r["lm_pair"], r["pts"], r["K"], r["ok"], r["row_index"]
        lm_mesh[sl] = r["lm_mesh"]
        assert np.array_equal(lm_mesh[sl], r["lm_mesh"], equal_nan=True)
        sbl.append(np.full(m, r["sub"]))
        stl.append(np.full(m, r["s"]))
        o += m

    # adapter rows read once per set in the parent (subject_rows), at most 2 x procs jobs in flight, results merged in job order
    pending = deque()
    with ProcessPoolExecutor(args.procs, mp_context=get_context("spawn")) as ex:
        for s, grp in itertools.groupby(jobs, key=lambda j: j[0]):
            subs = [sub for _, sub in grp]
            rows = subject_rows(s, subs)
            for sub in subs:
                pending.append(ex.submit(work, (s, sub, None, rows.pop(sub))))
                while len(pending) > 2 * args.procs:
                    put(pending.popleft().result())
            del rows
        while pending:
            put(pending.popleft().result())
    sb = np.concatenate(sbl)
    st = np.concatenate(stl)
    del sbl, stl
    assert o == n0 and (ri == ri0).all() and (sb == sb0).all() and (st == st0).all(), "row order differs from feats.npz"
    # features on the substituted landmarks; head from the mesh's own rigid fit
    n = len(lm)
    W, Hh = np.full(n, 640.0), np.full(n, 480.0)
    good = ok & np.isfinite(Rfit).all((1, 2)) & np.isfinite(lm).all((1, 2))
    eng = np.full((n, 2, 15), np.nan, np.float32)
    raw = np.full((n, 2, 58), np.nan, np.float32)
    vis = np.full((n, 2), np.nan, np.float32)
    e, r, v, _ = F.features(lm[good], W[good], Hh[good], K[good], ray[good], Rfit[good])
    eng[good], raw[good], vis[good] = e, r, v
    # sanity: features of the mesh's own points through the same call equal feats.npz
    e0, _, _, _ = F.features(lm_mesh[good][:500].astype(np.float64), W[:500], Hh[:500], K[good][:500], ray[good][:500],
                             Rfit[good][:500])
    same = float(np.nanmax(np.abs(e0 - eng0[good][:500])))
    trained = np.zeros(n, bool)
    for s in np.unique(st):
        tf = set(p["sets"][s]["subjects"]["train_fit"]) if s in BD.TRAIN_SETS else set()
        trained |= (st == s) & np.isin(sb, list(tf))
    chk = point_check(lm_mesh, lm, lm_pair, st, sb, trained)
    np.savez(OUT, device__eng_fit=eng, device__raw_fit=raw, device__vis_fit=vis, pts_px=pts.astype(np.float32), ok=ok,
             row_index=ri, subject=sb, set=st, eyenet_train_subject=trained)
    info = dict(label="host device-path; eye net E64m a16w8 (host LiteRT), crops placed by the shipped 256 device-path landmarks; "
                      "point errors against the float FaceLandmarker landmarks of the same rows in the same device frame, median, "
                      "true eye widths",
                rows=int(n), rows_ok=int(ok.sum()), feature_check_max_abs=same, points=chk,
                eyenet_train_rows=int(trained.sum()))
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
