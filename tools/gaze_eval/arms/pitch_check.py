"""LBW pitch checks (orchestrator request after the hybrid v1 partial). Existing predictions only, no fitting.

(a) Label pitch spread per set: SD, p5, p95 of the label pitch, and the same after removing each subject's mean (within-driver).
(b) LBW CV rows binned by the label pitch relative to the driver's own mean label pitch (< -15, -15..-5, -5..5, > 5 deg;
    negative = looking down, pitch = asin(-g_y) in the camera frame, y down). Per bin: frame count, mean relative label pitch, and
    each model's mean predicted pitch relative to that driver's mean predicted pitch. Models: shipped (float), ridge V6, hybrid v1,
    hybrid v2 when its predictions exist. The same rows for every model (finite prediction from all of them).
(c) Downward-pitch table (orchestrator, for the M5 looking-down and phone-in-lap rules) on MPIIFaceGaze, Gaze4HRI, MobilePoG and
    RGBDGaze: every labelled frame of the non-sealed pool subjects, binned by label pitch relative to the subject's mean label pitch
    (< -30, -30..-20, -20..-10, -10..0, > 0). Per bin: frames, subjects, label mean (absolute and relative), and per model the share
    of frames with a valid gaze and, over its valid frames, the mean label and mean predicted pitch (absolute and relative to the
    subject's mean predicted pitch). Float CV predictions: valid = the float face/landmark path produced the row (pool row) and a
    finite prediction, identical for every float model (no eyelid / iris validity flag on the float path).
    Any predictions file can be scored: --preds name=path.npz, either pool-aligned (key cv) or a generic file with arrays set,
    row_index, pred (N x 3, camera frame) and valid (bool), e.g. the final model on the device path.
Label: host float (CV predictions, PROTOCOL 12.1) unless a --preds file says otherwise. Writes
tools/models/gaze/results/a3/pitch_check.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from tools.gaze_eval import load_protocol

from tools.gaze_eval import geometry as G
from tools.gaze_eval.arms import data as D

OUT = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3/pitch_check.json"
BINS = ((-90.0, -15.0, "lt_-15"), (-15.0, -5.0, "-15_to_-5"), (-5.0, 5.0, "-5_to_5"), (5.0, 90.0, "gt_5"))
MODELS = {"ridge_v6": "preds_ridge_v6.npz", "hybrid_v1": "preds_arm_d.npz", "hybrid_v2": "preds_arm_d2.npz"}


def _rel(v, sub):
    out = np.full(len(v), np.nan)
    for s in np.unique(sub):
        m = sub == s
        out[m] = v[m] - v[m].mean()
    return out


DOWN_SETS = ("mpiifacegaze", "gaze4hri", "mobilepog", "rgbdgaze")
DOWN_BINS = ((-180.0, -30.0, "lt_-30"), (-30.0, -20.0, "-30_to_-20"), (-20.0, -10.0, "-20_to_-10"), (-10.0, 0.0, "-10_to_0"),
             (0.0, 180.0, "gt_0"))


def _labelled_frames(s, p):
    """All labelled frames of the pool subjects of one set: subject, row_index, label (camera frame)."""
    keys = list(D.LABEL_KEYS.get(s, ("gaze_cam",)))
    rec, _ = D.R.load_record(D.RECORDS[s], keys, roles=("open", "tune", "train"))
    subj = np.array([D.norm_id(s, x) for x in rec["subject"]])
    assert not (set(subj.tolist()) & set(p["sets"][s]["subjects"]["sealed"])), f"{s}: sealed subject loaded"
    g = D._labels(s, rec)
    ok = np.isin(subj, list(p["sets"][s]["subjects"]["train_pool"])) & np.isfinite(g).all(1)
    return subj[ok], rec["row_index"][ok].astype(np.int64), g[ok]


def _join(rix_all, rix, pred, valid):
    order = np.argsort(rix)
    pos = np.clip(np.searchsorted(rix[order], rix_all), 0, max(len(rix) - 1, 0))
    hit = (rix[order][pos] == rix_all) if len(rix) else np.zeros(len(rix_all), bool)
    out = np.full((len(rix_all), 3), np.nan)
    v = np.zeros(len(rix_all), bool)
    out[hit] = pred[order][pos[hit]]
    v[hit] = valid[order][pos[hit]]
    return out, v & np.isfinite(out).all(1)


def down_table(d, sources, p, sets=DOWN_SETS, universe=None):
    """sources: {name: callable(set) -> (row_index, pred, valid)}; universe: {set: row indices} limits the frames (device rows)."""
    res = {}
    for s in sets:
        sub, rix, g = _labelled_frames(s, p)
        if universe is not None:
            k = np.isin(rix, universe.get(s, []))
            sub, rix, g = sub[k], rix[k], g[k]
        lp = G.yaw_pitch_deg(g)[1]
        lrel = _rel(lp, sub)
        preds = {k: _join(rix, *f(s)) for k, f in sources.items()}
        out = {}
        for k, (pr, v) in preds.items():
            pp = np.full(len(rix), np.nan)
            pp[v] = G.yaw_pitch_deg(pr[v])[1]
            prel = np.full(len(rix), np.nan)
            for u in np.unique(sub):
                m = (sub == u) & v
                if m.any():
                    prel[m] = pp[m] - pp[m].mean()
            preds[k] = (pp, prel, v)
        for lo, hi, name in DOWN_BINS:
            b = (lrel >= lo) & (lrel < hi)
            row = dict(frames=int(b.sum()), subjects=int(len(np.unique(sub[b]))),
                       label_mean=float(lp[b].mean()) if b.any() else None, label_rel_mean=float(lrel[b].mean()) if b.any() else None)
            for k, (pp, prel, v) in preds.items():
                bv = b & v
                row[k] = dict(valid_share=float(bv.sum() / max(b.sum(), 1)), valid_frames=int(bv.sum()),
                              label_mean_valid=float(lp[bv].mean()) if bv.any() else None,
                              pred_mean=float(pp[bv].mean()) if bv.any() else None,
                              label_rel_mean_valid=float(lrel[bv].mean()) if bv.any() else None,
                              pred_rel_mean=float(prel[bv].mean()) if bv.any() else None)
            out[name] = row
        res[s] = dict(labelled_frames=int(len(rix)), subjects=int(len(np.unique(sub))), bins=out)
    return res


def _pool_source(d, arr):
    def f(s):
        m = d["set"] == s
        return d["row_index"][m], arr[m].astype(np.float64), np.isfinite(arr[m]).all(1)
    return f


def _file_source(path):
    z = np.load(path)
    if "cv" in z.files:
        return None, z["cv"]
    def f(s):
        m = z["set"].astype(str) == s
        return z["row_index"][m].astype(np.int64), z["pred"][m].astype(np.float64), z["valid"][m].astype(bool)
    return f, None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", action="append", default=[], help="name=path.npz (pool-aligned with key cv, or set/row_index/pred/valid)")
    ap.add_argument("--label", default="host float")
    ap.add_argument("--sets", default=",".join(DOWN_SETS))
    ap.add_argument("--restrict", action="store_true", help="only frames present in the generic --preds files (device rows)")
    ap.add_argument("--out", default=str(RES))
    a = ap.parse_args(argv)
    proto = load_protocol()
    d, _ = D.load_pool()
    lab = d["label"].astype(np.float64)
    res = dict(what=__doc__.split("\n")[0], label="host float", pitch_convention="asin(-g_y), camera frame, negative = down",
               spread={}, lbw_bins={})
    for s in D.TRAIN_SETS:
        m = (d["set"] == s) & np.isfinite(lab).all(1)
        lp = G.yaw_pitch_deg(lab[m])[1]
        rel = _rel(lp, d["subject"][m].astype(str))
        res["spread"][s] = dict(frames=int(m.sum()), subjects=int(len(np.unique(d["subject"][m]))), sd=float(lp.std()),
                                p5=float(np.percentile(lp, 5)), p95=float(np.percentile(lp, 95)), within_driver_sd=float(rel.std()),
                                within_p5=float(np.percentile(rel, 5)), within_p95=float(np.percentile(rel, 95)))
    m = d["set"] == "lbw"
    preds = {"shipped": D.shipped_float("lbw", d["row_index"][m])}
    for k, f in MODELS.items():
        if (OUT / f).exists():
            preds[k] = np.load(OUT / f)["cv"][m].astype(np.float64)
    ok = np.isfinite(lab[m]).all(1)
    for p in preds.values():
        ok &= np.isfinite(p).all(1)
    sub = d["subject"][m][ok].astype(str)
    lrel = _rel(G.yaw_pitch_deg(lab[m][ok])[1], sub)
    prel = {k: _rel(G.yaw_pitch_deg(p[ok])[1], sub) for k, p in preds.items()}
    res["lbw_rows"] = int(ok.sum())
    for lo, hi, name in BINS:
        b = (lrel >= lo) & (lrel < hi)
        res["lbw_bins"][name] = dict(frames=int(b.sum()), drivers=int(len(np.unique(sub[b]))), mean_label_rel=float(lrel[b].mean()),
                                     **{f"mean_pred_rel_{k}": float(v[b].mean()) for k, v in prel.items()})
    res["models"] = sorted(preds)
    ship = np.full((len(d["F"]), 3), np.nan)
    for s in D.TRAIN_SETS:
        m = d["set"] == s
        ship[m] = D.shipped_float(s, d["row_index"][m])
    sources = {"shipped": _pool_source(d, ship)}
    for k, f in MODELS.items():
        if (OUT / f).exists():
            sources[k] = _pool_source(d, np.load(OUT / f)["cv"])
    universe = {} if a.restrict else None
    for spec in a.preds:
        k, path = spec.split("=", 1)
        f, arr = _file_source(path)
        sources[k] = f or _pool_source(d, arr)
        if a.restrict and f is not None:
            z = np.load(path)
            for s in np.unique(z["set"].astype(str)):
                universe[s] = np.union1d(universe.get(s, []), z["row_index"][z["set"].astype(str) == s]).astype(np.int64)
    res["down_bins"] = dict(label=a.label, sets=down_table(d, sources, proto, a.sets.split(","), universe), restricted_to_file_rows=a.restrict, models=sorted(sources),
                            note="bins: label pitch relative to the subject's mean label pitch; valid = the model's own validity "
                                 "(float CV: the float face path produced the row and the prediction is finite)")
    from pathlib import Path
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["down_bins"]["sets"], indent=1)[:200])


if __name__ == "__main__":
    main()
