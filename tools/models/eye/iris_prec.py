#!/usr/bin/env python3
"""Precision arm (rt3): how much of the eye net's iris error is its float teacher's label noise? Columbia, all 56 non-sealed
subjects, against the classical limbus fit (iris_fit.py, build_models/eye/irisfit/columbia_all.npz).

render: each Columbia row is rendered at the pool_k device-path cache's protocol similarity (configuration C, the shipped 256
mesh; build_models/gaze/devpath/pool_k), 64 px eye crops are cut as build_data.py does, placed (lab) by the teacher's corners and
(dev) by the shipped mesh's corners; the teacher's iris, the limbus-fit centre (mapped with the same undistortion + similarity)
and the mesh's iris are stored in the true eye frame (teacher corners; eye widths, mirrored so both eyes look like the left one,
image down = +v).

measure: eye-net iris centres on both crop placements (host quantised a16w8): out-of-fold with the cross-fitted nets
(build_models/eye/train_cf/fold<k>, folds.json), and the single all-subject net (in-sample except the 2 validation subjects).
Errors vs the limbus fit in eye widths (median, p90): raw, minus the global median offset, minus the per-subject-eye median
offset. Noise-equivalent pitch: within subject-eye-P OLS of iris v on [V+, V-, H, H^2]; pooled residual SD divided by the mean
|V slope| (eye widths per deg), in degrees. Share of the student's v error the teacher explains: 1 - var(student - teacher) /
var(student - fit), per-subject-eye offsets removed; a three-cornered hat on the v residuals checks which reference is noisier.
Predictions go to build_models/eye/prec/preds.npz (--reuse re-scores them).

    .venv-models/bin/python -B tools/models/eye/iris_prec.py render --out build_models/eye/prec/columbia.npz
    .venv-models/bin/python -B tools/models/eye/iris_prec.py measure --data build_models/eye/prec/columbia.npz
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(WT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WT / "tools" / "models"))
from tools.gaze_eval import adapters as A  # noqa: E402
from tools.gaze_eval import geometry as G  # noqa: E402
from build_data import crop, eye_frame, iris_of, to_crop_units, y_of, subjects_of  # noqa: E402

CACHE = WT / "build_models/gaze/devpath/pool_k/columbia"
FIT = WT / "build_models/eye/irisfit/columbia_all.npz"
GEOM = 0.00611
_D = {}


def _init():
    z = np.load(FIT, allow_pickle=False)
    _D["fit"] = {(str(s), int(r)): (c, o) for s, r, c, o in zip(z["subject"], z["row_index"], z["centre"], z["ok"])}


def _subject(s):
    d = A.load("columbia", [s])
    z = np.load(CACHE / f"{s}.npz", allow_pickle=False)
    rmap = {int(r): i for i, r in enumerate(d["row_index"])}
    out = []
    for j in range(len(z["row_index"])):
        i = rmap.get(int(z["row_index"][j]))
        dev = z["lm"][j]
        if i is None or not np.isfinite(d["lm"][i][:, :2]).all() or not np.isfinite(dev[:, :2]).all() or not z["frame_ok"][j]:
            continue
        K, dist = np.asarray(d["K"][i], np.float64), np.asarray(d["dist"][i], np.float64)
        w, h = int(d["w"][i]), int(d["h"][i])
        sim = G.Similarity(*[float(v) for v in z["sim"][j]])
        yp = y_of(G.render(A.read_src("columbia", str(d["src"][i])), K, dist, sim))
        lm_px = sim.apply(G.undistort_px(d["lm"][i][:, :2].astype(np.float64) * [w, h], K, dist))
        dv_px = dev[:, :2].astype(np.float64) * [G.DEV_W, G.DEV_H] - 0.5
        fc, fo = _D["fit"].get((s, int(d["row_index"][i])), (np.full((2, 2), np.nan), np.zeros(2, bool)))
        P, V, H = (float(v) for v in re.search(r"_(-?\d+)P_(-?\d+)V_(-?\d+)H", str(d["src"][i])).groups())
        for k, side in enumerate(("R", "L")):
            mir = side == "R"
            c, ex, ew = eye_frame(lm_px, side)
            cd, exd, wd = eye_frame(dv_px, side)
            fpx = sim.apply(G.undistort_px(fc[k][None] * [w, h], K, dist))[0] if fo[k] else np.full(2, np.nan)
            out.append(dict(
                x_lab=crop(yp, c, ex, ew, mir)[0], x_dev=crop(yp, cd, exd, wd, mir)[0],
                teach=to_crop_units(iris_of(lm_px, side)[0], c, ex, ew, mir),
                fit=to_crop_units(fpx, c, ex, ew, mir), fit_ok=bool(fo[k]),
                mesh=to_crop_units(iris_of(dv_px, side)[0], c, ex, ew, mir),
                frame=np.r_[c, ex, ew], dframe=np.r_[cd, exd, wd],
                sub=s, side=side, P=P, V=V, H=H, iod=float(np.linalg.norm(lm_px[33] - lm_px[263]))))
    return out


def render(out: Path, procs: int):
    subs = sorted(set(map(str, subjects_of("columbia", "train") + subjects_of("columbia", "validation"))))
    with Pool(procs, initializer=_init) as pool:
        rows = [r for rr in pool.imap(_subject, subs) for r in rr]
    keys = rows[0].keys()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.array([r[k] for r in rows]) for k in keys})
    print(len(rows), "eyes,", len(subs), "subjects ->", out)


def back_to_true(p, dframe, frame, side):
    """Crop units of the dev-placed crop -> true eye frame units."""
    cd, exd, wd = dframe[:2], dframe[2:4], dframe[4]
    c, ex, w = frame[:2], frame[2:4], frame[4]
    mir = side == "R"
    u = -p[..., 0] if mir else p[..., 0]
    eyd = np.array([-exd[1], exd[0]])
    px = cd + (u[..., None] * exd + p[..., 1:2] * eyd) * wd
    return to_crop_units(px, c, ex, w, mir)


def nep(v, z, sel):
    """Noise-equivalent pitch (deg) and V response (fraction of geometric), within subject-eye-P."""
    grp = np.char.add(np.char.add(z["sub"], z["side"]), z["P"].astype(str))[sel]
    X = np.c_[np.maximum(z["V"], 0), np.minimum(z["V"], 0), z["H"], z["H"] ** 2][sel].astype(float)
    y = v[sel].astype(float).copy()
    ng = 0
    for g in np.unique(grp):
        m = grp == g
        X[m] -= X[m].mean(0)
        y[m] -= y[m].mean()
        ng += 1
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    sd = float(np.sqrt((r ** 2).sum() / (len(y) - ng - X.shape[1])))
    slope = float(-(b[0] + b[1]) / 2)
    return {"resid_sd_eye_widths": round(sd, 4), "v_up_frac_geom": round(-b[0] / GEOM, 3), "v_down_frac_geom": round(-b[1] / GEOM, 3),
            "nep_deg": round(sd / slope, 2) if slope > 0 else None, "rows": int(sel.sum())}


def err_stats(a, b, z, sel):
    d = (a - b)[sel]
    key = np.char.add(z["sub"], z["side"])[sel]
    dg = d - np.median(d, 0)
    ds = d.copy()
    for k in np.unique(key):
        m = key == k
        ds[m] -= np.median(d[m], 0)
    f = lambda e: {"median": round(float(np.median(e)), 4), "p90": round(float(np.percentile(e, 90)), 4)}  # noqa: E731
    return {"offset_uv": [round(float(x), 4) for x in np.median(d, 0)],
            "raw_2d": f(np.linalg.norm(d, axis=1)), "global_offset_removed_2d": f(np.linalg.norm(dg, axis=1)),
            "subject_eye_offset_removed_2d": f(np.linalg.norm(ds, axis=1)),
            "subject_eye_offset_removed_v": f(np.abs(ds[:, 1])), "n": int(sel.sum())}


PREDS = WT / "build_models/eye/prec/preds.npz"


def hat(z, pred, ok):
    """Three-cornered hat on the within subject-eye-P residuals of iris v (after V+, V-, H, H^2): each source's independent
    error SD (eye widths), assuming pairwise independent errors (the net and the mesh learned from the teacher, so their
    triples with the teacher are biased)."""
    import itertools
    grp = np.char.add(np.char.add(z["sub"], z["side"]), z["P"].astype(str))[ok]
    X = np.c_[np.maximum(z["V"], 0), np.minimum(z["V"], 0), z["H"], z["H"] ** 2][ok].astype(float)
    for g in np.unique(grp):
        m = grp == g
        X[m] -= X[m].mean(0)

    def resid(v):
        y = v[ok].astype(float).copy()
        for g in np.unique(grp):
            m = grp == g
            y[m] -= y[m].mean()
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    R = {"teacher": resid(z["teach"][:, 1]), "fit": resid(z["fit"][:, 1]), "mesh": resid(z["mesh"][:, 1]),
         "net_oof": resid(pred["net_oof_lab"][:, 1])}
    v = lambda a, b: float(np.var(R[a] - R[b]))  # noqa: E731
    out = {"resid_sd": {k: round(float(np.std(r)), 4) for k, r in R.items()}}
    for a, b, c in itertools.combinations(R, 3):
        s = (0.5 * (v(a, b) + v(a, c) - v(b, c)), 0.5 * (v(a, b) + v(b, c) - v(a, c)), 0.5 * (v(a, c) + v(b, c) - v(a, b)))
        out[f"{a}/{b}/{c}"] = [round(float(np.sign(x) * np.sqrt(abs(x))), 4) for x in s]
    return out


def measure(data: Path, out: Path, extra: list[str], reuse: bool):
    import train_eye as T
    z = dict(np.load(data, allow_pickle=False))
    n = len(z["sub"])
    folds = json.loads((WT / "build_models/eye/train_cf/folds.json").read_text())["subject_fold"]
    fold = np.array([folds[f"columbia:{s}"] for s in z["sub"]])
    pred = {}
    if reuse:
        pz = np.load(PREDS, allow_pickle=False)
        pred = {k: pz[k] for k in pz.files if k not in ("sub", "side", "fold")}
        have = [k for k in range(5) if np.isfinite(pred["net_oof_lab"][fold == k]).all()]

    def run(path, rows):
        pl = T.run_tflite(path, z["x_lab"][rows]).reshape(-1, 21, 2)[:, 16]
        pd = T.run_tflite(path, z["x_dev"][rows]).reshape(-1, 21, 2)[:, 16]
        pd = np.array([back_to_true(p, df, fr, sd) for p, df, fr, sd in zip(pd, z["dframe"][rows], z["frame"][rows], z["side"][rows])])
        return pl, pd

    oof_l, oof_d = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    have = [] if not reuse else have
    for k in ([] if reuse else range(5)):
        f = WT / f"build_models/eye/train_cf/fold{k}/E64m/E64m_a16w8_minmax.tflite"
        if not f.exists():
            print("fold", k, "missing", flush=True)
            continue
        m = fold == k
        oof_l[m], oof_d[m] = run(f, np.flatnonzero(m))
        have.append(k)
    if not reuse:
        pred["net_oof_lab"], pred["net_oof_dev"] = oof_l, oof_d
        pred["net_all_lab"], pred["net_all_dev"] = run(WT / "build_models/eye/train/E64m/E64m_a16w8_minmax.tflite", np.arange(n))
    for e in extra:                      # name=path of another a16w8 net, evaluated out-of-fold if a {k} pattern
        name, path = e.split("=", 1)
        if "{k}" in path:
            pl, pdv = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
            for k in have:
                m = fold == k
                if Path(path.format(k=k)).exists():
                    pl[m], pdv[m] = run(Path(path.format(k=k)), np.flatnonzero(m))
            pred[f"{name}_lab"], pred[f"{name}_dev"] = pl, pdv
        else:
            pred[f"{name}_lab"], pred[f"{name}_dev"] = run(Path(path), np.arange(n))
    if not reuse or extra:
        np.savez_compressed(PREDS, **pred, sub=z["sub"], side=z["side"], fold=fold)

    ok = z["fit_ok"] & np.isfinite(pred["net_oof_lab"]).all(1)
    val = np.isin(z["sub"], list(map(str, subjects_of("columbia", "validation"))))
    src = {"teacher (host float, FaceLandmarker on the quarter-res original)": z["teach"],
           "limbus fit (host float, 2592 px original)": z["fit"],
           "shipped 256 mesh (host device-path, pool_k C)": z["mesh"]}
    for k, v in pred.items():
        src[f"{k} (host quantised a16w8)"] = v
    rep = {"what": "iris precision arm, Columbia (iris_prec.py)", "folds_available": have, "eyes": n,
           "eyes_fit_ok_and_oof": int(ok.sum()), "iod_px_median": round(float(np.median(z["iod"])), 1),
           "units": "true eye widths (teacher corner distance), device-frame protocol render", "vs_limbus_fit": {}, "vs_teacher": {},
           "nep_all_eyes_fit_ok": {}, "validation_subjects_0011_0012": {}}
    for k, v in src.items():
        if not k.startswith("limbus"):
            rep["vs_limbus_fit"][k] = err_stats(v, z["fit"], z, ok)
        if not k.startswith("teacher"):
            rep["vs_teacher"][k] = err_stats(v, z["teach"], z, ok)
        rep["nep_all_eyes_fit_ok"][k] = nep(v[:, 1], z, ok & np.isfinite(v).all(1))
        rep["validation_subjects_0011_0012"][k] = nep(v[:, 1], z, ok & val & np.isfinite(v).all(1))
    # share of the student's (out-of-fold, label-placed) error that the teacher's label error explains, v component, per-subject-eye
    # offsets removed: 1 - var(student - teacher) / var(student - fit)
    def var_s(a, b):
        d = (a - b)[ok][:, 1]
        key = np.char.add(z["sub"], z["side"])[ok]
        for kk in np.unique(key):
            m = key == kk
            d[m] -= d[m].mean()
        return float(np.var(d))
    for tag in ("net_oof_lab", "net_oof_dev"):
        a, b, t = var_s(pred[tag], z["teach"]), var_s(pred[tag], z["fit"]), var_s(z["teach"], z["fit"])
        rep[f"share_{tag}"] = {"var_student_minus_teacher": round(a, 6), "var_student_minus_fit": round(b, 6),
                               "var_teacher_minus_fit": round(t, 6), "share_1_minus_ratio": round(1 - a / b, 3),
                               "corr_(s-t)_(t-f)": round(float((b - a - t) / (2 * np.sqrt(a * t))), 3)}
    rep["three_cornered_hat_v"] = hat(z, pred, ok)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["render", "measure"])
    ap.add_argument("--out", default=str(WT / "build_models/eye/prec/columbia.npz"))
    ap.add_argument("--data", default=str(WT / "build_models/eye/prec/columbia.npz"))
    ap.add_argument("--res", default=str(HERE / "results/iris_prec_columbia.json"))
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--reuse", action="store_true", help="measure: reuse build_models/eye/prec/preds.npz, run only --extra nets")
    a = ap.parse_args()
    if a.which == "render":
        render(Path(a.out), a.procs)
    else:
        measure(Path(a.data), Path(a.res), a.extra, a.reuse)
    return 0


if __name__ == "__main__":
    sys.exit(main())
