"""G5 lid repair: a small fitted map, per eye, from what the F4 path measures (merged-point EAR a, lm_mesh EAR m, mesh eye
width w px) to the float landmarker's EAR recorded on the same frame (tune data only; stored fields; no network).

Forms (one map for both eyes): P2 = quadratic in (a, m), 6 parameters; P2W = P2 + (1, a, m) x ln w, 9 parameters;
BIL = bilinear table on an 11 x 11 grid over a, m in [0, 0.5] (121 values, second-difference ridge). Weighted least squares,
rows inside a recorded closure (ref_closed) weight CLOSED_W. Driver-grouped CV: 5 folds over drivers (LBW subjects and
100-Driver P-ids, each dataset dealt round-robin), every row predicted by the fold's map that never saw its driver; then one
all-tune map. Output: build_engine/g5/earmap_<form>.npz, keys '<stream>__cv' and '<stream>__all' (n, 2) lids.

    .venv/bin/python -B -m tools.gaze_eval.g5_earmap
"""
from __future__ import annotations

import json
import os

import numpy as np

from tools.gaze_eval import g5_engine as GE
from tools.gaze_eval import g5_fullchan as F

CLOSED_W = 5.0
KN = np.linspace(0.0, 0.5, 11)
FORMS = ("P2", "P2W", "BIL")
NPAR = dict(P2=6, P2W=9, BIL=121)


def load():
    from dms import streams as S
    rows = {}
    for name in GE.STREAM_NAMES:
        d = S.load(S.STREAMS / f"{name}.npz")
        with np.load(F.built_path(name), allow_pickle=False) as z:
            b = {k: z[k] for k in ("cov", "kind", "lid", "lid_mesh", "eye_w_mesh")}
        if name == "lbw_tune":
            drv = {int(x[0]): "lbw:" + str(x[2]) for x in d["meta"]["drives"]}
        else:
            drv = {int(u[0]): "d100:" + u[1].split("|")[0] for u in d["meta"]["units"]}
        grp = np.array([drv.get(int(s), "?") for s in d["stream"]])
        face = b["cov"] & (b["kind"] == 1) & (d["kind"] == 1)
        rows[name] = dict(a=b["lid"], m=b["lid_mesh"], w=b["eye_w_mesh"], y=d["lid"], face=face, grp=grp, closed=d["ref_closed"].astype(bool),
                          t=d["t"], sid=d["stream"], cov=b["cov"])
    return rows


def design(form, a, m, w):
    a, m = np.clip(a, 0.0, 0.5), np.clip(m, 0.0, 0.5)
    if form in ("P2", "P2W"):
        X = [np.ones_like(a), a, m, a * a, a * m, m * m]
        if form == "P2W":
            lw = np.log(np.clip(w, 5.0, 200.0))
            X += [lw, a * lw, m * lw]
        return np.stack(X, 1)
    # bilinear hat functions on KN x KN
    h = KN[1] - KN[0]
    ia, im = np.clip(((a - KN[0]) / h).astype(int), 0, len(KN) - 2), np.clip(((m - KN[0]) / h).astype(int), 0, len(KN) - 2)
    fa, fm = (a - KN[ia]) / h, (m - KN[im]) / h
    idx, wv = [], []
    for da, wa in ((0, 1 - fa), (1, fa)):
        for dm, wm in ((0, 1 - fm), (1, fm)):
            idx.append((ia + da) * len(KN) + (im + dm))
            wv.append(wa * wm)
    return np.stack(idx, 1), np.stack(wv, 1)          # sparse: 4 grid values per row


def fit(form, a, m, w, y, wt):
    if form == "BIL":
        idx, wv = design(form, a, m, w)
        n2 = len(KN) ** 2
        A = np.zeros((n2, n2))
        rhs = np.zeros(n2)
        for i in range(4):
            rhs += np.bincount(idx[:, i], wv[:, i] * wt * y, n2)
            for j in range(4):
                A += np.bincount(idx[:, i] * n2 + idx[:, j], wv[:, i] * wv[:, j] * wt, n2 * n2).reshape(n2, n2)
    else:
        X = design(form, a, m, w)
        Xw = X * np.sqrt(wt)[:, None]
        A = Xw.T @ Xw
        rhs = Xw.T @ (y * np.sqrt(wt))
    if form == "BIL":
        n = len(KN)
        D = []
        for i in range(n):
            for j in range(n):
                for (di, dj) in ((1, 0), (0, 1)):
                    if i + 2 * di < n and j + 2 * dj < n:
                        row = np.zeros(n * n)
                        row[i * n + j] += 1; row[(i + di) * n + j + dj] -= 2; row[(i + 2 * di) * n + j + 2 * dj] += 1
                        D.append(row)
        D = np.array(D)
        A = A + 1e-3 * wt.sum() * D.T @ D / len(KN) ** 2
    else:
        A = A + 1e-6 * np.eye(len(A))
    return np.linalg.solve(A, rhs)


def predict(form, coef, a, m, w):
    out = np.full(a.shape, np.nan)
    ok = np.isfinite(a) & np.isfinite(m) & (a > 0) & (m > 0) & (np.isfinite(w) if form == "P2W" else True)
    if ok.any():
        if form == "BIL":
            idx, wv = design(form, a[ok], m[ok], w[ok])
            out[ok] = np.clip((coef[idx] * wv).sum(1), 0.01, 0.6)
        else:
            out[ok] = np.clip(design(form, a[ok], m[ok], w[ok]) @ coef, 0.01, 0.6)
    return out


def stack(rows):
    cols = {k: [] for k in ("a", "m", "w", "y", "closed", "grp")}
    for name, r in rows.items():
        for e in (0, 1):
            ok = r["face"] & np.isfinite(r["a"][:, e]) & np.isfinite(r["m"][:, e]) & np.isfinite(r["y"][:, e]) & (r["y"][:, e] > 0) & (r["a"][:, e] > 0) & (r["m"][:, e] > 0) & np.isfinite(r["w"][:, e])
            for k in ("a", "m", "w", "y"):
                cols[k].append(r[k][ok, e])
            cols["closed"].append(r["closed"][ok]); cols["grp"].append(r["grp"][ok])
    return {k: np.concatenate(v) for k, v in cols.items()}


def folds(groups):
    g = sorted(set(groups))
    fold = {}
    for pre in ("lbw:", "d100:"):
        for i, x in enumerate([x for x in g if x.startswith(pre)]):
            fold[x] = i % 5
    return fold


def main():
    rows = load()
    st = stack(rows)
    fd = folds(st["grp"])
    fo = np.array([fd[x] for x in st["grp"]])
    wt = np.where(st["closed"], CLOSED_W, 1.0)
    res = dict(doc=__doc__.split("\n")[0], label="host device-path fields vs recorded host-float EAR; tune data only", closed_w=CLOSED_W, n_rows=int(len(fo)),
               drivers=len(fd), forms={})
    maps = {}
    for form in FORMS:
        coefs = [fit(form, st["a"][fo != k], st["m"][fo != k], st["w"][fo != k], st["y"][fo != k], wt[fo != k]) for k in range(5)]
        call = fit(form, st["a"], st["m"], st["w"], st["y"], wt)
        maps[form] = (coefs, call)
        pcv = np.empty(len(fo))
        for k in range(5):
            s = fo == k
            pcv[s] = predict(form, coefs[k], st["a"][s], st["m"][s], st["w"][s])
        e = pcv - st["y"]
        res["forms"][form] = dict(n_params=NPAR[form], cv_rmse=float(np.sqrt(np.mean(e ** 2))), cv_rmse_closed=float(np.sqrt(np.mean(e[st["closed"]] ** 2))),
                                  coef_all=call.tolist())
        print(form, res["forms"][form]["cv_rmse"], res["forms"][form]["cv_rmse_closed"], flush=True)
    for nm, p in (("merged", st["a"]), ("mesh", st["m"]), ("mean", 0.5 * (st["a"] + st["m"]))):
        e = p - st["y"]
        res["forms"]["raw_" + nm] = dict(cv_rmse=float(np.sqrt(np.mean(e ** 2))), cv_rmse_closed=float(np.sqrt(np.mean(e[st["closed"]] ** 2))))
    # per-stream mapped lids (cv: the fold map of the row's driver; all: the all-tune map)
    for form, (coefs, call) in maps.items():
        out = {}
        for name, r in rows.items():
            cv = np.full(r["a"].shape, np.nan)
            al = np.full(r["a"].shape, np.nan)
            fr = np.array([fd.get(x, -1) for x in r["grp"]])
            for e in (0, 1):
                al[:, e] = predict(form, call, r["a"][:, e], r["m"][:, e], r["w"][:, e])
                for k in range(5):
                    s = fr == k
                    cv[s, e] = predict(form, coefs[k], r["a"][s, e], r["m"][s, e], r["w"][s, e])
            out[f"{name}__cv"], out[f"{name}__all"] = cv, al
        p = F.G5 / f"earmap_{form}.npz"
        tmp = p.with_name(p.name + ".tmp.npz")
        np.savez(tmp, **out)
        os.replace(tmp, p)
    o = F.P.WT / "tools/models/gaze/results/rt3/g5_earmap.json"
    tmp = o.with_name(o.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, o)


if __name__ == "__main__":
    main()
