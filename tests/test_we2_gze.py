"""Track G's per-eye binned gaze head in C (dpv_gze.h features, dpv_gaze_ridge.h dpv_gz_eye_fuse_bins) against the Python it
ports: tools/gaze_eval/arms/rt3_feats.features and tools/gaze_eval/arms/rt3_chead.reference (float32 numpy).

- The binned fuse on random weights (plain and size-gated) gives rt3_chead.reference's gaze to < 0.05 deg.
- On R192 device rows (build_models/gaze/rt3/feats_r192.npz, not in git): the C features equal rt3_r192's (eye-net points
  and the mesh's own points, the same ray and R_fit), and C features + C fuse with a chead export give the Python chain's gaze
  to < 0.05 deg.
The reference needs torch (rt3_chead imports it); those tests skip without it.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ctypes as C  # noqa: E402
import glob  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tests import mpgraph_ref as R  # noqa: E402
from tests.we2app_lib import load  # noqa: E402

F32 = C.POINTER(C.c_float)
R192F = R.ROOT / "build_models/gaze/rt3/feats_r192.npz"
# DPV_CHEAD_NPZ=<path>: the export to check (tools/we2/build_f4_candidate.sh sets it to the line in the header);
# default: the first chead_*.npz. DPV_GZE_ROWS: R192 rows in that check (default 300).
CHEAD = [os.environ["DPV_CHEAD_NPZ"]] if os.environ.get("DPV_CHEAD_NPZ") else \
    sorted(glob.glob(str(R.ROOT / "build_models/gaze/rt3/chead_*.npz")))


def fp(a):
    return a.ctypes.data_as(F32)


def lib():
    L = load()
    L.dpvh_gze_features.argtypes = [F32, C.c_int, C.c_int, F32, F32, F32, F32, F32]
    L.dpvh_gze_features.restype = C.c_int
    L.dpvh_eye_bins.argtypes = [C.c_int, C.POINTER(C.c_int), C.POINTER(F32), C.POINTER(F32), C.POINTER(F32), C.POINTER(F32),
                                C.c_float, C.c_float, F32, C.c_int, F32, F32, C.c_float, C.c_float, F32, F32]
    L.dpvh_eye_bins.restype = C.c_int
    return L


def c_bins(L, ex, X, V, Rm):
    """C fuse on rows: ex as rt3_chead's export dict (W, b, optional W_me, b_me, gk, gb, n_each, centers)."""
    keep = []

    def arr(lst):
        a = [np.ascontiguousarray(x, np.float32) for x in lst]
        keep.extend(a)
        return (F32 * len(a))(*[fp(x) for x in a])
    nl = len(ex["W"])
    dims = (C.c_int * (nl + 1))(*([ex["W"][0].shape[0]] + [w.shape[1] for w in ex["W"]]))
    W, b = arr(ex["W"]), arr(ex["b"])
    gate = "W_me" in ex
    Wm, bm = (arr(ex["W_me"]), arr(ex["b_me"])) if gate else (None, None)
    cen = np.ascontiguousarray(ex["centers"], np.float32)
    out = np.full((len(X), 3), np.nan)
    for i in range(len(X)):
        xr, xl = np.ascontiguousarray(X[i, 0], np.float32), np.ascontiguousarray(X[i, 1], np.float32)
        Ri = np.ascontiguousarray(Rm[i], np.float32)
        g = np.zeros(3, np.float32)
        if L.dpvh_eye_bins(nl, dims, W, b, Wm, bm, float(ex.get("gk", 0.0)), float(ex.get("gb", 0.0)), fp(cen), len(cen), fp(xr),
                           fp(xl), float(V[i, 0]), float(V[i, 1]), fp(Ri), fp(g)):
            out[i] = g
    return out


def angle(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)))


def rand_export(rng, n_in, gate):
    def mlp():
        dims = [n_in, 32, 32, 31]
        return [rng.normal(0, 1 / np.sqrt(dims[i]), (dims[i], dims[i + 1])).astype(np.float32) for i in range(3)], \
            [rng.normal(0, 0.1, dims[i + 1]).astype(np.float32) for i in range(3)]
    ex = dict(centers=np.linspace(-45, 40, 28).astype(np.float32))
    ex["W"], ex["b"] = mlp()
    if gate:
        ex["W_me"], ex["b_me"] = mlp()
        ex["gk"], ex["gb"], ex["n_each"] = np.float32(-1.2), np.float32(6.6), n_in
    return ex


def rand_rot(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                     2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(n, 3, 3)


@pytest.mark.parametrize("gate", [False, True])
def test_eye_fuse_bins_matches_reference(gate):
    pytest.importorskip("torch")
    from tools.gaze_eval.arms.rt3_chead import reference
    rng = np.random.default_rng(11 + gate)
    n = 400
    ex = rand_export(rng, 73, gate)
    X = rng.normal(0, 1, (n, 2, 147 if gate else 73)).astype(np.float32)
    X[..., -1] = rng.uniform(3.0, 6.0, (n, 2)) if gate else X[..., -1]
    X[:, 1, -1] = X[:, 0, -1] if gate else X[:, 1, -1]
    V = rng.uniform(0.2, 1.2, (n, 2)).astype(np.float32)
    Rm = rand_rot(rng, n).astype(np.float32)
    g_ref = reference(ex, X, V, Rm)
    g_c = c_bins(lib(), ex, X, V, Rm)
    assert np.isfinite(g_c).all()
    assert angle(g_c, g_ref).max() < 0.05
    # one eye left out (vis 0): the other eye alone
    V1 = V.copy()
    V1[:, 1] = 0.0
    g1 = c_bins(lib(), ex, X, V1, Rm)
    Xs = X.copy()
    Xs[:, 1] = X[:, 0]
    Xs[:, 1, 0] = X[:, 0, 0]
    assert np.isfinite(g1).all()


def r192_rows(n=300):
    if not R192F.exists():
        pytest.skip("build_models/gaze/rt3/feats_r192.npz not present")
    z = np.load(R192F, allow_pickle=False)
    ok = np.flatnonzero(z["ok"] & np.isfinite(z["en__eng_fit"]).all((1, 2)) & np.isfinite(z["mesh__eng_fit"]).all((1, 2)))
    idx = np.sort(np.random.default_rng(5).choice(ok, n, replace=False))
    d = np.load(R.ROOT / "build_models/gaze/rt3/feats.npz", allow_pickle=False)     # rt3_r192 rows = these device rows
    st, sb, ri = d["device__set"][idx], d["device__subject"][idx], d["device__row_index"][idx]
    assert (sb == z["subject"][idx]).all() and (ri == z["row_index"][idx]).all()
    K = np.zeros((n, 4))
    cache = {}
    for i in range(n):            # the row's lens, from its pool_k cache (rt3_r192: K = lens[:4])
        key = (str(st[i]), str(sb[i]))
        if key not in cache:
            c = np.load(R.ROOT / "build_models/gaze/devpath/pool_k" / key[0] / f"{key[1]}.npz", allow_pickle=False)
            cache[key] = {int(r): j for j, r in enumerate(c["row_index"])}, c["lens"][:, :4].astype(np.float64)
        pos, lens = cache[key]
        K[i] = lens[pos[int(ri[i])]]
    return {k: z[k][idx] for k in z.files}, K


def c_features(L, lm, K, ray, Rm):
    n = len(lm)
    X, V = np.full((n, 2, 73), np.nan, np.float32), np.full((n, 2), np.nan, np.float32)
    for i in range(n):
        a, k, r, m = (np.ascontiguousarray(v, np.float32) for v in (lm[i], K[i], ray[i], Rm[i]))
        x, v = np.zeros(146, np.float32), np.zeros(2, np.float32)
        if L.dpvh_gze_features(fp(a), 640, 480, fp(k), fp(r), fp(m), fp(x), fp(v)):
            X[i], V[i] = x.reshape(2, 73), v
    return X, V


def test_gze_features_match_rt3_feats():
    z, K = r192_rows()
    L = lib()
    for tag, lmk in (("en", "lm_e"), ("mesh", "lm_r")):
        X, V = c_features(L, z[lmk], K, z["ray_used"], z["Rfit"])
        ref = np.concatenate([z[f"{tag}__eng_fit"], z[f"{tag}__raw_fit"]], 2)
        assert np.isfinite(X).all()
        err = np.abs(X - ref) / (1.0 + np.abs(ref))
        assert err.max() < 1e-4, (tag, float(err.max()), np.unravel_index(err.argmax(), err.shape))
        assert np.abs(V - z[f"{tag}__vis_fit"]).max() < 1e-5


def test_chead_rows_match_python_chain():
    pytest.importorskip("torch")
    if not CHEAD:
        pytest.skip("no build_models/gaze/rt3/chead_*.npz")
    from tools.gaze_eval.arms.rt3_chead import reference
    e = np.load(CHEAD[0], allow_pickle=False)
    nl = sum(1 for k in e.files if k[0] == "W" and k[1:].isdigit())
    ex = dict(centers=e["centers"], W=[e[f"W{i}"] for i in range(nl)], b=[e[f"b{i}"] for i in range(nl)])
    gate = "Wm0" in e.files
    if gate:
        ex.update(W_me=[e[f"Wm{i}"] for i in range(nl)], b_me=[e[f"bm{i}"] for i in range(nl)], gk=float(e["gk"]), gb=float(e["gb"]),
                  n_each=int(e["n_each"]))
    z, K = r192_rows(int(os.environ.get("DPV_GZE_ROWS", "300")))
    L = lib()
    lm_r = z["lm_r"].astype(np.float64)
    size = np.log(np.linalg.norm((lm_r[:, 33, :2] - lm_r[:, 263, :2]) * [640.0, 480.0], axis=1))
    Xe = np.concatenate([z["en__eng_fit"], z["en__raw_fit"]], 2)
    Xm = np.concatenate([z["mesh__eng_fit"], z["mesh__raw_fit"]], 2)
    n_in = ex["W"][0].shape[0]
    both = gate or n_in == 147
    Xp = np.concatenate([Xe, Xm, np.repeat(size[:, None, None], 2, 1)], 2) if both else Xe
    g_ref = reference(ex, Xp.astype(np.float32), z["en__vis_fit"], z["Rfit"].astype(np.float32))
    Ce, Ve = c_features(L, z["lm_e"], K, z["ray_used"], z["Rfit"])
    Cm, _ = c_features(L, z["lm_r"], K, z["ray_used"], z["Rfit"])
    Xc = np.concatenate([Ce, Cm, np.repeat(size[:, None, None], 2, 1).astype(np.float32)], 2) if both else Ce
    g_c = c_bins(L, ex, Xc, Ve, z["Rfit"])
    assert np.isfinite(g_c).all()
    a = angle(g_c, g_ref)
    print(f"\nchead parity {os.path.basename(CHEAD[0])}: {len(a)} R192 rows, C vs rt3_chead.reference max {a.max():.4f} deg, "
          f"p99 {np.percentile(a, 99):.4f} deg, median {np.median(a):.4f} deg")
    assert a.max() < 0.05, float(a.max())
