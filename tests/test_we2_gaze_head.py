"""dpv_gz_head (dpv_gaze_ridge.h, F2): the general C gaze head against numpy, for a ridge (one layer, equal to dpv_gz_ridge)
and small MLPs with both output modes. dpv_gaze_ridge.c alone is compiled into a temporary shared library (no FMA, as the
firmware's host twin)."""
from __future__ import annotations

import ctypes as C
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware/we2/app/dashpal_vision"


class Head(C.Structure):
    _fields_ = [("mu", C.POINTER(C.c_float)), ("sd", C.POINTER(C.c_float)), ("n_layers", C.c_int), ("dims", C.c_int * 4),
                ("W", C.POINTER(C.c_float) * 3), ("b", C.POINTER(C.c_float) * 3), ("out_mode", C.c_int)]


class Ridge(C.Structure):
    _fields_ = [("mu", C.POINTER(C.c_float)), ("sd", C.POINTER(C.c_float)), ("A", C.POINTER(C.c_float)), ("b", C.POINTER(C.c_float))]


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    out = tmp_path_factory.mktemp("gzh") / "libgzh.so"
    subprocess.run(["gcc", "-std=c99", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", f"-I{APP}",
                    str(APP / "dpv_gaze_ridge.c"), "-o", str(out), "-lm"], check=True)
    L = C.CDLL(str(out))
    L.dpv_gz_head.restype = C.c_int
    L.dpv_gz_ridge.restype = C.c_int
    return L


def _p(a):
    return a.ctypes.data_as(C.POINTER(C.c_float))


def _ref(mu, sd, Ws, bs, out_mode, feat, H):
    x = np.concatenate([(feat.astype(np.float64) - mu) / sd, H.astype(np.float64).ravel()])
    for i, (W, b) in enumerate(zip(Ws, bs)):
        x = x @ W.astype(np.float64) + b
        if i < len(Ws) - 1:
            x = np.maximum(x, 0.0)
    if out_mode == 1:
        x = H.astype(np.float64).reshape(3, 3) @ x
    return x / np.linalg.norm(x)


def _run(lib, mu, sd, Ws, bs, out_mode, feat, H):
    keep = [np.ascontiguousarray(a, np.float32) for a in [mu, sd, feat, H] + Ws + bs]
    h = Head()
    h.mu, h.sd, h.n_layers, h.out_mode = _p(keep[0]), _p(keep[1]), len(Ws), out_mode
    dims = [401] + [W.shape[1] for W in Ws]
    for i in range(4):
        h.dims[i] = dims[i] if i < len(dims) else 0
    for i in range(len(Ws)):
        h.W[i] = _p(keep[4 + i])
        h.b[i] = _p(keep[4 + len(Ws) + i])
    g = np.zeros(3, np.float32)
    ok = lib.dpv_gz_head(C.byref(h), _p(keep[2]), _p(keep[3]), _p(g))
    return ok, g


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return (q * np.sign(np.linalg.det(q))).astype(np.float32)


@pytest.mark.parametrize("hidden,out_mode", [((), 0), ((32,), 0), ((48, 16), 1), ((128,), 1)])
def test_head_matches_numpy(lib, hidden, out_mode):
    rng = np.random.default_rng(len(hidden) * 10 + out_mode)
    dims = [401, *hidden, 3]
    mu, sd = rng.normal(0, 0.3, 392).astype(np.float32), rng.uniform(0.05, 0.5, 392).astype(np.float32)
    Ws = [(rng.normal(0, 1, (dims[i], dims[i + 1])) / np.sqrt(dims[i])).astype(np.float32) for i in range(len(dims) - 1)]
    bs = [rng.normal(0, 0.1, dims[i + 1]).astype(np.float32) for i in range(len(dims) - 1)]
    if out_mode == 1:
        bs[-1][2] += 3.0   # e points forward
    worst = 0.0
    for _ in range(50):
        feat = (mu + sd * rng.normal(size=392)).astype(np.float32)
        H = _rot(rng)
        ok, g = _run(lib, mu, sd, Ws, bs, out_mode, feat, H)
        assert ok == 1
        r = _ref(mu, sd, Ws, bs, out_mode, feat, H)
        g = g.astype(np.float64)
        worst = max(worst, float(np.degrees(np.arctan2(np.linalg.norm(np.cross(g, r)), np.dot(g, r)))))
    assert worst < 1e-3, worst   # float32 sums against float64


def test_one_layer_head_equals_ridge_bit_for_bit(lib):
    rng = np.random.default_rng(7)
    mu, sd = rng.normal(0, 0.3, 392).astype(np.float32), rng.uniform(0.05, 0.5, 392).astype(np.float32)
    A, b = rng.normal(0, 0.05, (401, 3)).astype(np.float32), np.array([0.0, 0.0, 1.0], np.float32)
    for _ in range(20):
        feat = (mu + sd * rng.normal(size=392)).astype(np.float32)
        H = _rot(rng)
        ok, g = _run(lib, mu, sd, [A], [b], 0, feat, H)
        r = Ridge(_p(mu), _p(sd), _p(A), _p(b))
        g2 = np.zeros(3, np.float32)
        assert ok == 1 and lib.dpv_gz_ridge(C.byref(r), _p(feat), _p(H), _p(g2)) == 1
        assert np.array_equal(g, g2)


def test_bad_inputs_rejected(lib):
    rng = np.random.default_rng(3)
    mu, sd = np.zeros(392, np.float32), np.ones(392, np.float32)
    A, b = rng.normal(0, 0.05, (401, 3)).astype(np.float32), np.array([0.0, 0.0, 1.0], np.float32)
    feat = np.zeros(392, np.float32)
    feat[5] = np.nan
    ok, _ = _run(lib, mu, sd, [A], [b], 0, feat, np.eye(3, dtype=np.float32))
    assert ok == 0
    ok, _ = _run(lib, mu, sd, [A], [b], 2, np.zeros(392, np.float32), np.eye(3, dtype=np.float32))
    assert ok == 0                                            # unknown output mode
    ok, _ = _run(lib, mu, sd, [np.zeros((401, 3), np.float32)], [np.zeros(3, np.float32)], 0, np.zeros(392, np.float32),
                 np.eye(3, dtype=np.float32))
    assert ok == 0                                            # zero output


def _head(dims, Ws, bs, keep):
    h = Head()
    h.n_layers, h.out_mode = len(Ws), 0
    for i in range(4):
        h.dims[i] = dims[i] if i < len(dims) else 0
    for i, (W, b) in enumerate(zip(Ws, bs)):
        keep += [np.ascontiguousarray(W, np.float32), np.ascontiguousarray(b, np.float32)]
        h.W[i], h.b[i] = _p(keep[-2]), _p(keep[-1])
    return h


def _mlp_ref(x, Ws, bs):
    x = x.astype(np.float64)
    for i, (W, b) in enumerate(zip(Ws, bs)):
        x = x @ W.astype(np.float64) + b
        if i < len(Ws) - 1:
            x = np.maximum(x, 0.0)
    return x


def test_per_eye_shared_head_fuses_with_visibility_squared(lib):
    """Track G's shape: a shared per-eye MLP (here 40-48-24-3 = 3,267 parameters, the size class of the 3,523-parameter
    head; 13 KB of float weights) on each eye's input, unit eye-in-head directions fused with vis^2, rotated by R."""
    rng = np.random.default_rng(11)
    dims = [40, 48, 24, 3]
    Ws = [(rng.normal(0, 1, (dims[i], dims[i + 1])) / np.sqrt(dims[i])).astype(np.float32) for i in range(3)]
    bs = [rng.normal(0, 0.1, dims[i + 1]).astype(np.float32) for i in range(3)]
    bs[-1][2] += 3.0
    keep = []
    h = _head(dims, Ws, bs, keep)
    lib.dpv_gz_mlp.restype = lib.dpv_gz_eye_fuse.restype = C.c_int
    for _ in range(30):
        xr, xl = rng.normal(size=40).astype(np.float32), rng.normal(size=40).astype(np.float32)
        vr, vl = float(rng.uniform(0.1, 1)), float(rng.uniform(0.1, 1))
        R = _rot(rng)
        out = np.zeros(8, np.float32)
        assert lib.dpv_gz_mlp(C.byref(h), _p(xr), _p(out)) == 1
        assert np.allclose(out[:3], _mlp_ref(xr, Ws, bs), atol=1e-4)
        g = np.zeros(3, np.float32)
        assert lib.dpv_gz_eye_fuse(C.byref(h), _p(xr), _p(xl), C.c_float(vr), C.c_float(vl), 1, _p(R), _p(g)) == 1
        er, el = _mlp_ref(xr, Ws, bs), _mlp_ref(xl, Ws, bs)
        el[0] = -el[0]
        e = vr ** 2 * er / np.linalg.norm(er) + vl ** 2 * el / np.linalg.norm(el)
        ref = R.astype(np.float64) @ (e / np.linalg.norm(e))
        assert np.degrees(np.arctan2(np.linalg.norm(np.cross(g, ref)), np.dot(g, ref))) < 1e-3
    # one eye invisible: the other eye alone; neither: refused
    g1, g2 = np.zeros(3, np.float32), np.zeros(3, np.float32)
    assert lib.dpv_gz_eye_fuse(C.byref(h), _p(xr), _p(xl), C.c_float(0.7), C.c_float(0.0), 1, _p(R), _p(g1)) == 1
    er = _mlp_ref(xr, Ws, bs)
    assert np.allclose(g1, R.astype(np.float64) @ (er / np.linalg.norm(er)), atol=1e-5)
    assert lib.dpv_gz_eye_fuse(C.byref(h), _p(xr), _p(xl), C.c_float(0.0), C.c_float(0.0), 1, _p(R), _p(g2)) == 0
