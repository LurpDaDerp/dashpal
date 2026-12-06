"""A ridge gaze head in a per-fold weight file (W_ridge_v9.npz's layout; default rt3_v9r192's W_ridge_v9r192.npz, fold 'all')
through the firmware's C head (dpv_gaze_ridge.c dpv_gz_head, the struct tools/we2/ridge_weights.py --fold writes) on the F4
twin's device rows (build_models/gaze/devpath/pool_k_f4: LBW, MPIIFaceGaze, SJTUgaze; not in git), against the fit's own numpy
formula (ablate.g_ray in float64: features_from_F of the rows' 98 tokens, standardised with the file's mu / sd, [z, H, 1] W with
H = Rn(ray) head_R, normalised). The C head takes what the firmware's gaze stage gives it on the F4 path (gz 1): the stage's
392 features (feat, from the substituted landmarks) and the measurement's matrix head and ray.

Environment: DPV_RIDGE_NPZ (weight file), DPV_RIDGE_FOLD (default all), DPV_RIDGE_ROWS (default 3000, seeded sample of every
valid row), DPV_RIDGE_HEADER (a generated header to compare bit for bit with the file; default: none).
Gate: max angle < 0.05 deg (design choice: the same gate as the eye head's parity test, test_we2_gze.py).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

WT = Path(__file__).resolve().parents[1]
SRC = WT / "firmware/we2/app/dashpal_vision/dpv_gaze_ridge.c"
NPZ = Path(os.environ.get("DPV_RIDGE_NPZ", WT / "build_models/gaze/rt3/W_ridge_v9r192.npz"))
FOLD = os.environ.get("DPV_RIDGE_FOLD", "all")
ROWS = int(os.environ.get("DPV_RIDGE_ROWS", "3000"))
F4 = WT / "build_models/gaze/devpath/pool_k_f4"
P = ctypes.POINTER(ctypes.c_float)


class Head(ctypes.Structure):
    _fields_ = [("mu", P), ("sd", P), ("n_layers", ctypes.c_int), ("dims", ctypes.c_int * 4), ("W", P * 3), ("b", P * 3),
                ("out_mode", ctypes.c_int)]


def _ang(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def _weights():
    with np.load(NPZ, allow_pickle=False) as z:
        W, mu, sd = (np.asarray(z[k], np.float32) for k in (FOLD, "mu", "sd"))
    assert W.shape == (402, 3) and mu.shape == (392,) and sd.shape == (392,)
    return W, mu, sd


def _rows():
    """Every valid F4 twin row (flags bit 1, finite tokens / ray / head), then a seeded sample of ROWS: (feat, ray, head_R, set)."""
    keep = []
    for s in ("lbw", "mpiifacegaze", "sjtugaze"):
        for f in sorted((F4 / s).glob("*.npz")):
            with np.load(f, allow_pickle=False) as c:          # each array read once
                feat, ray, hR, fl = (np.asarray(c[k]) for k in ("feat", "ray", "head_R", "flags"))
            ok = ((fl.astype(int) & 2) > 0) & np.isfinite(feat).all(1) & np.isfinite(ray).all(1) & np.isfinite(hR).all(1)
            keep.append((feat[ok].astype(np.float32).copy(), ray[ok].astype(np.float64).copy(), hR[ok].astype(np.float64).copy(),
                         np.full(ok.sum(), s)))
    feat, ray, hR, st = (np.concatenate([k[i] for k in keep]) for i in range(4))
    idx = np.sort(np.random.default_rng(7).choice(len(feat), min(ROWS, len(feat)), replace=False))
    return feat[idx], ray[idx], hR[idx], st[idx], len(feat)


@pytest.mark.skipif(not (NPZ.exists() and (F4 / "lbw").exists()), reason="weight file or F4 twin caches missing")
def test_c_ridge_head_on_f4_rows(tmp_path):
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import data as D

    so = tmp_path / "libgzr.so"
    subprocess.run(["cc", "-O2", "-std=c11", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(so), str(SRC), "-lm"], check=True)
    lib = ctypes.CDLL(str(so))
    lib.dpv_gz_head.restype = ctypes.c_int
    W, mu, sd = _weights()
    A, b = np.ascontiguousarray(W[:401]), np.ascontiguousarray(W[401])
    m = Head(mu.ctypes.data_as(P), sd.ctypes.data_as(P), 1, (ctypes.c_int * 4)(401, 3, 0, 0), (P * 3)(A.ctypes.data_as(P), None, None),
             (P * 3)(b.ctypes.data_as(P), None, None), 0)
    feat, ray, hR, st, n_valid = _rows()
    assert len(feat) >= min(ROWS, 2000)
    H = (ray_rotation(ray) @ hR.reshape(-1, 3, 3)).reshape(-1, 9)
    H32 = H.astype(np.float32)
    out = np.full((len(feat), 3), np.nan, np.float32)
    for i in range(len(feat)):
        fi, hi, oi = np.ascontiguousarray(feat[i]), np.ascontiguousarray(H32[i]), np.zeros(3, np.float32)
        if lib.dpv_gz_head(ctypes.byref(m), fi.ctypes.data_as(P), hi.ctypes.data_as(P), oi.ctypes.data_as(P)) == 1:
            out[i] = oi
    assert np.isfinite(out).all()
    f392 = D.features_from_F(feat.reshape(-1, 98, 4)[:, :, :2].astype(np.float64)).reshape(len(feat), 392)
    tok = np.abs(f392 - feat).max()
    z = (f392 - mu.astype(np.float64)) / sd.astype(np.float64)
    ref = np.concatenate([z, H, np.ones((len(feat), 1))], 1) @ W.astype(np.float64)
    a = _ang(out.astype(np.float64), ref)
    per = ", ".join(f"{s} {int((st == s).sum())} max {a[st == s].max():.4f}" for s in np.unique(st))
    print(f"\nridge parity {NPZ.name} fold {FOLD}: {len(a)} of {n_valid} F4 twin rows ({per}); C vs numpy max {a.max():.4f} deg, "
          f"p99 {np.percentile(a, 99):.4f} deg, median {np.median(a):.5f} deg; firmware feat vs features_from_F max {tok:.2e}")
    assert a.max() < 0.05, float(a.max())


@pytest.mark.skipif(not os.environ.get("DPV_RIDGE_HEADER"), reason="DPV_RIDGE_HEADER not set")
def test_header_matches_weight_file():
    h = Path(os.environ["DPV_RIDGE_HEADER"]).read_text()
    W, mu, sd = _weights()
    assert re.search(r'#define DPV_GZR_SHA "([0-9a-f]+)"', h).group(1) == hashlib.sha256(NPZ.read_bytes()).hexdigest()[:16]
    for name, want in (("dpv_gzr_mu", mu), ("dpv_gzr_sd", sd), ("dpv_gzr_W0", W[:401]), ("dpv_gzr_b0", W[401])):
        body = re.search(rf"static const float {name}\[(\d+)\] = \{{(.*?)\}};", h, re.S)
        got = np.array([float(t.rstrip("f")) for t in body.group(2).replace("\n", " ").split(",")], np.float32)
        assert int(body.group(1)) == want.size and got.tobytes() == np.ascontiguousarray(want, np.float32).ravel().tobytes(), name
    assert "{401, 3, 0, 0}" in h
