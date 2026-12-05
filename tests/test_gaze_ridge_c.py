"""The firmware's C ridge head (firmware/we2/app/dashpal_vision/dpv_gaze_ridge.c) matches the host float fit to <= 1e-4 deg.

Weights: build_models/gaze/arms/ridge_v7_c.npz (tools/gaze_eval/arms/export_ridge_c.py). Rows: 400 device-path rows of a cached
MPIIFaceGaze validation subject (shipped front end). Host reference: the ablate.g_ray formula in float64 (standardise, [z, H, 1] W,
normalise) and ablate.g_ray itself (torch float32).
"""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

WT = Path(__file__).resolve().parents[1]
SRC = WT / "firmware/we2/app/dashpal_vision/dpv_gaze_ridge.c"
WEIGHTS = WT / "build_models/gaze/arms/ridge_v7_c.npz"
CACHE = WT / "build_models/gaze/devpath/shipped/mpiifacegaze/p10.npz"


def _ang(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    so = tmp_path_factory.mktemp("gzr") / "libgzr.so"
    subprocess.run(["cc", "-O2", "-std=c11", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(so), str(SRC), "-lm"], check=True)
    return ctypes.CDLL(str(so))


class Ridge(ctypes.Structure):
    _fields_ = [(n, ctypes.POINTER(ctypes.c_float)) for n in ("mu", "sd", "A", "b")]


@pytest.mark.skipif(not (WEIGHTS.exists() and CACHE.exists()), reason="ridge export or device cache missing")
def test_c_head_matches_host_float(lib):
    import torch

    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import ablate as AB
    from tools.gaze_eval.arms import data as D

    w = np.load(WEIGHTS)
    c = np.load(CACHE)
    feat = c["feat"].reshape(-1, 98, 4)
    ray, hR = c["ray"].astype(np.float64), c["head_R"].reshape(-1, 3, 3).astype(np.float64)
    ok = np.flatnonzero(((c["flags"].astype(int) & 2) > 0) & np.isfinite(feat).all((1, 2)) & np.isfinite(ray).all(1)
                        & np.isfinite(hR).all((1, 2)))[:400]
    assert len(ok) >= 300
    F = feat[ok, :, :2].astype(np.float64)
    H = (ray_rotation(ray[ok]) @ hR[ok]).reshape(-1, 9)
    f392 = D.features_from_F(F).reshape(len(ok), 392).astype(np.float32)
    H32 = H.astype(np.float32)
    mu, sd, A, b = (np.ascontiguousarray(w[k], np.float32) for k in ("mu", "sd", "A", "b"))
    P = ctypes.POINTER(ctypes.c_float)
    m = Ridge(*(x.ctypes.data_as(P) for x in (mu, sd, A, b)))
    lib.dpv_gz_ridge.restype = ctypes.c_int
    out = np.zeros((len(ok), 3), np.float32)
    for i in range(len(ok)):
        fi, hi, oi = np.ascontiguousarray(f392[i]), np.ascontiguousarray(H32[i]), np.zeros(3, np.float32)
        assert lib.dpv_gz_ridge(ctypes.byref(m), fi.ctypes.data_as(P), hi.ctypes.data_as(P), oi.ctypes.data_as(P)) == 1
        out[i] = oi
    z = (f392.astype(np.float64) - mu) / sd
    ref = np.concatenate([z, H32.astype(np.float64), np.ones((len(ok), 1))], 1) @ w["W"]
    d64 = _ang(out.astype(np.float64), ref)
    assert d64.max() <= 1e-4, d64.max()

    class _P:            # ablate.g_ray with the exported standardisation
        pass
    pool = _P()
    pool.inputs = lambda Ft, Ht: torch.cat([(D.features_from_F(Ft).reshape(len(Ft), 392) - torch.as_tensor(mu)) / torch.as_tensor(sd), Ht], 1)
    g = AB.g_ray(pool, torch.as_tensor(w["W"], dtype=torch.float32), F.astype(np.float32), H32)
    assert _ang(out.astype(np.float64), g).max() <= 1e-4
