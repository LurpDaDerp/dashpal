"""Gaze head 3, E1 (gaze_runner.c; builds with DPV_GAZE_CHEAD and DPV_GAZE_EYE), on host twin stills (tools/hw/inject_face.py
prepare, F4 'x lm 192'): each still is run with 'x gz 1' (C head), 'x gz 2' (eye head) and 'x gz 3' (E1); fstill resets the
tracker per still, so the three runs see the same landmarks and measurement.

- The combining code, exactly: where the C head is valid and the eye head valid, gaze_cam(3) = normalise(c + e) in float32,
  in the C order (sum, sqrtf of the left-to-right sum of squares, divide), bit for bit; eye head invalid: normalise(c); C head
  invalid: frame gaze invalid.
- Against host E1 (tools/gaze_eval/g5_combo.combine, float64 on the two heads' outputs, the G5 replay's E1): < 0.05 deg
  (design choice: the parity gate of the other C heads, tests/test_we2_ridge_f4.py).
The library: DPV_E1_LIB, else built here with the weight headers in the tree. DPV_E1_STILLS (default 24). Skips without the
F4 models.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT))
from tests.test_we2_f4_lids import PARTS, build_lib, prepare  # noqa: E402

N = int(os.environ.get("DPV_E1_STILLS", "24"))
FF_GAZE = 0x0002
BASE = ["x lm 192", "x trk 1", "x roi 0"]

pytestmark = pytest.mark.skipif(not PARTS.exists(), reason="F4 models missing")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e1")
    lib = Path(os.environ["DPV_E1_LIB"]) if os.environ.get("DPV_E1_LIB") else \
        build_lib(tmp / "lib", "-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1 -DDPV_F4_EAR_SRC=2")
    return {h: prepare(lib, BASE + [f"x gz {h}"], tmp / f"gz{h}.npz", n=N) for h in (1, 2, 3)}


def norm32(v):
    v = np.asarray(v, np.float32)
    n = np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2])
    return v / n[:, None]


def test_e1_combining_is_exact(runs):
    r1, r2, r3 = runs[1], runs[2], runs[3]
    for k in ("lm", "lid", "iod"):
        assert np.array_equal(r1[k], r3[k]) and np.array_equal(r2[k], r3[k]), k
    v1, v2, v3 = ((r["flags"].astype(int) & FF_GAZE) > 0 for r in (r1, r2, r3))
    assert np.array_equal(v3, v1)                                   # valid exactly where the C head is
    c, e, g = r1["gaze"].astype(np.float32), r2["gaze"].astype(np.float32), r3["gaze"].astype(np.float32)
    both, solo = v1 & v2, v1 & ~v2
    assert both.sum() > 0
    want = np.zeros_like(g)
    want[both] = norm32(c[both] + e[both])
    want[solo] = norm32(c[solo])
    ok = v1
    assert np.array_equal(g[ok].view(np.uint32), want[ok].view(np.uint32))
    print(f"E1 exact: {int(both.sum())} stills both heads, {int(solo.sum())} C head alone, {int((~v1).sum())} invalid")


def test_e1_matches_host_e1(runs):
    from tools.gaze_eval.g5_combo import combine
    r1, r2, r3 = runs[1], runs[2], runs[3]
    v1, v2 = ((r["flags"].astype(int) & FF_GAZE) > 0 for r in (r1, r2))
    gv = np.where(v1[:, None], r1["gaze"].astype(np.float64), np.nan)
    gb = np.where(v2[:, None], r2["gaze"].astype(np.float64), np.nan)
    e1 = combine(gv, gb)[0]
    m = np.isfinite(e1).all(1)
    assert np.array_equal(m, v1)
    g = r3["gaze"][m].astype(np.float64)
    ang = np.degrees(np.arccos(np.clip((g * e1[m]).sum(1) / np.linalg.norm(g, axis=1), -1, 1)))
    print(f"E1 vs host E1 (g5_combo, float64): {int(m.sum())} stills, max {ang.max():.5f} deg")
    assert ang.max() < 0.05
