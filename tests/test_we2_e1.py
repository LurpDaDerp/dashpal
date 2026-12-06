"""Gaze head 3, E1 (gaze_runner.c; builds with DPV_GAZE_CHEAD and DPV_GAZE_EYE), on host twin stills (tools/hw/inject_face.py
prepare, F4 'x lm 192'): each still is run with 'x gz 1' (C head), 'x gz 2' (eye head) and 'x gz 3' (E1); fstill resets the
tracker per still, so the three runs see the same landmarks and measurement.

- Both heads valid: gaze_cam(3) = normalise(c + e) in float32, in the C order (sum, sqrtf of the left-to-right sum of squares,
  divide), bit for bit; validity exactly the C head's; < 0.05 deg against host E1 (tools/gaze_eval/g5_combo.combine, float64;
  design choice: the parity gate of the other C heads, tests/test_we2_ridge_f4.py).
- Eye head invalid, C head valid -> gaze_cam(3) is the 'x gz 1' output bit for bit, forced three ways:
  (a) real stills through the whole pipeline with 'x fit 0' (no rigid mesh fit, so the eye head has no head frame: rule C);
      no still shifted / cropped so the eyes leave the frame made the eye head invalid while a face was still found (the eye
      head fails only without a mesh fit, on non-finite features, or with neither eye visible; eye_ok is not one of its
      inputs), so 'x fit 0' is the real-still route;
  (b) gaze_runner_run re-run on each still's own landmarks and measurement with MPG_M_RESID removed (dpvh_gaze_rerun);
  (c) gaze_e1_combine called directly with eye_ok 0 (e = NaN, which must not be read).
- C head invalid -> the frame is invalid with the C head's why (rule C), even where the eye head alone is valid: forced by the
  re-run with MPG_M_HEAD_R removed (no real-still route: the C head fails only without a matrix head or on non-finite output).
- The FRAME does not say which head produced the gaze (dp_frame_t has no head or why field; the console inj line carries the
  stage's why, which is DPV_GZ_OK whether E1 used both heads or the C head alone); the host-only e1_eye_ok is checked here.
The library: DPV_E1_LIB, else built here with the weight headers in the tree. DPV_E1_STILLS (default 24). Skips without the
F4 models.
"""
from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np
import pytest

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "tools" / "hw"))
from tests.test_we2_f4_lids import PARTS, build_lib, prepare  # noqa: E402

N = int(os.environ.get("DPV_E1_STILLS", "24"))
FF_FACE, FF_GAZE = 0x0001, 0x0002
GZ_OK, GZ_RULE_C = 0, 4
M_HEAD_R, M_RESID = 1 << 1, 1 << 6        # mpgraph.h MPG_M_HEAD_R, MPG_M_RESID
BASE = ["x lm 192", "x trk 1", "x roi 0"]
F32 = C.POINTER(C.c_float)

pytestmark = pytest.mark.skipif(not PARTS.exists(), reason="F4 models missing")


@pytest.fixture(scope="module")
def lib_path(tmp_path_factory):
    if os.environ.get("DPV_E1_LIB"):
        return Path(os.environ["DPV_E1_LIB"])
    return build_lib(tmp_path_factory.mktemp("e1lib") / "lib", "-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1 -DDPV_F4_EAR_SRC=2")


@pytest.fixture(scope="module")
def runs(lib_path, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e1")
    out = {h: prepare(lib_path, BASE + [f"x gz {h}"], tmp / f"gz{h}.npz", n=N) for h in (1, 2, 3)}
    out.update({("fit0", h): prepare(lib_path, BASE + ["x fit 0", f"x gz {h}"], tmp / f"fit0_gz{h}.npz", n=N) for h in (1, 2, 3)})
    return out


def norm32(v):
    v = np.asarray(v, np.float32)
    n = np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2])
    return v / n[:, None]


def valid(r):
    return (r["flags"].astype(int) & FF_GAZE) > 0


def bits(a):
    return np.asarray(a, np.float32).view(np.uint32)


def test_e1_combining_is_exact(runs):
    r1, r2, r3 = runs[1], runs[2], runs[3]
    for k in ("lm", "lid", "iod"):
        assert np.array_equal(r1[k], r3[k]) and np.array_equal(r2[k], r3[k]), k
    v1, v2, v3 = valid(r1), valid(r2), valid(r3)
    assert np.array_equal(v3, v1)                                   # valid exactly where the C head is
    c, e, g = r1["gaze"].astype(np.float32), r2["gaze"].astype(np.float32), r3["gaze"].astype(np.float32)
    both, solo = v1 & v2, v1 & ~v2
    assert both.sum() > 0
    want = np.zeros_like(g)
    want[both] = norm32(c[both] + e[both])
    want[solo] = c[solo]
    assert np.array_equal(bits(g[v1]), bits(want[v1]))
    print(f"E1 exact: {int(both.sum())} stills both heads, {int(solo.sum())} C head alone, {int((~v1).sum())} invalid")


def test_e1_matches_host_e1(runs):
    from tools.gaze_eval.g5_combo import combine
    r1, r2, r3 = runs[1], runs[2], runs[3]
    v1, v2 = valid(r1), valid(r2)
    gv = np.where(v1[:, None], r1["gaze"].astype(np.float64), np.nan)
    gb = np.where(v2[:, None], r2["gaze"].astype(np.float64), np.nan)
    e1 = combine(gv, gb)[0]
    m = np.isfinite(e1).all(1)
    assert np.array_equal(m, v1)
    g = r3["gaze"][m].astype(np.float64)
    ang = np.degrees(np.arccos(np.clip((g * e1[m]).sum(1) / np.linalg.norm(g, axis=1), -1, 1)))
    print(f"E1 vs host E1 (g5_combo, float64): {int(m.sum())} stills, max {ang.max():.5f} deg")
    assert ang.max() < 0.05


def test_eye_head_invalid_real_stills(runs):
    """(a) 'x fit 0': the eye head is invalid (rule C) on every face still; E1 gives the C head's output bit for bit."""
    f1, f2, f3 = runs["fit0", 1], runs["fit0", 2], runs["fit0", 3]
    face = (f1["flags"].astype(int) & FF_FACE) > 0
    assert face.sum() >= N - 2
    assert not valid(f2)[face].any() and (f2["why"][face] == GZ_RULE_C).all()
    assert np.array_equal(valid(f3), valid(f1)) and valid(f1)[face].all()
    assert np.array_equal(bits(f3["gaze"][face]), bits(f1["gaze"][face]))
    assert np.array_equal(bits(f1["gaze"][face]), bits(runs[1]["gaze"][face]))   # the C head does not use the fit
    print(f"E1 eye head invalid ('x fit 0'): {int(face.sum())} stills, gz 3 == gz 1 bit for bit")


CLEARS = (0, M_RESID, M_HEAD_R, M_RESID | M_HEAD_R)


def rerun_probe(lib, n, out):
    """In its own process (the host library is loaded once per process): prepare's stills with 'x gz 1', and per face still
    dpvh_gaze_rerun for every (clear, head); the rows go to out (pickle)."""
    import pickle

    import inject_face as IF
    rows = []

    def hook(s, k, r):
        if not r["face"]:
            return
        f = s.lib.dpvh_gaze_rerun
        f.argtypes = [C.c_uint32, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_uint32), F32]
        row = dict(k=k, frame_gaze=np.asarray(r["gaze"], np.float32), frame_flags=int(r["flags"]))
        for clear in CLEARS:
            for h in (1, 2, 3):
                o, g = (C.c_uint32 * 4)(), np.zeros(3, np.float32)
                rc = f(clear, h, 640, 480, o, g.ctypes.data_as(F32))
                row[clear, h] = dict(rc=rc, ran=o[0], valid=o[1], why=o[2], eye_ok=o[3], gaze=g)
        rows.append(row)
    IF.PREPARE_HOOK = hook
    IF.main(["prepare", "--n", str(n), "--f4", "--half", "--lib", str(lib), "--out", str(Path(out).with_suffix(".npz")),
             *sum((["--pre", c] for c in BASE + ["x gz 1"]), [])])
    Path(out).write_bytes(pickle.dumps(rows))


@pytest.fixture(scope="module")
def reruns(lib_path, tmp_path_factory):
    """(b) and the C-head case: per face still, dpvh_gaze_rerun on the pipeline's own landmarks and measurement."""
    import pickle
    import subprocess
    out = tmp_path_factory.mktemp("rerun") / "rerun.pkl"
    code = f"from tests.test_we2_e1 import rerun_probe; rerun_probe({str(lib_path)!r}, {N}, {str(out)!r})"
    subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=WT, env=dict(os.environ, PYTHONPATH=str(WT)),
                   capture_output=True)
    rows = pickle.loads(out.read_bytes())
    for r in rows:
        assert all(r[k]["rc"] == 0 for k in r if isinstance(k, tuple))
    return rows


def test_rerun_matches_the_pipeline(reruns):
    assert len(reruns) >= N - 2
    for r in reruns:
        assert r[0, 1]["valid"] and (r["frame_flags"] & FF_GAZE)
        assert np.array_equal(bits(r[0, 1]["gaze"]), bits(r["frame_gaze"]))       # the re-run is the frame's own gz 1


def test_eye_head_forced_invalid(reruns):
    for r in reruns:
        assert r[M_RESID, 2]["valid"] == 0 and r[M_RESID, 2]["why"] == GZ_RULE_C
        e1 = r[M_RESID, 3]
        assert e1["valid"] == 1 and e1["why"] == GZ_OK and e1["eye_ok"] == 0
        assert np.array_equal(bits(e1["gaze"]), bits(r[M_RESID, 1]["gaze"]))
        assert np.array_equal(bits(e1["gaze"]), bits(r[0, 1]["gaze"]))
        assert r[0, 3]["eye_ok"] == 1


def test_c_head_forced_invalid(reruns):
    for r in reruns:
        w1 = r[M_HEAD_R, 1]
        assert w1["valid"] == 0 and w1["why"] == GZ_RULE_C
        assert r[M_HEAD_R, 2]["valid"] == 1                          # the eye head alone would be valid ...
        for clear in (M_HEAD_R, M_HEAD_R | M_RESID):
            e1 = r[clear, 3]                                         # ... E1 still marks the frame invalid, the C head's why
            assert e1["ran"] == 1 and e1["valid"] == 0 and e1["why"] == w1["why"]
            assert np.isnan(e1["gaze"]).all()


def test_combine_direct(lib_path):
    """(c) gaze_e1_combine: eye_ok 0 -> c unchanged (e = NaN not read); eye_ok 1 -> the float32 formula, bit for bit."""
    L = C.CDLL(str(lib_path))
    L.dpvh_e1_combine.argtypes = [F32, F32, C.c_int, F32]
    rng = np.random.default_rng(11)
    c = norm32(rng.normal(size=(500, 3)))
    e = norm32(c + 0.2 * rng.normal(size=(500, 3)).astype(np.float32))
    nan = np.full(3, np.nan, np.float32)
    for i in range(len(c)):
        out = np.zeros(3, np.float32)
        L.dpvh_e1_combine(c[i].ctypes.data_as(F32), nan.ctypes.data_as(F32), 0, out.ctypes.data_as(F32))
        assert np.array_equal(bits(out), bits(c[i]))
        L.dpvh_e1_combine(c[i].ctypes.data_as(F32), e[i].ctypes.data_as(F32), 1, out.ctypes.data_as(F32))
        assert np.array_equal(bits(out), bits(norm32((c[i] + e[i])[None])[0]))
