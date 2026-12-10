"""F4 eye fields by DPV_F4_EAR_SRC (dpv_config.h; dpv_pipe.c after mpg_measure(p->lm)), on host twin stills
(tools/hw/inject_face.py prepare: MPIIFaceGaze validation stills, the console's per-still procedure, F4 models). One host
library per mode; the Python EAR is mpg_ear in float32 with the dms index sets.

- 0 (merged): lid[2] = EAR of the merged landmarks bit for bit; every FRAME field equals the library built before the switch
  (DPV_LIDS_OLD_LIB, default build_we2app_f4v9/libdpv_host.so, built at 4b115f6).
- 1 (mesh): lid[2] = EAR of R192's own landmarks (lm_mesh) bit for bit, r_drowsy their mean.
- 2 (mean): lid[2] = 0.5 (EAR merged + EAR mesh) per eye bit for bit, r_drowsy their mean; eye_ok as mode 1.
- Modes 1 and 2 change nothing else: landmarks, mesh landmarks, gaze, MAR, IOD, head and every flag but EYE_OK equal mode 0.
- C path ('x lm 256'): every FRAME field of modes 1 and 2 byte-equal to mode 0 and to the old library.
Gaze head 0 (graphs) in all runs, so no gaze weights header matters. Skips without the old library or the F4 models.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

WT = Path(__file__).resolve().parents[1]
OLD = Path(os.environ.get("DPV_LIDS_OLD_LIB", WT / "build_we2app_f4v9/libdpv_host.so"))
PARTS = WT / "build_models/student/export/parts/R192_float_a16w8_a.tflite"
EAR = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))
N = int(os.environ.get("DPV_LIDS_STILLS", "12"))
PRE = {"f4": ["x lm 192", "x gz 0", "x trk 1", "x roi 0"], "c": ["x lm 256", "x gz 0", "x trk 1", "x roi 0"]}
ALL = ("flags", "why", "det", "pres", "iod", "gaze", "ypr", "lid", "r_drowsy", "mar", "lm", "lm_mesh", "n", "face_at", "face")
NOT_EYE = ("lm", "lm_mesh", "gaze", "mar", "iod", "ypr", "det", "pres", "n", "face_at", "face", "why")

pytestmark = pytest.mark.skipif(not (OLD.exists() and PARTS.exists()), reason="pre-change host library or F4 models missing")


def ear32(lm):
    """mpg_ear in float32 on (n, 478, 3) normalised landmarks of a 640 x 480 frame."""
    lm = np.asarray(lm, np.float32)
    W, H = np.float32(640), np.float32(480)

    def d(a, b):
        return np.sqrt(((lm[:, a, 0] - lm[:, b, 0]) * W) ** 2 + ((lm[:, a, 1] - lm[:, b, 1]) * H) ** 2)
    return np.stack([(d(p[1], p[5]) + d(p[2], p[4])) / (np.float32(2) * d(p[0], p[3])) for p in EAR], 1)


def prepare(lib, pre, out, n=N, extra=()):
    cmd = [sys.executable, "-B", str(WT / "tools/hw/inject_face.py"), "prepare", "--n", str(n), "--f4", "--half",
           "--lib", str(lib), "--out", str(out)] + sum((["--pre", c] for c in pre), []) + list(extra)
    subprocess.run(cmd, check=True, cwd=WT, env=dict(os.environ, PYTHONPATH=str(WT)), capture_output=True)
    with np.load(out, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def build_lib(out, extra):
    subprocess.run(["make", "-s", "-C", str(WT / "firmware/we2/app/dashpal_vision/host"), "lib", f"OUT={out}",
                    f"EXTRA={extra}"], check=True)
    return out / "libdpv_host.so"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lids")
    libs = {"old": OLD}
    for k in (0, 1, 2):
        libs[k] = build_lib(tmp / f"lib{k}", f"-DDPV_GAZE_CHEAD=1 -DDPV_F4_EAR_SRC={k}")
    return {(t, m): prepare(lib, pre, tmp / f"{t}_{m}.npz") for t, lib in libs.items() for m, pre in PRE.items()}


def _bits(a):
    a = np.asarray(a)
    return a.view(np.uint8) if a.dtype.kind == "f" else a


def _same(a, b, keys):
    for k in keys:
        x, y = a[k], b[k]
        if k == "flags":   # FRAME bits 13-15 (scene motion) are not in the old library: every other bit must match
            x, y = np.asarray(x).astype(np.int64) & ~0xE000, np.asarray(y).astype(np.int64) & ~0xE000
        assert np.array_equal(_bits(x), _bits(y)), k


def test_mode0_merged_is_unchanged(runs):
    r = runs[0, "f4"]
    assert r["face"].all()
    assert np.array_equal(r["lid"].view(np.uint32), ear32(r["lm"]).view(np.uint32))
    _same(r, runs["old", "f4"], ALL)


def test_mode1_mesh(runs):
    r, r0 = runs[1, "f4"], runs[0, "f4"]
    assert np.array_equal(r["lid"].view(np.uint32), ear32(r["lm_mesh"]).view(np.uint32))       # C EAR == Python EAR
    assert np.array_equal(r["r_drowsy"], np.float32(0.5) * (r["lid"][:, 0] + r["lid"][:, 1]))
    assert not np.array_equal(r["lid"], r0["lid"])                                             # the source did change
    _same(r, r0, NOT_EYE)
    assert np.array_equal(r["flags"].astype(int) & ~0x18, r0["flags"].astype(int) & ~0x18)   # all but EYE_OK_R / EYE_OK_L


def test_mode2_mean(runs):
    r, r0, r1 = runs[2, "f4"], runs[0, "f4"], runs[1, "f4"]
    want = np.float32(0.5) * (ear32(r["lm"]) + ear32(r["lm_mesh"]))
    assert np.array_equal(r["lid"].view(np.uint32), want.view(np.uint32))
    assert np.array_equal(r["r_drowsy"], np.float32(0.5) * (r["lid"][:, 0] + r["lid"][:, 1]))
    _same(r, r0, NOT_EYE)
    assert np.array_equal(r["flags"], r1["flags"])                                             # eye_ok from the mesh, as 1


@pytest.mark.parametrize("mode", [1, 2])
def test_c_path_unchanged(runs, mode):
    r = runs[mode, "c"]
    assert r["face"].all()
    _same(r, runs[0, "c"], ALL)
    _same(r, runs["old", "c"], ALL)
