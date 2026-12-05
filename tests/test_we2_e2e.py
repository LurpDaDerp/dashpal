"""T10: host end-to-end test of the whole WE2 pipeline on a recorded face sequence (tools/we2/e2e_host.py, short run).

A fake camera feeds 24 consecutive LBW frames (read-only dataset, padded to 640 x 480, planar I420) through the host build of
the WE2 app core with the shipped integer models run by LiteRT (T1 detector and landmark model, T2 gaze graphs). The FRAME
messages are decoded with dms/dp_link.py and compared per frame with the Python reference of the same pipeline (numpy
MediaPipe port + the same models + cside.py) and with gaze-deploy's float inputs() on the same frames (read-only subprocess).
Bounds are loose upper limits of what the 150-frame run measured (tools/we2/results/e2e_host.json, docs/rewrite/tracks/T10.md);
they catch a broken pipeline, they are not accuracy gates.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e2e_host", ROOT / "tools" / "we2" / "e2e_host.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

pytestmark = pytest.mark.skipif(not (E.LBW / "Subject21_1_data" / "face_ims").is_dir(), reason="LBW frames not available")


@pytest.fixture(scope="module")
def run():
    frames = E.frames_of_sequence("Subject21_1_data", 24, 0)
    lens = E.M.lens_from_fov(E.M.LENS_PINHOLE, 62.0, E.W, E.H)
    we2 = E.we2_run(frames, lens)
    rgbs = [E.decoded_rgb(E.i420(rgb)) for _, rgb in frames]
    fe_q = E.py_front_end(rgbs, E.IntNets())
    gz_q = E.py_gaze(fe_q, lens)
    return dict(frames=frames, lens=lens, we2=we2, fe_q=fe_q, gz_q=gz_q, rgbs=rgbs)


def test_we2_frames_match_the_python_reference_of_the_same_pipeline(run):
    we2, fe_q, gz_q = run["we2"], run["fe_q"], run["gz_q"]
    assert len(we2) == 24
    face = [bool(r["frame"].flags & E.L.FF_FACE) for r in we2]
    assert face == [r is not None for r in fe_q]                      # the same frames have a face
    assert sum(face) >= 20
    g, lm = [], []
    for r, q, gq in zip(we2, fe_q, gz_q):
        f = r["frame"]
        assert f.flags & E.L.FF_DET_RAN                               # detector every frame
        if q is None:
            continue
        assert f.flags & E.L.FF_GAZE_RAN and f.flags & E.L.FF_GAZE and gq is not None
        g.append(E.ang(f.gaze, gq))
        lm.append(float((np.abs(r["lm"][:, :2] - q["lm"][:, :2]) * [E.W, E.H])[E.EYE_IRIS].max()))
    print({"gaze_deg_median": float(np.median(g)), "gaze_deg_max": max(g), "eye_iris_px_median": float(np.median(lm))})
    assert np.median(g) < 1.0 and max(g) < 4.0
    assert np.median(lm) < 0.5 and max(lm) < 1.5


@pytest.mark.skipif(not E.GD_PY.exists(), reason="gaze-deploy and its venv are not available")
def test_against_gaze_deploy_float_inputs(run):
    """gaze-deploy's float inputs() on the float MediaPipe landmarks of the same frames: head rotation and lids stay close;
    the gaze difference (quantised landmark model and detector, T1) is reported."""
    fe_f = E.py_front_end(run["rgbs"], E.R.nets())
    gd_f = E.gaze_deploy_inputs(fe_f, run["lens"], "pytest_float")
    head, lid, gaze = [], [], []
    for r, q in zip(run["we2"], gd_f):
        f = r["frame"]
        if q is None or not f.flags & E.L.FF_FACE:
            continue
        head.append(E.rot_ang(f.head_R, q["head_R"]))
        lid += list(np.abs(np.array(f.lid) - q["lid"]))
        if f.flags & E.L.FF_GAZE and np.isfinite(q["gaze"]).all():
            gaze.append(E.ang(f.gaze, q["gaze"]))
    print({"head_deg_median": float(np.median(head)), "lid_median": float(np.median(lid)), "gaze_deg_median": float(np.median(gaze)),
           "gaze_deg_p95": float(np.percentile(gaze, 95))})
    assert len(head) >= 20
    assert np.median(head) < 2.0 and np.median(lid) < 0.02
    assert np.median(gaze) < 5.0
