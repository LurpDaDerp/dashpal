"""A static face that was found stays tracked (MediaPipe's association, DPV_TRACK_ASSOC_IOU / mpg_track_opts_t.assoc_iou).

Stills of LBW driver 26 at the far seat (IOD 45 px, tools/gaze_eval/devpath.py's render), each fed 8 times as the device
path does. Without the association the next frame's face-window detection replaced the good landmark ROI and the face was
lost in a 3-frame cycle; before the fix each of these three stills lost the face again after finding it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/track_lbw26_far_stills.npz"


@pytest.fixture(scope="module")
def sim():
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("cv2")
    import tests.we2app_lib as WL
    from tools.gaze_eval import devpath as D
    for p in D.SHIPPED["models"].values():
        if not Path(p).exists():
            pytest.skip(f"{p} missing")
    WL.build()                                   # the host library from this tree
    D._init(D.SHIPPED)
    return D._W


def test_association_is_a_build_option_off_by_default():
    cfg = (ROOT / "firmware/we2/app/dashpal_vision/dpv_config.h").read_text()
    assert "#define DPV_TRACK_ASSOC_IOU 0.0f" in cfg and "#ifndef DPV_TRACK_ASSOC_IOU" in cfg
    assert "to.assoc_iou = DPV_TRACK_ASSOC_IOU;" in (ROOT / "firmware/we2/app/dashpal_vision/dpv_pipe.c").read_text()


def test_far_seat_stills_stay_tracked(sim):
    import ctypes as C
    s, WL, L = sim["s"], sim["WL"], sim["L"]
    s.lib.dpvh_track_assoc.argtypes = [C.c_float]
    z = np.load(DATA)
    fid = 0
    for buf, lens in zip(z["i420"], z["lens"]):
        s.send(L.Control(L.OP_RESET_TRACKER))
        s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
        s.send(L.Control(L.OP_SET_LENS, lens=tuple(float(x) for x in lens)))
        s.poll()
        s.take()
        s.lib.dpvh_orient_flags(0, 0)
        s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)
        s.lib.dpvh_track_assoc(0.5)                               # the build option, on
        faces = []
        for _ in range(8):
            s.frame(buf, 640, 480, fid, 1)
            fid += 1
            fr = [m for t, _, m in s.take() if t == L.T_FRAME][-1]
            faces.append(bool(fr.flags & 1))
            s.advance(66.7)
            s.poll()
        s.lib.dpvh_track_assoc(0.0)
        first = faces.index(True) if any(faces) else None
        assert first is not None and first <= 2, faces
        assert all(faces[first:]), faces                          # found once, never lost again
