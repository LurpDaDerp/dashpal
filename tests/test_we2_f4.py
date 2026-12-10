"""F4 two-stage landmark stage (firmware/we2/app/dashpal_vision/dpv_f4.h) in the host twin.

- The eye crop is cv2.warpAffine byte for byte (tools/models/eye/build_data.py crop), and a band that holds the footprint
  gives the same bytes as the whole plane.
- On the bench frame in 'x lm 192' mode: the part chain a -> b -> h gives the whole R192 model's outputs; the eye crops,
  the eye network's points and the merged landmarks equal the Python reference of the same chain (build_data crop + LiteRT
  E64m + tools/gaze_eval/arms/rt3_eyenet.py merge) on the twin's own R192 landmarks; the frame was released before the
  landmark Invoke and the band held both crops.
- Switching back to 256 gives configuration C's frame again.
Model files live in build_models/ (not in git): the model tests skip without them.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ctypes as C  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dms import dp_link as L  # noqa: E402
from tests import mpgraph_ref as R  # noqa: E402
from tests.we2app_lib import NET_DET, NET_LMK, T_F32, T_I8, Sim, i420_from_rgb, load  # noqa: E402

sys.path.insert(0, str(R.ROOT / "tools" / "models" / "eye"))
import build_data as BD  # noqa: E402

W, H = 640, 480
MD = R.ROOT / "firmware" / "we2" / "models"
PARTS = R.ROOT / "build_models" / "student" / "export" / "parts"
R192 = R.ROOT / "build_models" / "student" / "export" / "R192_float_a16w8.tflite"
EYE = R.ROOT / "build_models" / "eye" / "train" / "E64m" / "E64m_a16w8_minmax.tflite"
NET_A, NET_B, NET_H, NET_EYE = 4, 5, 6, 7
T_I16 = 2
# The eye network was trained on, and rt3_eyenet.py places, crops from OpenCV 4.13 (.venv-models); OpenCV 5 rounds warpAffine
# differently (+-1 grey level), so the byte-exact checks need a 4.x cv2.
CV4 = pytest.mark.skipif(not cv2.__version__.startswith("4."), reason="byte-exact crops are against OpenCV 4.x (.venv-models)")


def u8p(a):
    return a.ctypes.data_as(C.POINTER(C.c_uint8))


def warp(plane, M, band=None):
    lib = load()
    h, w = plane.shape
    bx, by, bw, bh = band if band else (0, 0, w, h)
    src = np.ascontiguousarray(plane[by:by + bh, bx:bx + bw])
    out = np.zeros((64, 64), np.uint8)
    m = (C.c_double * 6)(*M.reshape(-1).tolist())
    clip = lib.dpvh_eye_warp(u8p(src), bw, w, h, bx, by, bw, bh, m, u8p(out))
    return out, clip


@CV4
def test_eye_warp_is_cv2_warpaffine():
    rng = np.random.default_rng(7)
    img = cv2.GaussianBlur(rng.integers(0, 256, (H, W)).astype(np.uint8), (5, 5), 1.0)
    for _ in range(200):
        c = rng.uniform([-30, -30], [W + 30, H + 30])
        a = rng.uniform(-0.7, 0.7)
        ex = np.array([np.cos(a), np.sin(a)])
        wd = rng.uniform(4, 140)
        for mirror in (False, True):
            ref, M = BD.crop(img, c, ex, wd, mirror)
            out, clip = warp(img, M)
            assert clip == 0
            np.testing.assert_array_equal(out, ref)


@CV4
def test_eye_warp_band():
    rng = np.random.default_rng(8)
    img = cv2.GaussianBlur(rng.integers(0, 256, (H, W)).astype(np.uint8), (5, 5), 1.0)
    c, ex, wd = np.array([300.0, 200.0]), np.array([0.98, 0.2]) / np.hypot(0.98, 0.2), 40.0
    ref, M = BD.crop(img, c, ex, wd, True)
    out, clip = warp(img, M, (200, 120, 200, 160))         # holds the 92 px footprint
    assert clip == 0
    np.testing.assert_array_equal(out, ref)
    out, clip = warp(img, M, (300, 120, 100, 160))         # cuts it: clamped taps are counted
    assert clip > 0


def _interp(path):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    return it


def wire(s, path, net_id):
    it = _interp(path)
    tmap = {np.int8: T_I8, np.float32: T_F32, np.int16: T_I16}

    def desc(d):
        sc, zp = d["quantization"]
        return dict(array=np.zeros(d["shape"], d["dtype"]), type=tmap[d["dtype"]], scale=sc, zp=zp, name=d["name"])
    ins = [desc(d) for d in it.get_input_details()]
    outs = [desc(d) for d in it.get_output_details()]
    seen = []

    def run():
        seen.append(ins[0]["array"].copy())
        it.set_tensor(it.get_input_details()[0]["index"], ins[0]["array"])
        it.invoke()
        for o, d in zip(outs, it.get_output_details()):
            o["array"][...] = it.get_tensor(d["index"])
        return 0
    s.set_net(net_id, ins, outs, run)
    return ins, outs, seen


def frames_of(sim):
    return [m for t, _, m in sim.take() if t == L.T_FRAME]


def need_models():
    files = [MD / "face_detector_dp_a16w8.tflite", MD / "face_landmarks_v2_dp_a16w8.tflite", R192, EYE] + \
        [PARTS / f"R192_float_a16w8_{k}.tflite" for k in "abh"]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        pytest.skip(f"models not present: {missing}")


def f4_sim():
    s = Sim()
    nets = dict(det=wire(s, MD / "face_detector_dp_a16w8.tflite", NET_DET),
                lmk=wire(s, MD / "face_landmarks_v2_dp_a16w8.tflite", NET_LMK))
    for k, nid in zip("abh", (NET_A, NET_B, NET_H)):
        nets[k] = wire(s, PARTS / f"R192_float_a16w8_{k}.tflite", nid)
    nets["eye"] = wire(s, EYE, NET_EYE)
    assert s.check_nets() == 0
    return s, nets


def eye_reference(y, lm_mesh, it):
    """rt3_eyenet.work on one row: crops, points (OpenCV px) and the merged landmarks (x, y normalised)."""
    from tools.gaze_eval.arms.rt3_eyenet import edge_order, to_frame
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    s, z = di["quantization"]
    so, zo = do["quantization"]
    dv = lm_mesh[:, :2].astype(np.float64) * [W, H] - 0.5
    new_lm = lm_mesh.astype(np.float64).copy()
    crops, pts = [], []
    for side, iris in (("R", list(range(468, 473))), ("L", list(range(473, 478)))):
        cc, ex, w = BD.eye_frame(dv, side)
        mirror = side == "R"
        im, _ = BD.crop(y, cc, ex, w, mirror)
        crops.append(im)
        x = im[None, :, :, None].astype(np.float32) / 255.0
        it.set_tensor(di["index"], np.clip(np.round(x / s + z), -128, 127).astype(np.int8))
        it.invoke()
        t = ((it.get_tensor(do["index"]).astype(np.float32) - zo) * so).reshape(21, 2).astype(np.float64)
        fp = to_frame(t, cc, ex, w, mirror)
        pts.append(fp)
        new = np.empty((21, 2))
        new[:17] = fp[:17]
        mo = edge_order(BD.to_crop_units(dv[iris], cc, ex, w, mirror))
        for q in range(4):
            new[17 + mo[q]] = fp[17 + q]
        ids = list(BD.EYE_R if side == "R" else BD.EYE_L) + iris
        new_lm[ids, 0] = (new[:, 0] + 0.5) / W
        new_lm[ids, 1] = (new[:, 1] + 0.5) / H
    return crops, pts, new_lm


@CV4
def test_f4_frame_matches_python_chain():
    need_models()
    s, nets = f4_sim()
    lib = s.lib
    assert lib.dpvh_lm_mode(192) == 0
    s.start()
    s.take()
    i420 = i420_from_rgb(R.load_rgb())
    s.frame(i420, W, H, 1)       # detector ROI
    s.frame(i420, W, H, 2)       # tracked ROI
    f = frames_of(s)[-1]
    assert f.flags & L.FF_FACE
    crops = np.zeros((2, 64, 64), np.uint8)
    pts = np.zeros((2, 21, 2), np.float32)
    ok = np.zeros(2, np.uint8)
    lm_mesh = np.zeros((478, 3), np.float32)
    cnt = np.zeros(6, np.uint32)
    lib.dpvh_eye_last(u8p(crops), pts.ctypes.data_as(C.POINTER(C.c_float)), u8p(ok),
                      lm_mesh.ctypes.data_as(C.POINTER(C.c_float)), cnt.ctypes.data_as(C.POINTER(C.c_uint32)))
    assert ok.tolist() == [1, 1]
    n_band, n_late, n_run, n_fail, n_clip, n_skip = cnt.tolist()
    assert n_run == 2 and n_band == 2 and n_late == 0 and n_fail == 0 and n_clip == 0 and n_skip == 0
    # the chain equals the whole R192 model on the input it read
    a_in = nets["a"][2][-1]
    whole = _interp(R192)
    whole.set_tensor(whole.get_input_details()[0]["index"], a_in)
    whole.invoke()
    h_outs = nets["h"][1]
    for o, d in zip(h_outs, whole.get_output_details()):
        np.testing.assert_array_equal(o["array"], whole.get_tensor(d["index"]))
    # the eye stage equals the Python reference on the twin's own R192 landmarks
    y = i420[:W * H].reshape(H, W)
    rc, rp, rlm = eye_reference(y, lm_mesh, _interp(EYE))
    for e in range(2):
        np.testing.assert_array_equal(crops[e], rc[e])
        assert np.abs(pts[e] - rp[e]).max() < 1e-3
    lm = np.zeros((478, 3), np.float32)
    lib.dpvh_landmarks(lm.ctypes.data_as(C.POINTER(C.c_float)))
    assert np.abs(lm[:, :2] - rlm[:, :2]).max() < 2e-6
    np.testing.assert_array_equal(lm[:, 2], lm_mesh[:, 2])            # the mesh's z is kept
    changed = np.flatnonzero(np.abs(lm[:, :2] - lm_mesh[:, :2]).max(1) > 0)
    assert set(changed) <= set(BD.EYE_R + BD.EYE_L + list(range(468, 478)))


def test_f4_release_order_and_switch_back():
    need_models()
    i420 = i420_from_rgb(R.load_rgb())
    s0, _ = f4_sim()
    s0.start()
    s0.take()
    s0.frame(i420, W, H, 1)
    c_frame = frames_of(s0)[-1]
    s, _ = f4_sim()
    lib = s.lib
    s.start()
    s.take()
    assert lib.dpvh_lm_mode(192) == 0
    lib.dpvh_release_early(0)                 # 'x fs 0': no band, the frame is kept for the eye crops
    s.frame(i420, W, H, 1)
    cnt = np.zeros(6, np.uint32)
    lib.dpvh_eye_last(None, None, None, None, cnt.ctypes.data_as(C.POINTER(C.c_uint32)))
    assert cnt[0] == 0 and cnt[2] == 1
    f192 = frames_of(s)[-1]
    assert f192.flags & L.FF_FACE
    assert lib.dpvh_lm_mode(256) == 0
    s.frame(i420, W, H, 2)
    f = frames_of(s)[-1]
    motion = L.FF_MOTION_OK | L.FF_MOTION_MASK                # scene motion: valid on a second frame only
    assert f.flags & ~motion == c_frame.flags & ~motion
    np.testing.assert_array_equal(np.asarray(f.head_R), np.asarray(c_frame.head_R))
    np.testing.assert_array_equal(np.asarray(f.eye_px), np.asarray(c_frame.eye_px))
