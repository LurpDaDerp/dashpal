"""The Helium (MVE) warp path against the scalar path, bit for bit.

The MVE code (mve_yuv_group4 / mve_yuv_row in firmware/we2/mpgraph/src/mpg_warp.c) is the YUV420 yuv_fast CV8U path, 4
tensor pixels per step. On the host it is compiled through the plain-C model of the MVE intrinsics in src/mpg_mve.h
(MPG_MVE_SHIM=1, build_mpgraph/libmpgraph_mve.so), so the same vector source runs here and must give exactly the bytes of
the scalar build for every layout, colour range, border, orientation, output type, ROI and tensor width (including widths
that are not a multiple of 4 and ROIs that leave the frame, where groups fall back to the scalar code).

What this does not show: the M55 itself. No M55 or simulator is available, so the real intrinsics are only compiled
(test_mpgraph_build checks the gathers are in the object), and the shim's lane semantics are taken from the Arm MVE
intrinsics reference. Bring-up must repeat this comparison on the board (MPG_NO_MVE=1 gives the scalar build there).
"""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import mpgraph_lib as M  # noqa: E402
import mpgraph_ref as R  # noqa: E402

W, H = 640, 480


@pytest.fixture(scope="module")
def libs():
    return M.load_variant(""), M.load_variant("mve")


def _frames():
    rgb = R.load_rgb()
    Y, U, V = R.rgb_to_i420_full(rgb)
    rng = np.random.default_rng(4)
    noise = [rng.integers(0, 256, n, dtype=np.uint8) for n in (W * H, W * H // 4, W * H // 4)]
    return [("bench", Y.ravel(), U.ravel(), V.ravel()), ("noise", *noise)]


def _img(fmt, Y, U, V, k, matrix):
    if fmt == "i420":
        return M.image_i420(np.concatenate([Y, U, V]), W, H, k=k, matrix=matrix, fast=True)
    return M.image_nv12(np.concatenate([Y, np.stack([U, V], 1).ravel()]), W, H, k=k, matrix=matrix, fast=True)


def _warp(L, img, roi, ow, oh, border, out_type, alpha, beta, qs=0.0, qz=0):
    out = np.zeros((oh, ow, 3), np.float32 if out_type == M.OUT_FLOAT else np.int8)
    o = M.WarpOpts(border, M.INTERP_CV8U, out_type, alpha, beta, qs, qz)
    rc = L.mpg_warp(C.byref(img), C.byref(M.roi(roi)), ow, oh, C.byref(o), out.ctypes.data)
    assert rc == 0
    return out


ROIS = [(330.51056, 252.44774, 241.70868, 241.70837, -0.04323344), (300.25, 260.75, 180.5, 200.25, 0.61),
        (500.0, 60.0, 300.0, 300.0, -2.4), (20.0, 470.0, 150.0, 120.0, 1.3), (320.0, 240.0, 640.0, 640.0, 0.0),
        (100.0, 100.0, 37.3, 51.9, 3.0)]
SIZES = [(256, 256), (128, 128), (130, 97), (3, 5)]


def test_mve_path_is_bit_identical_to_scalar(libs):
    Ls, Lv = libs
    n_cmp = 0
    for name, Y, U, V in _frames():
        for fmt in ("i420", "nv12"):
            for matrix in (M.YUV_FULL, M.YUV_LIMITED):
                for k in range(4):
                    img = _img(fmt, Y, U, V, k, matrix)
                    for roi in ROIS:
                        for ow, oh in SIZES:
                            for border in (M.BORDER_REPLICATE, M.BORDER_ZERO):
                                a = _warp(Ls, img, roi, ow, oh, border, M.OUT_FLOAT, 1 / 255.0, 0.0)
                                b = _warp(Lv, img, roi, ow, oh, border, M.OUT_FLOAT, 1 / 255.0, 0.0)
                                assert np.array_equal(a, b), (name, fmt, matrix, k, roi, ow, oh, border)
                                a = _warp(Ls, img, roi, ow, oh, border, M.OUT_INT8, 1 / 127.5, -1.0, 1 / 127.5, 0)
                                b = _warp(Lv, img, roi, ow, oh, border, M.OUT_INT8, 1 / 127.5, -1.0, 1 / 127.5, 0)
                                assert np.array_equal(a, b), (name, fmt, matrix, k, roi, ow, oh, border, "int8")
                                n_cmp += 2
    print(f"MVE (host shim) vs scalar: {n_cmp} warps compared, all bit-identical")


def test_mve_detector_and_landmark_inputs(libs):
    """The two convenience warps (letterbox with zero border, landmark crop with the model's int8 parameters)."""
    Ls, Lv = libs
    name, Y, U, V = _frames()[0]
    for k in range(4):
        img = _img("i420", Y, U, V, k, M.YUV_FULL)
        for L in (Ls, Lv):
            L.mpg_warp_detector_input.argtypes = [C.POINTER(M.Image), C.c_int, C.c_float, C.c_int32, C.c_void_p, C.POINTER(M.Roi)]
            L.mpg_warp_landmark_input.argtypes = [C.POINTER(M.Image), C.POINTER(M.Roi), C.c_int, C.c_float, C.c_int32, C.c_void_p]
        da, db = np.zeros((128, 128, 3), np.int8), np.zeros((128, 128, 3), np.int8)
        lb = M.Roi()
        assert Ls.mpg_warp_detector_input(C.byref(img), M.INTERP_CV8U, 1 / 127.5, 0, da.ctypes.data, C.byref(lb)) == 0
        assert Lv.mpg_warp_detector_input(C.byref(img), M.INTERP_CV8U, 1 / 127.5, 0, db.ctypes.data, C.byref(lb)) == 0
        assert np.array_equal(da, db)
        la, lb2 = np.zeros((256, 256, 3), np.int8), np.zeros((256, 256, 3), np.int8)
        r = M.roi(ROIS[0])
        assert Ls.mpg_warp_landmark_input(C.byref(img), C.byref(r), M.INTERP_CV8U, 1 / 255.0, -128, la.ctypes.data) == 0
        assert Lv.mpg_warp_landmark_input(C.byref(img), C.byref(r), M.INTERP_CV8U, 1 / 255.0, -128, lb2.ctypes.data) == 0
        assert np.array_equal(la, lb2)
