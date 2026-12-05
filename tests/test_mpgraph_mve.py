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


@pytest.fixture(scope="module", params=["mve", "mvefill"])
def libs(request):
    """scalar library, and the Helium path (host shim) without and with the letterbox fill (MPG_WARP_FILL=1)"""
    return M.load_variant(""), M.load_variant(request.param)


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


class Stats(C.Structure):
    _fields_ = [("calls", C.c_uint32), ("px_vec", C.c_uint32), ("px_fill", C.c_uint32), ("px_scalar", C.c_uint32),
                ("px_border", C.c_uint32), ("px_store", C.c_uint32)]


def test_fill_covers_the_letterbox_and_counts_every_pixel():
    """DPV_FAST_CROP: the full-frame detector letterbox (640 x 480 -> 128 x 128, zero border) has 16 empty rows top and
    bottom; the fill takes them, every pixel is counted once, and the output equals the scalar library's."""
    Ls, Lf = M.load_variant(""), M.load_variant("mvefill")
    st = Stats.in_dll(Lf, "mpg_warp_stats")
    name, Y, U, V = _frames()[0]
    img = _img("i420", Y, U, V, 0, M.YUV_FULL)
    for L in (Ls, Lf):
        L.mpg_warp_detector_input.argtypes = [C.POINTER(M.Image), C.c_int, C.c_float, C.c_int32, C.c_void_p, C.POINTER(M.Roi)]
    a, b = np.zeros((128, 128, 3), np.int8), np.zeros((128, 128, 3), np.int8)
    lb = M.Roi()
    C.memset(C.byref(st), 0, C.sizeof(st))
    assert Ls.mpg_warp_detector_input(C.byref(img), M.INTERP_CV8U, 1 / 127.5, 0, a.ctypes.data, C.byref(lb)) == 0
    assert Lf.mpg_warp_detector_input(C.byref(img), M.INTERP_CV8U, 1 / 127.5, 0, b.ctypes.data, C.byref(lb)) == 0
    assert np.array_equal(a, b)
    assert st.calls == 1
    assert st.px_vec + st.px_fill + st.px_scalar == 128 * 128
    assert st.px_fill >= 2 * 15 * 128          # the empty bands (all but the edge row of each)
    assert st.px_border <= st.px_scalar <= 4 * 128 + 8 * 128
    print(f"letterbox: vec {st.px_vec} fill {st.px_fill} scalar {st.px_scalar} (border {st.px_border})")


def test_random_crops_byte_identical_to_the_scalar_twin():
    """DPV_FAST_CROP's landmark crop (inside span without a test, exact vector edge groups) against the scalar build the
    twin uses, byte for byte, on 1,200 random crops: rotations, scales, centres past every frame edge (crops partly and
    wholly outside), both matrices, all orientations, 256 and 192 outputs, int8 and float."""
    Ls, Lf = M.load_variant(""), M.load_variant("mvefill")
    st = Stats.in_dll(Lf, "mpg_warp_stats")
    rng = np.random.default_rng(20261205)
    frames = _frames()
    edge = 0
    C.memset(C.byref(st), 0, C.sizeof(st))
    for i in range(1200):
        name, Y, U, V = frames[i % 2]
        img = _img("i420" if i % 3 else "nv12", Y, U, V, int(rng.integers(4)), M.YUV_FULL if i % 4 else M.YUV_LIMITED)
        size = float(rng.uniform(20, 900))
        roi = (float(rng.uniform(-0.6, 1.6) * W), float(rng.uniform(-0.6, 1.6) * H), size, size * float(rng.uniform(0.7, 1.3)),
               float(rng.uniform(-np.pi, np.pi)))
        n = 192 if i % 5 == 0 else 256
        if i % 7 == 0:
            a = _warp(Ls, img, roi, n, n, M.BORDER_REPLICATE, M.OUT_FLOAT, 1 / 255.0, 0.0)
            b = _warp(Lf, img, roi, n, n, M.BORDER_REPLICATE, M.OUT_FLOAT, 1 / 255.0, 0.0)
        else:
            a = _warp(Ls, img, roi, n, n, M.BORDER_REPLICATE, M.OUT_INT8, 1 / 255.0, 0.0, 1 / 255.0, -128)
            b = _warp(Lf, img, roi, n, n, M.BORDER_REPLICATE, M.OUT_INT8, 1 / 255.0, 0.0, 1 / 255.0, -128)
        assert np.array_equal(a, b), (i, roi, n)
    assert st.px_scalar == 0                    # no scalar pixel left in the landmark crop
    assert st.px_store > st.px_vec // 2         # the int8 landmark crops (6 in 7) took the contiguous store
    print(f"1200 random crops byte-identical; Helium px {st.px_vec}, scalar {st.px_scalar}")
