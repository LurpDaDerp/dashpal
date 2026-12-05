"""(a) Every mpgraph stage against its numpy reference: the port of note F Appendix A (tests/mpgraph_ref.py) and, for the
sampler, numpy models of the exact definitions (classic OpenCV warp, exact bilinear, the YUV420 colour path).

Tolerances: float32 C against float64 numpy. A value of magnitude v carries a float32 rounding of about 6e-8 v per operation,
so normalised coordinates (v <= 1) are held to 1e-6, pixels (v <= 640) to 1e-3, matrices to the bounds noted at each test.
"""
from __future__ import annotations

import ctypes as C
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import mpgraph_lib as M  # noqa: E402
import mpgraph_ref as R  # noqa: E402

W, H = 640, 480


@pytest.fixture(scope="module")
def bench():
    rgb = R.load_rgb()
    ref = R.image_mode(rgb, uint8_warp=True)
    return rgb, ref


def test_anchors_equal_reference():
    assert np.array_equal(M.anchors(), R.anchors().astype(np.float32))


# ------------------------------------------------------------------------------------------------ sampler
@pytest.mark.parametrize("k", [0, 1])
def test_detector_letterbox_vs_cv2(bench, k):
    """The letterbox maps tensor pixels to integer source steps (5 or 3.75 px), so every OpenCV version agrees: the C
    output must equal cv2.warpPerspective (uint8 and float source) to float rounding."""
    rgb = bench[0] if k == 0 else cv2.rotate(bench[0], cv2.ROTATE_90_CLOCKWISE)
    up = bench[0]
    img = M.image_rgb(rgb, k)
    for interp, u8 in ((M.INTERP_CV8U, True), (M.INTERP_CV, False), (M.INTERP_FLOAT, False)):
        x, lb = M.detector_input(img, interp)
        ref, roi = R.detector_input(up, uint8_warp=u8)
        assert np.allclose(lb.tuple(), roi, atol=1e-4)
        assert np.abs(x - ref).max() <= 2e-6, (interp, np.abs(x - ref).max())


ROIS = [(330.51056, 252.44774, 241.70868, 241.70837, -0.04323344), (300.25, 260.75, 180.5, 200.25, 0.61), (500.0, 60.0, 300.0, 300.0, -2.4),
        (20.0, 470.0, 150.0, 120.0, 1.3)]


@pytest.mark.parametrize("roi", ROIS)
def test_crop_matches_classic_opencv_model(bench, roi):
    """CV8U is bit-exact with the classic OpenCV warp model (float corners, 1/32 px, 15-bit weights); CV matches its float
    variant; FLOAT matches the exact bilinear. Replicate and zero borders (the ROIs reach outside the frame)."""
    rgb = bench[0]
    img = M.image_rgb(rgb)
    for border, rep in ((M.BORDER_REPLICATE, True), (M.BORDER_ZERO, False)):
        c8 = M.warp(img, roi, 256, 256, border, M.INTERP_CV8U, 1.0, 0.0)
        r8 = R.cv_classic_warp(rgb, roi, 256, 256, rep, u8=True)
        n_diff = int((np.abs(c8 - r8) > 0).sum())
        # a tie exactly on a 1/32 boundary may round the other way. The default build sets the map up in float (no double
        # precision on the HX6538 FPU), which flips a few more 1/32 px points; the double set-up (MPG_LIB=dp) is OpenCV's
        # own arithmetic. Both are held to the same end-to-end gate in test_mpgraph_mediapipe.
        assert n_diff <= (3 if M.EXACT_SETUP else 200) and np.abs(c8 - r8).max() <= 4, (n_diff, np.abs(c8 - r8).max())
        cf = M.warp(img, roi, 256, 256, border, M.INTERP_CV, 1.0, 0.0)
        rf = R.cv_classic_warp(rgb, roi, 256, 256, rep, u8=False)
        assert np.abs(cf - rf).max() <= (2e-3 if M.EXACT_SETUP else 4.0)
        ce = M.warp(img, roi, 256, 256, border, M.INTERP_FLOAT, 1.0, 0.0)
        re = R.exact_bilinear_warp(rgb, roi, 256, 256, rep)
        assert np.abs(ce - re).max() <= 0.02                         # float32 coordinates: |dx| <= 1e-4 px times gradient <= 255


def test_crop_vs_cv2_of_this_venv(bench):
    """Report only: cv2 5.x re-implemented warpPerspective, so it differs from MediaPipe's bundled OpenCV in a few pixels."""
    rgb, ref = bench
    img = M.image_rgb(rgb)
    c8 = M.landmark_input(img, ref["roi"], M.INTERP_CV8U)
    r8 = R.landmark_input(rgb, ref["roi"], uint8_warp=True)
    d = np.abs(c8 - r8) * 255
    print(f"C CV8U vs cv2 {cv2.__version__} uint8 warp: {100 * (d > 0.5).mean():.3f} % of values differ, max {d.max():.1f} levels")
    assert d.max() <= 4.5      # a sub-1/32 px coordinate difference times the steepest edge; MediaPipe agreement is test (b)


def _half_away(t):
    return np.sign(t) * np.floor(np.abs(t) + 0.5)


def test_int8_output(bench):
    """int8 output follows one pinned rule: q = clamp(round(v alpha + beta) / q_scale) + zp) with round half away from zero
    (TFLite's Quantize kernel), ties decided exactly, not by float32 error. With the detector's int8 input (1/127.5, 0)
    every 8-bit level is a tie: level i -> i - 128 below 128 and i - 127 from 128 (255 clamps to 127), mean bias 0. With
    the landmark model's (1/255, -128): i -> i - 128 exactly."""
    lv = np.arange(256, dtype=np.uint8)
    ramp = np.ascontiguousarray(np.tile(lv, (4, 1)))                       # 4 x 256 gray ramp, one level per column
    img = M.image_gray(ramp)
    roi = (128.0, 2.0, 256.0, 4.0, 0.0)                                    # tensor pixel (u, v) reads source pixel (u, v)
    qd = M.warp(img, roi, 256, 4, M.BORDER_ZERO, M.INTERP_CV8U, 1 / 127.5, -1.0, M.OUT_INT8, 1 / 127.5, 0)[1, :, 0].astype(np.int32)
    want = np.where(lv < 128, lv.astype(np.int32) - 128, np.minimum(lv.astype(np.int32) - 127, 127))
    assert np.array_equal(qd, want), np.flatnonzero(qd != want)
    assert abs((qd - (lv - 127.5)).mean()) < 0.01                          # no rounding bias (0.43 levels before the fix)
    ql = M.warp(img, roi, 256, 4, M.BORDER_REPLICATE, M.INTERP_CV8U, 1 / 255.0, 0.0, M.OUT_INT8, 1 / 255.0, -128)[1, :, 0]
    assert np.array_equal(ql.astype(np.int32), lv.astype(np.int32) - 128)
    # the non-table paths (FLOAT / CV interpolation, any source) use the same rule on their float value
    rgb = bench[0]
    im = M.image_rgb(rgb)
    r = ROIS[1]
    for interp in (M.INTERP_FLOAT, M.INTERP_CV):
        f = M.warp(im, r, 128, 128, M.BORDER_ZERO, interp, 1 / 127.5, -1.0)
        q = M.warp(im, r, 128, 128, M.BORDER_ZERO, interp, 1 / 127.5, -1.0, M.OUT_INT8, 1 / 127.5, 0)
        t = f.astype(np.float64) * 127.5
        exp = np.clip(_half_away(t), -128, 127)
        near_tie = np.abs(np.abs(t - np.trunc(t)) - 0.5) < 2e-3            # the 1e-3 tie window, plus float32 error
        assert np.array_equal(q[~near_tie].astype(np.float64), exp[~near_tie])
        assert np.abs(q.astype(np.float64) - exp).max() <= 1


@pytest.mark.parametrize("full", [True, False])
def test_yuv420_sampler(bench, full):
    """YUV420 frames: the sampler sees the RGB image defined in mpgraph_ref.yuv420_to_rgb_image (centred chroma, bilinear
    upsampling, BT.601 full or limited range). I420 (the WE2 SDK layout) and NV12 give identical tensors."""
    rgb = bench[0]
    if full:
        Y, U, V = R.rgb_to_i420_full(rgb)
    else:
        yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).ravel()
        Y = yuv[:W * H].reshape(H, W)
        U = yuv[W * H:W * H + W * H // 4].reshape(H // 2, W // 2)
        V = yuv[W * H + W * H // 4:].reshape(H // 2, W // 2)
    mat = M.YUV_FULL if full else M.YUV_LIMITED
    i420 = np.concatenate([Y.ravel(), U.ravel(), V.ravel()])
    nv12 = np.concatenate([Y.ravel(), np.stack([U.ravel(), V.ravel()], 1).ravel()])
    ref_rgb = R.yuv420_to_rgb_image(Y, U, V, full_range=full)
    roi = ROIS[0]
    for interp in (M.INTERP_FLOAT, M.INTERP_CV):
        a = M.warp(M.image_i420(i420, W, H, matrix=mat), roi, 256, 256, M.BORDER_REPLICATE, interp, 1.0, 0.0)
        b = M.warp(M.image_nv12(nv12, W, H, matrix=mat), roi, 256, 256, M.BORDER_REPLICATE, interp, 1.0, 0.0)
        assert np.array_equal(a, b)
        if interp == M.INTERP_CV:
            ref = R.cv_classic_warp(ref_rgb, roi, 256, 256, True, u8=False)
        else:
            ref = R.exact_bilinear_warp(ref_rgb, roi, 256, 256, True)
        assert np.abs(a - ref).max() <= 0.02, np.abs(a - ref).max()
    # 8-bit path: the decoded frame rounded per pixel, then the 8-bit warp
    a8 = M.warp(M.image_i420(i420, W, H, matrix=mat), roi, 256, 256, M.BORDER_REPLICATE, M.INTERP_CV8U, 1.0, 0.0)
    r8 = R.cv_classic_warp(np.clip(np.round(ref_rgb), 0, 255).astype(np.uint8), roi, 256, 256, True, u8=True)
    d = np.abs(a8 - r8)
    assert d.max() <= 1 and (d > 0).mean() < 0.002, (d.max(), (d > 0).mean())   # float32 vs float64 colour maths at .5 ties


def test_orientation_maps_are_inverse():
    for k in range(4):
        for (x, y) in ((0.0, 0.0), (12.25, 400.5), (639.0, 479.0), (-3.0, 500.0)):
            xp, yp = M.to_physical(k, W, H, x, y)
            assert M.to_virtual(k, W, H, xp, yp) == pytest.approx((x, y), abs=1e-4)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_warp_of_rotated_frame_equals_upright(bench, k):
    rgb = bench[0]
    phys = cv2.rotate(rgb, {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}[k])
    for roi in ROIS[:2]:
        for interp in (M.INTERP_CV8U, M.INTERP_FLOAT):
            a = M.warp(M.image_rgb(rgb, 0), roi, 256, 256, M.BORDER_REPLICATE, interp, 1.0, 0.0)
            b = M.warp(M.image_rgb(phys, k), roi, 256, 256, M.BORDER_REPLICATE, interp, 1.0, 0.0)
            assert (np.abs(a - b) > 1.0).mean() < 1e-3, (k, interp, np.abs(a - b).max())


# ------------------------------------------------------------------------------------------------ detector
def test_decode_nms_projection_roi(bench):
    rgb, ref = bench
    rb, rs = ref["rb"], ref["rs"]
    dets, n = M.decode(rb.reshape(-1), rs, M.anchors())
    rd = R.decode(rb, rs)
    assert n == len(rd) and n > 0
    for i in range(n):
        assert dets[i].score == pytest.approx(rd[i]["s"], abs=1e-7)
        assert np.abs(dets[i].box() - rd[i]["box"]).max() < 1e-6
        assert np.abs(dets[i].kps() - rd[i]["kp"]).max() < 1e-6
    out, m = M.nms(dets, n)
    rn = R.nms(rd)
    assert m == len(rn)
    for i in range(m):
        assert out[i].score == pytest.approx(rn[i]["s"], abs=1e-7)
        assert np.abs(out[i].box() - rn[i]["box"]).max() < 1e-6
        assert np.abs(out[i].kps() - rn[i]["kp"]).max() < 1e-6
    lb = M.Roi(*R.letterbox(W, H), 0.0)
    p = M.project(out[0], lb, W, H)
    rp = R.project(rn[0], (*R.letterbox(W, H), 0.0), W, H)
    assert np.abs(p.box() - rp["box"]).max() < 1e-6 and np.abs(p.kps() - rp["kp"]).max() < 1e-6
    roi = M.roi_from_detection(p, W, H)
    rr = R.roi_from_detection(rp, W, H)
    assert np.allclose(roi.tuple()[:4], rr[:4], atol=1e-3) and roi.rotation == pytest.approx(rr[4], abs=1e-5)


def test_decode_int8_tensors(bench):
    """Quantised detector outputs (int8 + scale / zero point) decode like their dequantised floats."""
    rb, rs = bench[1]["rb"], bench[1]["rs"]
    sr, zr = float(np.abs(rb).max()) / 127.0, 0
    ss, zs = 0.2, -10
    qr = np.clip(np.round(rb / sr) + zr, -128, 127).astype(np.int8)
    qs = np.clip(np.round(rs / ss) + zs, -128, 127).astype(np.int8)
    dq, n = M.decode(M.tensor_q(qr.reshape(-1), sr, zr), M.tensor_q(qs, ss, zs), M.anchors())
    rd = R.decode(((qr.astype(np.float64) - zr) * sr).astype(np.float32), ((qs.astype(np.float64) - zs) * ss).astype(np.float32))
    assert n == len(rd) > 0
    for i in range(n):
        assert np.abs(dq[i].box() - rd[i]["box"]).max() < 1e-6 and dq[i].score == pytest.approx(rd[i]["s"], abs=1e-6)


def test_nms_synthetic():
    rng = np.random.default_rng(5)
    dets = []
    for c in rng.uniform(0.2, 0.8, (6, 2)):
        for _ in range(int(rng.integers(1, 6))):
            xy = c + rng.normal(0, 0.01, 2)
            s = rng.uniform(0.05, 0.12)
            dets.append(dict(s=float(rng.uniform(0.5, 1.0)), box=np.r_[xy - s, xy + s], kp=xy + rng.normal(0, 0.02, (6, 2))))
    arr = (M.Detection * len(dets))()
    for i, d in enumerate(dets):
        arr[i].xmin, arr[i].ymin, arr[i].xmax, arr[i].ymax = (float(v) for v in d["box"])
        for k in range(6):
            arr[i].kp[k][0], arr[i].kp[k][1] = float(d["kp"][k, 0]), float(d["kp"][k, 1])
        arr[i].score = d["s"]
        d["box"] = arr[i].box()
        d["kp"] = arr[i].kps()
        d["s"] = float(arr[i].score)
    out, m = M.nms(arr, len(dets))
    rn = R.nms(dets)
    assert m == len(rn)
    for i in range(m):
        assert np.abs(out[i].box() - rn[i]["box"]).max() < 1e-6 and out[i].score == pytest.approx(rn[i]["s"])


# ------------------------------------------------------------------------------------------------ landmarks and tracking
def test_landmark_decode(bench):
    ref = bench[1]
    lm, p = M.landmarks_decode(ref["raw"], np.array([ref["logit"]], np.float32), ref["roi"], W, H)
    rl, rp = R.landmarks_decode(ref["raw"], ref["logit"], ref["roi"], W, H)
    assert p == pytest.approx(rp, abs=1e-7)
    assert (np.abs(lm - rl)[:, :2] * [W, H]).max() < 1e-3 and np.abs(lm[:, 2] - rl[:, 2]).max() < 1e-6
    s = float(np.abs(ref["raw"]).max()) / 127.0
    q = np.clip(np.round(ref["raw"] / s), -128, 127).astype(np.int8)
    lq, _ = M.landmarks_decode(M.tensor_q(q, s, 0), M.tensor_q(np.array([100], np.int8), 0.05, 0), ref["roi"], W, H)
    rq, _ = R.landmarks_decode(q.astype(np.float64) * s, 5.0, ref["roi"], W, H)
    assert (np.abs(lq - rq)[:, :2] * [W, H]).max() < 1e-3


def _landmark_sets(bench):
    sets = [bench[1]["lm"].astype(np.float32)]
    p = ROOT / "tests" / "data" / "lbw_frames_200.npz"
    if p.exists():
        sets += list(np.load(p)["landmarks"][::10].astype(np.float32))
    return sets


def test_roi_iou():
    L = M.load()
    a = M.roi((100.0, 100.0, 40.0, 20.0, 0.0))
    for b, want in (((100.0, 100.0, 40.0, 20.0, 0.7), 1.0),                # rotation is ignored (MediaPipe's TODO)
                    ((120.0, 100.0, 40.0, 20.0, 0.0), 400.0 / 1200.0),     # half overlap: 20 x 20 of 800 + 800 - 400
                    ((100.0, 110.0, 20.0, 20.0, 0.0), 200.0 / 1000.0),     # 20 x 10 inside both
                    ((200.0, 100.0, 40.0, 20.0, 0.0), 0.0)):               # apart
        bb = M.roi(b)
        assert L.mpg_roi_iou(C.byref(a), C.byref(bb)) == pytest.approx(want, abs=1e-6), b
        assert L.mpg_roi_iou(C.byref(bb), C.byref(a)) == pytest.approx(want, abs=1e-6)


def test_warp_rejects_non_finite_and_absurd_roi(bench):
    """A NaN or infinite ROI (or one beyond 1e6 px) is refused before any fixed-point arithmetic and nothing is written."""
    L = M.load()
    img = M.image_rgb(bench[0])
    out = np.full((64, 64, 3), 7.0, np.float32)
    o = M.WarpOpts(M.BORDER_REPLICATE, M.INTERP_CV8U, M.OUT_FLOAT, 1.0, 0.0, 0.0, 0)
    nan, inf = float("nan"), float("inf")
    for r in ((nan, 100, 50, 50, 0), (100, 100, 50, 50, nan), (100, 100, inf, 50, 0), (2e6, 100, 50, 50, 0), (100, 100, 50, 5e6, 0),
              (100, 100, 50, 50, 1e9)):
        assert L.mpg_warp(C.byref(img), C.byref(M.roi(r)), 64, 64, C.byref(o), out.ctypes.data) == -1, r
    assert (out == 7.0).all()
    assert L.mpg_warp(C.byref(img), C.byref(M.roi((100, 100, 50, 50, 0.3))), 64, 64, C.byref(o), out.ctypes.data) == 0


def test_decode_keeps_highest_scores_when_full():
    """With max_out smaller than the number of passing anchors, the decoder keeps the max_out highest scores (later
    stride-16 anchors of a large face replace weaker early ones) instead of the first ones in anchor order."""
    L = M.load()
    rng = np.random.default_rng(11)
    reg = np.zeros((896, 16), np.float32)
    reg[:, 2:4] = 10.0
    logit = np.full(896, -50.0, np.float32)
    idx = rng.choice(896, 60, replace=False)
    logit[idx] = rng.uniform(0.5, 6.0, 60).astype(np.float32)
    logit[890] = 9.0                                                       # the strongest is near the end
    full, n_full = M.decode(reg.reshape(-1), logit, M.anchors())
    assert n_full == 61
    for k in (1, 5, 20):
        out = (M.Detection * k)()
        n = L.mpg_detector_decode(C.byref(M.tensor_f(reg.reshape(-1))), C.byref(M.tensor_f(logit)), M.fptr(M.anchors()), 0.5, out, k)
        assert n == k
        got = sorted((out[i].score for i in range(n)), reverse=True)
        want = sorted((full[i].score for i in range(n_full)), reverse=True)[:k]
        assert np.allclose(got, want, rtol=0, atol=0), (k, got[:3], want[:3])


def test_nms_does_not_change_its_input():
    rng = np.random.default_rng(2)
    arr = (M.Detection * 12)()
    for i in range(12):
        x, y = rng.uniform(0.2, 0.7, 2)
        arr[i].xmin, arr[i].ymin, arr[i].xmax, arr[i].ymax = float(x), float(y), float(x + 0.1), float(y + 0.1)
        arr[i].score = float(rng.uniform(0.5, 1.0))
    before = bytes(arr)
    M.nms(arr, 12)
    assert bytes(arr) == before


def test_tracking_roi(bench):
    for lm in _landmark_sets(bench):
        a = M.roi_from_landmarks(lm, W, H).tuple()
        b = R.roi_from_landmarks(lm.astype(np.float64), W, H)
        assert np.abs(np.array(a[:4]) - b[:4]).max() < 2e-3 and abs(a[4] - b[4]) < 1e-5


def test_face_geometry_vs_numpy(bench):
    """float32 C (MediaPipe's own precision) against the float64 numpy port: rotation entries within 2e-5, translation (cm,
    tens of cm away) within 2e-3."""
    worst_r = worst_t = 0.0
    for lm in _landmark_sets(bench):
        Mc, rc = M.face_geometry(lm, W, H)
        assert rc == 0
        Mr = R.geometry(lm.astype(np.float64), W, H)
        worst_r = max(worst_r, np.abs(Mc[:3, :3] - Mr[:3, :3]).max())
        worst_t = max(worst_t, np.abs(Mc[:3, 3] - Mr[:3, 3]).max())
    print(f"geometry: rotation/scale max diff {worst_r:.2e}, translation max diff {worst_t:.2e} cm")
    assert worst_r < 2e-5 and worst_t < 2e-3


def test_geometry_degenerate():
    lm = np.full((478, 3), 0.5, np.float32)
    assert M.face_geometry(lm, W, H)[1] != 0


def test_svd3_and_procrustes():
    L = M.load()
    rng = np.random.default_rng(1)
    for _ in range(50):
        A = rng.normal(size=(3, 3)).astype(np.float32)
        U, S, V = (np.zeros(9, np.float32), np.zeros(3, np.float32), np.zeros(9, np.float32))
        L.mpg_svd3(M.fptr(A.ravel().copy()), M.fptr(U), M.fptr(S), M.fptr(V))
        U, V = U.reshape(3, 3), V.reshape(3, 3)
        assert np.abs(U @ np.diag(S) @ V.T - A).max() < 1e-5
        assert np.abs(S - np.linalg.svd(A.astype(np.float64))[1]).max() < 1e-5
        assert np.abs(U.T @ U - np.eye(3)).max() < 1e-5 and np.abs(V.T @ V - np.eye(3)).max() < 1e-5
    canon, w = R.canonical()
    idx = np.flatnonzero(w)
    src = canon[:, idx]
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    tgt = 1.7 * q @ src + np.array([[3.0], [-2.0], [40.0]]) + rng.normal(0, 0.01, src.shape)
    Mc = np.zeros(16, np.float32)
    rc = L.mpg_procrustes(M.fptr(M.f32(src).ravel()), M.fptr(M.f32(tgt).ravel()), M.fptr(M.f32(w[idx])), len(idx), M.fptr(Mc))
    assert rc == 0
    assert np.abs(Mc.reshape(4, 4) - R.weop(src, tgt, w[idx])).max() < 1e-4


# ------------------------------------------------------------------------------------------------ lens
def test_lens():
    ln = M.lens_from_fov(M.LENS_KB, 140.0, W, H)
    assert ln.fx == pytest.approx(0.5 * math.hypot(W, H) / math.radians(70.0), rel=1e-6)
    L = M.load()
    k = (0.05, -0.01, 0.002, 0.0)
    lk = M.lens(M.LENS_KB, W, H, 330.0, 331.0, 318.0, 242.0, k)
    lp = M.lens(M.LENS_PINHOLE, W, H, 500.0, 500.0, 320.0, 240.0, (-0.1, 0.01, 0.0, 0.0))
    ray = np.zeros(3, np.float32)
    for px in ((10.0, 20.0), (320.0, 240.0), (600.0, 400.0), (100.5, 470.25)):
        L.mpg_lens_pixel_to_ray(C.byref(lk), px[0], px[1], M.fptr(ray))
        x, y = (px[0] - 318.0) / 330.0, (px[1] - 242.0) / 331.0
        r = math.hypot(x, y)
        if r > 0:
            th = r
            for _ in range(50):
                fv = th * (1 + k[0] * th ** 2 + k[1] * th ** 4 + k[2] * th ** 6)
                df = 1 + 3 * k[0] * th ** 2 + 5 * k[1] * th ** 4 + 7 * k[2] * th ** 6
                th -= (fv - r) / df
            ref = np.array([math.sin(th) * x / r, math.sin(th) * y / r, math.cos(th)])
            assert np.abs(ray - ref).max() < 2e-6
        L.mpg_lens_pixel_to_ray(C.byref(lp), px[0], px[1], M.fptr(ray))
        x, y = (px[0] - 320.0) / 500.0, (px[1] - 240.0) / 500.0
        r = math.hypot(x, y)
        if r > 0:
            t = r
            for _ in range(50):
                fv = t * (1 - 0.1 * t ** 2 + 0.01 * t ** 4)
                df = 1 - 0.3 * t ** 2 + 0.05 * t ** 4
                t -= (fv - r) / df
            th = math.atan(t)
            ref = np.array([math.sin(th) * x / r, math.sin(th) * y / r, math.cos(th)])
            assert np.abs(ray - ref).max() < 2e-6


def test_ray_rotation():
    L = M.load()
    rng = np.random.default_rng(3)
    for _ in range(20):
        a = rng.normal(size=3)
        a[2] = abs(a[2]) + 0.3
        a /= np.linalg.norm(a)
        Rn = np.zeros(9, np.float32)
        L.mpg_ray_rotation(M.fptr(M.f32(a)), M.fptr(Rn))
        Rn = Rn.reshape(3, 3)
        assert np.abs(Rn @ a - [0, 0, 1]).max() < 1e-6 and np.abs(Rn @ Rn.T - np.eye(3)).max() < 1e-6


def _fast_yuv_reference(Y, U, V, roi, full):
    """numpy model of the plane-wise YUV mode with the CV8U interpolation (interior pixels): Y by the classic 8-bit warp, U
    and V bilinear on their planes at (x / 2 - 1/4, y / 2 - 1/4) with 1/64 weights, the fixed-point BT.601 conversion."""
    yw = R.cv_classic_warp(np.repeat(Y[..., None], 3, -1), roi, 256, 256, True, u8=True)[..., 0]
    cx, cy, w, h, rot = (np.float32(v) for v in roi)
    ang = np.float32(float(np.float32(rot * np.float32(180.0))) / math.pi)
    ar = float(ang) * math.pi / 180.0
    b = np.float32(np.float32(math.cos(ar)) * np.float32(0.5))
    a = np.float32(np.float32(math.sin(ar)) * np.float32(0.5))
    p0x, p0y = np.float32(np.float32(cx - a * h) - b * w), np.float32(np.float32(cy + b * h) - a * w)
    p1x, p1y = np.float32(np.float32(cx + a * h) - b * w), np.float32(np.float32(cy - b * h) - a * w)
    p2x, p2y = np.float32(np.float32(2.0) * cx - p0x), np.float32(np.float32(2.0) * cy - p0y)
    u, v = np.meshgrid(np.arange(256.0), np.arange(256.0))
    xs = float(p1x) + u * ((float(p2x) - float(p1x)) / 256) + v * ((float(p0x) - float(p1x)) / 256)
    ys = float(p1y) + u * ((float(p2y) - float(p1y)) / 256) + v * ((float(p0y) - float(p1y)) / 256)
    X, Yq = np.floor(xs * 32 + 0.5).astype(np.int64), np.floor(ys * 32 + 0.5).astype(np.int64)
    xc, yc = X - 16, Yq - 16                                     # chroma point in 1/64 chroma pixels
    i0, j0, fx, fy = xc >> 6, yc >> 6, xc & 63, yc & 63
    Hh, Wh = U.shape

    def bil(P):
        P = P.astype(np.int64)
        g = lambda i, j: P[np.clip(j, 0, Hh - 1), np.clip(i, 0, Wh - 1)]  # noqa: E731
        acc = (g(i0, j0) * (64 - fx) + g(i0 + 1, j0) * fx) * (64 - fy) + (g(i0, j0 + 1) * (64 - fx) + g(i0 + 1, j0 + 1) * fx) * fy
        return ((acc + 32) >> 6) - 128 * 64
    u6, v6 = bil(U), bil(V)
    yi = yw.astype(np.int64)
    if full:
        y20 = yi << 20
        r, g, b = y20 + 22970 * v6, y20 - 5638 * u6 - 11700 * v6, y20 + 29032 * u6
    else:
        y20 = 19077 * (yi - 16) * 64
        r, g, b = y20 + 26149 * v6, y20 - 6419 * u6 - 13320 * v6, y20 + 33050 * u6
    return np.clip((np.stack([r, g, b], -1) + (1 << 19)) >> 20, 0, 255).astype(np.float64)


@pytest.mark.parametrize("full", [True, False])
def test_yuv420_fast_mode(bench, full):
    rgb = bench[0]
    if full:
        Y, U, V = R.rgb_to_i420_full(rgb)
    else:
        yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).ravel()
        Y, U, V = yuv[:W * H].reshape(H, W), yuv[W * H:W * H * 5 // 4].reshape(H // 2, W // 2), yuv[W * H * 5 // 4:].reshape(H // 2, W // 2)
    mat = M.YUV_FULL if full else M.YUV_LIMITED
    i420 = np.concatenate([Y.ravel(), U.ravel(), V.ravel()])
    nv12 = np.concatenate([Y.ravel(), np.stack([U.ravel(), V.ravel()], 1).ravel()])
    for roi in ROIS[:3]:
        a = M.warp(M.image_i420(i420, W, H, matrix=mat, fast=True), roi, 256, 256, M.BORDER_REPLICATE, M.INTERP_CV8U, 1.0, 0.0)
        b = M.warp(M.image_nv12(nv12, W, H, matrix=mat, fast=True), roi, 256, 256, M.BORDER_REPLICATE, M.INTERP_CV8U, 1.0, 0.0)
        assert np.array_equal(a, b)
        ref = _fast_yuv_reference(Y, U, V, roi, full)
        d = np.abs(a - ref)
        assert d.max() <= (1 if M.EXACT_SETUP else 4) and (d > 0).mean() < 0.002, (d.max(), (d > 0).mean())  # border: float path
        ex = M.warp(M.image_i420(i420, W, H, matrix=mat), roi, 256, 256, M.BORDER_REPLICATE, M.INTERP_CV8U, 1.0, 0.0)
        de = np.abs(a - ex)
        print(f"fast vs exact YUV path, roi {roi[:2]}: mean {de.mean():.3f} levels, p99 {np.percentile(de, 99):.1f}, max {de.max():.0f}")
        assert de.mean() < 1.0
    # zero border (the detector letterbox): fully outside pixels are black in both modes
    x_fast, _ = M.detector_input(M.image_i420(i420, W, H, matrix=mat, fast=True))
    x_ex, _ = M.detector_input(M.image_i420(i420, W, H, matrix=mat))
    assert np.array_equal(x_fast[:15], x_ex[:15]) and (x_fast[:15] == -1.0).all()
    assert np.abs(x_fast - x_ex).mean() < 1.0 / 127.5
