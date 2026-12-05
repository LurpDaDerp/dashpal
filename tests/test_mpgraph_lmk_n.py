"""Landmark input size n at runtime (R192 student: 192 x 192): mpg_warp_landmark_input_n / mpg_landmarks_decode_n."""
from __future__ import annotations

import ctypes as C
import math

import numpy as np

import mpgraph_lib as M

W, H = 640, 480
ROIS = [(330.5, 252.4, 241.7, 241.7, -0.043), (300.25, 260.75, 180.5, 200.25, 0.61), (20.0, 470.0, 150.0, 120.0, 1.3)]


def _frame():
    rng = np.random.default_rng(7)
    return M.image_i420(rng.integers(0, 256, W * H * 3 // 2, dtype=np.uint8), W, H, fast=True)


def test_n256_is_the_fixed_size_byte_for_byte():
    img = _frame()
    for r in ROIS:
        assert np.array_equal(M.landmark_input(img, r), M.landmark_input(img, r, n=256))
    raw = np.random.default_rng(3).uniform(-20, 280, M.NUM_LM * 3).astype(np.float32)
    for r in ROIS:
        a, pa = M.landmarks_decode(raw, [0.3], r, W, H)
        b, pb = M.landmarks_decode(raw, [0.3], r, W, H, n=256)
        assert np.array_equal(a, b) and pa == pb


def _expect(raw, r, n):
    """Tensor (x, y, z) in n-pixel units -> image-normalised landmarks by the ROI's similarity map (MediaPipe)."""
    cx, cy, w, h, rot = r
    c, s = math.cos(rot), math.sin(rot)
    x, y, z = raw[:, 0] / n - 0.5, raw[:, 1] / n - 0.5, raw[:, 2] / n
    zs = math.hypot(w * c / W, w * s / H)                                         # MediaPipe's z scale
    return np.stack([(cx + c * w * x - s * h * y) / W, (cy + s * w * x + c * h * y) / H, z * zs], 1)


def test_decode_192_maps_the_tensor_to_the_same_roi():
    """A known 192 output: the tensor centre lands on the ROI centre, every point decodes by the ROI map, and the same point
    from a 256 model (tensor units scaled by 256 / 192) decodes to the same place."""
    rng = np.random.default_rng(5)
    for r in ROIS:
        raw = rng.uniform(0, 192, (M.NUM_LM, 3)).astype(np.float32)
        raw[0], raw[1], raw[2] = (96, 96, 0), (0, 0, 0), (192, 192, 19.2)
        lm, _ = M.landmarks_decode(raw.reshape(-1), [0.0], r, W, H, n=192)
        np.testing.assert_allclose(lm, _expect(raw.astype(np.float64), r, 192), atol=2e-6)
        np.testing.assert_allclose(lm[0, :2], [r[0] / W, r[1] / H], atol=1e-6)
        lm256, _ = M.landmarks_decode((raw * np.float32(256 / 192)).reshape(-1), [0.0], r, W, H)
        np.testing.assert_allclose(lm, lm256, atol=2e-6)


def test_crop_192_samples_the_same_roi():
    """The 192 crop covers the same source pixels: on a ramp its mean and corners match the 256 crop's."""
    ramp = np.arange(W)[None, :] * 0.25 + np.arange(H)[:, None] * 0.25
    Y = np.clip(ramp, 0, 255).astype(np.uint8)
    img = M.image_i420(np.concatenate([Y.ravel(), np.full(W * H // 2, 128, np.uint8)]), W, H, fast=True)
    r = (320.0, 240.0, 200.0, 200.0, 0.0)
    a, b = M.landmark_input(img, r, n=256), M.landmark_input(img, r, n=192)
    assert b.shape == (192, 192, 3)
    assert abs(float(a.mean()) - float(b.mean())) < 1.5 / 255
    assert abs(float(a[0, 0, 0]) - float(b[0, 0, 0])) < 1.5 / 255
    assert abs(float(a[-1, -1, 0]) - float(b[-1, -1, 0])) < 1.5 / 255
    lm = np.zeros(1434, np.float32)
    rc = M.load().mpg_landmarks_decode_n(C.byref(M.tensor_f(np.zeros(1434, np.float32))), None, C.byref(M.roi(r)), W, H, 8,
                                         M.fptr(lm), None)
    assert rc != 0                                                                  # n out of range
