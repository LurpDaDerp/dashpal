"""Addendum 4: the camera model for re-rendered device frames (three arms that bracket the unmeasured camera).

No OV5647 pixel capture exists on disk (no PSF, no noise figure), so the camera is simulated from the sensor's register table and
stated assumptions, in three arms whose spread is the simulator's uncertainty:

  ideal   geometry.render as today: undistort + one similarity, INTER_AREA area average when shrinking, INTER_LINEAR remap.
          An ideal resize: no mosaic, no aliasing, no noise.
  sensor  the readout of OV5647_mipi_2lane_640x480.i (cis_sensor/cis_ov5647/): the scene is rendered at 4x the frame scale
          (2560 x 1920 'sensor pixels', one frame pixel = a 4 x 4 block, as the 4x decimation of the array; render scale 4 s, a
          sensor pixel centre x_s = 4 x_frame + 1.5), then sampled as a BGGR Bayer mosaic with 2 x 2 same-colour binning plus 2x
          skipping per axis (0x3814 / 0x3815 = 0x35: odd / even increments 3 / 5 = 4x subsampling; binning bits on in 0x3820 = 0x41,
          0x3821 = 0x07): output Bayer pixel j (parity p = j mod 2, pair k = j div 2) averages the two same-colour sensor pixels
          8 k + p + OFF + {0, 2} on each axis (4 sensor pixels per output pixel; OFF = 2 centres the paired samples on the ideal
          grid, leaving the +/- 0.375 frame px alternation of a pair-wise skip). Averaging (not summing) is assumed; the gain
          difference is absorbed by the AEC. Quantised to 10 bits, demosaiced bilinear (HW5x5 runs a demosaic of unknown kernel;
          bilinear is the assumption), rounded to 8 bits. The frame then goes to I420 as before.
  noise   sensor + shot and read noise on the binned raw before demosaic, at the production analogue gain:
            GAIN = 15.5x            measured: every logged console 'cam' line reads gain_x16 = 248 (build_hw/inject logs,
                                    build_orch/hw/grove_cam_vts984.log), the AGC ceiling 0x3A18/19 = 0x00F8
            FULL_WELL_E = 4000 e-   assumed (typical of a 1.4 um pixel; no OV5647 datasheet on disk)
            READ_NOISE_E = 3 e-     assumed (typical of a 1.4 um pixel at high gain)
          The render's 8-bit value is taken as the device's own 8-bit output for that scene (DN10 = 4 v); electrons per sensor
          pixel e = DN10 x FULL_WELL_E / 1023 / GAIN; the mean of 4 binned pixels has variance (e + READ_NOISE_E^2) / 4 (Gaussian
          approximation of shot noise); then 10-bit quantisation. At v = 60 this is about 4 grey levels (8 bit) SD per binned pixel.
          Seeded per row (seed argument), so the device run and the float landmarker run see the same frame.

Not modelled (unknown or not applicable to stills): lens PSF and defocus, motion blur, vignetting, defect-pixel correction, black
level, the WE2 pipeline's tone (the device frame is linear raw scaled to 8 bits; the datasets are gamma-encoded), white balance.
Where the source holds fewer than 4x the target's pixels the 4x render is an upsample and the mosaic's aliasing is under-
represented (the cache records native IOD / target for that flag).
"""
from __future__ import annotations

import cv2
import numpy as np

from tools.gaze_eval import geometry as G

ARMS = ("ideal", "sensor", "noise")
UP = 4
OFF = 2
GAIN = 15.5
FULL_WELL_E = 4000.0
READ_NOISE_E = 3.0
E_PER_DN10 = FULL_WELL_E / 1023.0 / GAIN
_RENDER = G.render          # kept before any caller patches geometry.render
_CACHE = {}


def _idx(n_out):
    j = np.arange(n_out)
    base = 8 * (j // 2) + (j % 2) + OFF
    return base, base + 2


def _consts(h, w):
    key = (h, w)
    if key not in _CACHE:
        r0, r1 = _idx(h)
        c0, c1 = _idx(w)
        ch = np.empty((h, w), np.int64)
        ch[0::2, 0::2], ch[0::2, 1::2], ch[1::2, 0::2], ch[1::2, 1::2] = 2, 1, 1, 0     # BGGR: B, G / G, R (RGB channel index)
        m = np.zeros((3, h, w), np.float32)
        for c in range(3):
            m[c] = ch == c
        _CACHE[key] = (r0, r1, c0, c1, ch, m)
    return _CACHE[key]


def bayer_bin_skip(rgb4, h=G.DEV_H, w=G.DEV_W):
    """(UP h, UP w, 3) render -> (h, w) binned + skipped BGGR raw (float, 8-bit scale)."""
    r0, r1, c0, c1, ch, _ = _consts(h, w)
    out = np.zeros((h, w), np.float32)
    for rr in (r0, r1):
        for cc in (c0, c1):
            out += rgb4[rr[:, None], cc[None, :], ch].astype(np.float32)
    return out * 0.25


def _render_at(img, K, dist, sim, xs, ys):
    """geometry.render's resampling at chosen output coordinates only (xs: columns, ys: rows, 1-D): the same undistortion,
    INTER_AREA pre-shrink when s < 1 and INTER_LINEAR remap with BORDER_REPLICATE (bit-equal to geometry.render on a full grid)."""
    s = sim.s
    X, Y = np.meshgrid(xs.astype(np.float64), ys.astype(np.float64))
    u, v = (X - sim.tx) / s, (Y - sim.ty) / s
    if G.has_dist(dist):
        fx, fy, cx, cy = (float(q) for q in K)
        xd, yd = G.distort_norm((u - cx) / fx, (v - cy) / fy, dist)
        u, v = fx * xd + cx, fy * yd + cy
    src = img
    if s < 1.0:
        src = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        u, v = (u + 0.5) * s - 0.5, (v + 0.5) * s - 0.5
    return cv2.remap(src, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def bayer_bin_skip_direct(img, K, dist, s4, h=G.DEV_H, w=G.DEV_W):
    """The binned + skipped BGGR raw (h, w; float, 8-bit scale) rendering only the sensor rows / columns the readout samples."""
    r0, r1, c0, c1, ch, _ = _consts(h, w)
    ru, ri = np.unique(np.concatenate([r0, r1]), return_inverse=True)
    cu, ci = np.unique(np.concatenate([c0, c1]), return_inverse=True)
    sub = _render_at(img, K, dist, s4, cu, ru)
    a0, a1 = ri[:h], ri[h:]
    b0, b1 = ci[:w], ci[w:]
    out = np.zeros((h, w), np.float32)
    for rr in (a0, a1):
        for cc in (b0, b1):
            out += sub[rr[:, None], cc[None, :], ch].astype(np.float32)
    return out * 0.25


def add_noise(raw8, rng):
    e = np.maximum(raw8 * 4.0 * E_PER_DN10, 0.0)
    sd = np.sqrt(e + READ_NOISE_E ** 2) / 2.0
    e = e + rng.standard_normal(e.shape).astype(np.float32) * sd
    return np.clip(np.round(e / E_PER_DN10), 0, 1023) / 4.0


KRB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4.0
KG = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4.0


def demosaic(raw):
    h, w = raw.shape
    m = _consts(h, w)[5]
    out = np.empty((h, w, 3), np.float32)
    for c in range(3):
        out[..., c] = cv2.filter2D((raw * m[c]).astype(np.float32), -1, KG if c == 1 else KRB, borderType=cv2.BORDER_REFLECT101)
    return out


def frame(img, K, dist, sim, arm="ideal", seed=0, w=G.DEV_W, h=G.DEV_H):
    """The 640 x 480 RGB uint8 device frame of one still under a camera arm."""
    if arm == "ideal":
        return _RENDER(img, K, dist, sim, w, h)
    if arm not in ARMS:
        raise ValueError(arm)
    s4 = G.Similarity(UP * sim.s, UP * sim.tx + 1.5, UP * sim.ty + 1.5)
    raw = bayer_bin_skip_direct(img, K, dist, s4, h, w)
    if arm == "noise":
        raw = add_noise(raw, np.random.default_rng(seed))
    else:
        raw = np.round(raw * 4.0) / 4.0
    return np.clip(np.round(demosaic(raw)), 0, 255).astype(np.uint8)
