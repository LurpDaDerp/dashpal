"""Reference (numpy, float32) of everything the firmware does in C around the two NPU graphs. The manifest spec and the golden
vectors are generated from this file; the C code in firmware/we2/mpgraph must match it.

Per frame:
  1. features (98 x 4) from the 478 landmarks (gaze-deploy gaze2/landmarks.py landmarks_to_features), see features_from_landmarks
  2. gathers: head tokens = features[HEAD_TOKENS, 0:2] (40 x 2), eye tokens = features[0:62, 0:4] (62 x 4)
  3. graph A (NPU): head tokens -> a6
  4. rot6d(a6) -> R (3 x 3, columns b1, b2, b3); graph B input = R row-major (9)
  5. graph B (NPU): eye tokens, R -> e3
  6. e = e3 / max(|e3|, 1e-12); g_ray = R e; g_ray /= max(|g_ray|, 1e-12)
  7. ray_to_cam: g_cam = Rn(ray)^T g_ray, ray = unit camera->face ray through the midpoint of landmarks 33 and 263 (lens model)

Gaze-valid rule (FRAME flag bit 1; when it is off the engine falls back to head-only):
  a. before the features: every used landmark finite, s >= S_MIN_PX, w_R >= W_MIN_PX and w_L >= W_MIN_PX (landmarks_ok)
  b. before graph A: every feature finite and |feature| <= FEATURE_LIMIT, the int16 input range of both graphs (inputs_in_range);
     beyond it the inputs would saturate and the quantised model would no longer follow the float model
  c. after graph A: |a[0:3]| >= VEC_MIN and |u| >= VEC_MIN (rot6d_ok)
  d. after graph B: |e3| >= VEC_MIN and |R e| >= VEC_MIN (post_ok)
"""
from __future__ import annotations

import numpy as np

from gdref.landmarks import EYE_CORNERS, MODEL_LANDMARKS, OUTER_CORNERS, TOKEN_SIDE

N_TOKENS = 98
EYE_TOKENS = list(range(62))                                     # tokens 0-61: eye contours, irises, brows (both eyes)
_POS = {lm: i for i, lm in enumerate(MODEL_LANDMARKS)}
HEAD_TOKENS = list(range(62, 98)) + [_POS[c] for s in ("right", "left") for c in EYE_CORNERS[s]]   # 36 rigid + corners 33, 133, 263, 362
assert HEAD_TOKENS[-4:] == [0, 8, 31, 39]
NORM_EPS = 1e-12
F32 = np.float32
FEATURE_LIMIT = 8.0     # graph token inputs cover [-8, 8] (scale 8 / 32767); a frame with any |feature| above it: gaze invalid
S_MIN_PX = 10.0         # outer eye-corner distance (landmarks 33, 263) in pixels of the virtual upright frame
W_MIN_PX = 1.0          # eye width (corner distance) in pixels, each eye
VEC_MIN = 1e-6          # rot6d / post vectors shorter than this: gaze invalid


def features_from_landmarks(lm, width, height):
    """Float32 twin of landmarks_to_features for one frame: lm (478, >=2) normalised (x/W, y/H) -> (98, 4) float32.
    Keeps the subtraction before the division, as the C code must."""
    W, H = F32(width), F32(height)
    px = np.stack([lm[:, 0].astype(F32) * W, lm[:, 1].astype(F32) * H], -1)
    a, b = OUTER_CORNERS
    c = F32(0.5) * (px[a] + px[b])
    s = F32(np.sqrt(np.sum((px[a] - px[b]) ** 2, dtype=F32)))
    sel = px[MODEL_LANDMARKS]
    face = (sel - c) / s
    local = face.copy()
    for side_id, side in enumerate(("right", "left")):
        i, j = EYE_CORNERS[side]
        ce = F32(0.5) * (px[i] + px[j])
        w = F32(np.sqrt(np.sum((px[i] - px[j]) ** 2, dtype=F32)))
        m = TOKEN_SIDE == side_id
        local[m] = (sel[m] - ce) / w
    return np.concatenate([face, local], -1).astype(F32)


def _used_landmarks():
    a, b = OUTER_CORNERS
    return sorted(set(MODEL_LANDMARKS) | {a, b} | set(EYE_CORNERS["right"]) | set(EYE_CORNERS["left"]))


USED_LANDMARKS = _used_landmarks()


def landmarks_ok(lm, width, height):
    """Rule a: True if the features of this frame (lm (478, >=2) normalised) are defined."""
    lm = np.asarray(lm)
    if not np.isfinite(lm[USED_LANDMARKS, :2]).all():
        return False
    px = np.stack([lm[:, 0].astype(F32) * F32(width), lm[:, 1].astype(F32) * F32(height)], -1)
    d = lambda i, j: float(np.sqrt(np.sum((px[i] - px[j]) ** 2, dtype=F32)))  # noqa: E731
    a, b = OUTER_CORNERS
    return d(a, b) >= S_MIN_PX and d(*EYE_CORNERS["right"]) >= W_MIN_PX and d(*EYE_CORNERS["left"]) >= W_MIN_PX


def inputs_in_range(feat):
    """Rule b: features (..., 98, 4) -> bool (...): every value finite and |value| <= FEATURE_LIMIT (all 392 values feed a graph)."""
    f = np.asarray(feat, F32)
    return (np.isfinite(f) & (np.abs(f) <= F32(FEATURE_LIMIT))).all((-1, -2))


def rot6d_ok(a6):
    """Rule c: a6 (..., 6) -> bool (...)."""
    a6 = np.asarray(a6, F32)
    n1 = np.sqrt(np.sum(a6[..., 0:3] ** 2, -1, dtype=F32))
    b1 = a6[..., 0:3] / np.maximum(n1, F32(NORM_EPS))[..., None]
    u = a6[..., 3:6] - np.sum(b1 * a6[..., 3:6], -1, keepdims=True, dtype=F32) * b1
    nu = np.sqrt(np.sum(u * u, -1, dtype=F32))
    return np.isfinite(a6).all(-1) & (n1 >= F32(VEC_MIN)) & (nu >= F32(VEC_MIN))


def post_ok(R, e3):
    """Rule d: R (..., 3, 3), e3 (..., 3) -> bool (...)."""
    e3 = np.asarray(e3, F32)
    ne = np.sqrt(np.sum(e3 * e3, -1, dtype=F32))
    e = e3 / np.maximum(ne, F32(NORM_EPS))[..., None]
    g = np.einsum("...ij,...j->...i", np.asarray(R, F32), e)
    return np.isfinite(e3).all(-1) & (ne >= F32(VEC_MIN)) & (np.sqrt(np.sum(g * g, -1, dtype=F32)) >= F32(VEC_MIN))


def gather(feat):
    """features (..., 98, 4) -> head tokens (..., 40, 2), eye tokens (..., 62, 4)."""
    feat = np.asarray(feat, F32)
    return np.ascontiguousarray(feat[..., HEAD_TOKENS, 0:2]), np.ascontiguousarray(feat[..., EYE_TOKENS, 0:4])


def _normalize(v):
    v = np.asarray(v, F32)
    n = np.sqrt(np.sum(v * v, axis=-1, keepdims=True, dtype=F32))
    return (v / np.maximum(n, F32(NORM_EPS))).astype(F32)


def rot6d(a6):
    """(..., 6) -> (..., 3, 3) with columns b1, b2, b3 (Gram-Schmidt, gaze-deploy gaze2/model.py rot6d)."""
    a6 = np.asarray(a6, F32)
    b1 = _normalize(a6[..., 0:3])
    a2 = a6[..., 3:6]
    b2 = _normalize(a2 - np.sum(b1 * a2, axis=-1, keepdims=True, dtype=F32) * b1)
    b3 = np.cross(b1, b2).astype(F32)
    return np.stack([b1, b2, b3], -1).astype(F32)


def post(R, e3):
    """R (..., 3, 3), e3 (..., 3) -> e, g_ray (unit, float32)."""
    e = _normalize(e3)
    g = np.einsum("...ij,...j->...i", R.astype(F32), e).astype(F32)
    return e, _normalize(g)


def ray_rotation(ray):
    """Rn with Rn @ unit(ray) = (0, 0, 1) (gaze-deploy gaze2/geometry.py ray_rotation), float64."""
    a = np.asarray(ray, np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    v = np.stack([a[..., 1], -a[..., 0], np.zeros_like(a[..., 0])], axis=-1)
    vx = np.zeros(a.shape[:-1] + (3, 3))
    vx[..., 0, 1], vx[..., 0, 2] = -v[..., 2], v[..., 1]
    vx[..., 1, 0], vx[..., 1, 2] = v[..., 2], -v[..., 0]
    vx[..., 2, 0], vx[..., 2, 1] = -v[..., 1], v[..., 0]
    return np.eye(3) + vx + vx @ vx / (1.0 + a[..., 2])[..., None, None]


def ray_to_cam(g_ray, ray):
    """g_cam = Rn(ray)^T g_ray, renormalised."""
    g = np.einsum("...ji,...j->...i", ray_rotation(ray), np.asarray(g_ray, np.float64))
    return g / np.linalg.norm(g, axis=-1, keepdims=True)


def quantize(x, scale, zp, dtype):
    """q = clamp(roundf(x / scale) + zp) with roundf = round half away from zero (C roundf, TFLite's TfLiteRound)."""
    info = np.iinfo(dtype)
    v = np.asarray(x, np.float32) / np.float32(scale)
    q = np.sign(v) * np.floor(np.abs(v) + 0.5) + zp
    return np.clip(q, info.min, info.max).astype(dtype)


def dequantize(q, scale, zp):
    return ((np.asarray(q, np.int64) - zp) * scale).astype(F32)
