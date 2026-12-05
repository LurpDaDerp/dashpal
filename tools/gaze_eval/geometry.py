"""Geometry shared by the gaze evaluation harness (docs/gaze_eval/PROTOCOL.md sections 3-6).

Frames and signs (PROTOCOL 3): OpenCV camera frame, +x image right, +y down, +z forward; gaze vectors point from the eyes to the
target; looking into the camera is (0, 0, -1) for a face on the optical axis. yaw = atan2(x, -z) (+ = image right),
pitch = asin(-y) (+ = up). The gaze model works in the ray frame: g_ray = Rn(ray) g_cam with Rn the roll-free rotation taking the
camera -> eye-midpoint ray to +z (cside.ray_rotation); g_cam = Rn(ray)^T g_ray.

Pixel conventions: dataset intrinsics K = (fx, fy, cx, cy) are OpenCV (pixel i centre at i). mpgraph (the device) puts pixel i's
centre at i + 0.5, so a lens sent with SET_LENS is the OpenCV K' plus 0.5 on cx and cy (devpath.md 4).

Device mapping (PROTOCOL 4): undistort with the dataset's own distortion, then ONE similarity u' = s u + tx, v' = s v + ty with
s = f_dev / mean(fx, fy) and (tx, ty) mapping the dataset principal point onto the device principal point; K' = [s fx, s fy,
s cx + tx, s cy + ty]. If the face box (1.5 x the landmark box) leaves the frame, the minimal extra translation brings it in.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from tools.gaze_eval.a1_ceiling import ang, from_yaw_pitch, ray_rotation, unit, yaw_pitch  # noqa: F401  (re-exported)

DEV_W, DEV_H = 640, 480
DEV_F = 400.0 / math.tan(math.radians(31.0))          # firmware default: mpg_lens_from_fov(PINHOLE, 62 deg, 640, 480) = 665.71
DEV_C_MPG = (320.0, 240.0)                             # device principal point, mpgraph convention
DEV_C_CV = (DEV_C_MPG[0] - 0.5, DEV_C_MPG[1] - 0.5)    # the same point in OpenCV pixel coordinates
FACE_BOX_SCALE = 1.5                                   # PROTOCOL 4
EYE_SPAN_MM = 90.0                                     # PROTOCOL 4: outer-eye-corner distance for sets without intrinsics
OUTER = (33, 263)


# ------------------------------------------------------------------------------------------------ vectors and angles
def ang_err(a, b):
    """Angle between unit-normalised vectors, atan2(|a x b|, a . b), degrees (PROTOCOL 6)."""
    return ang(np.asarray(a, np.float64), np.asarray(b, np.float64))


def yaw_pitch_deg(g):
    g = np.atleast_2d(np.asarray(g, np.float64))
    return yaw_pitch(g)


def vec_from_yaw_pitch(yaw_deg, pitch_deg):
    return from_yaw_pitch(np.asarray(yaw_deg, np.float64), np.asarray(pitch_deg, np.float64))


def cam_from_ray(g_ray, ray):
    """g_cam = Rn(ray)^T g_ray."""
    return np.einsum("...ji,...j->...i", ray_rotation(ray), np.asarray(g_ray, np.float64))


def ray_from_cam(g_cam, ray):
    """g_ray = Rn(ray) g_cam."""
    return np.einsum("...ij,...j->...i", ray_rotation(ray), np.asarray(g_cam, np.float64))


def los(target, eye):
    """Line of sight unit(target - eye)."""
    return unit(np.asarray(target, np.float64) - np.asarray(eye, np.float64))


def ros_to_cv(v):
    """ROS camera_link (x forward, y left, z up) -> OpenCV (x right, y down, z forward): (-y, -z, x)."""
    v = np.asarray(v, np.float64)
    return np.stack([-v[..., 1], -v[..., 2], v[..., 0]], -1)


# ------------------------------------------------------------------------------------------------ lenses and rays
def distort_norm(xn, yn, dist):
    """OpenCV radial-tangential model (k1, k2, p1, p2[, k3]) on normalised coordinates."""
    d = np.zeros(5)
    if dist is not None:
        dd = np.asarray(dist, np.float64).ravel()
        d[:min(5, len(dd))] = dd[:5]
    k1, k2, p1, p2, k3 = d
    r2 = xn * xn + yn * yn
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    return xd, yd


def has_dist(dist):
    return dist is not None and np.any(np.abs(np.nan_to_num(np.asarray(dist, np.float64))) > 0)


def undistort_px(uv, K, dist):
    """Distorted OpenCV pixels (N, 2) -> undistorted pixels in the same K (K kept as the new camera matrix, PROTOCOL 4)."""
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    if not has_dist(dist):
        return uv.copy()
    fx, fy, cx, cy = K
    Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    out = cv2.undistortPoints(uv.reshape(-1, 1, 2), Km, np.asarray(dist, np.float64).ravel(), P=Km)
    return out.reshape(-1, 2)


def pixel_ray(uv, K, dist=None):
    """Unit camera rays through OpenCV pixels (undistorted first if dist is given)."""
    u = undistort_px(uv, K, dist)
    fx, fy, cx, cy = K
    r = np.stack([(u[:, 0] - cx) / fx, (u[:, 1] - cy) / fy, np.ones(len(u))], 1)
    return unit(r)


def landmark_ray(lm, w, h, K, dist=None):
    """Camera -> face ray through the pixel midpoint of landmarks 33 and 263 of normalised landmarks (one row).

    Pixel = lm * (w, h), the gdref / gaze-deploy convention used by the float caches (no half-pixel offset)."""
    lm = np.asarray(lm, np.float64)
    px = 0.5 * (lm[OUTER[0], :2] + lm[OUTER[1], :2]) * np.array([w, h], np.float64)
    return pixel_ray(px[None], K, dist)[0]


def project(P, K):
    """Pinhole projection of camera points (N, 3) -> OpenCV pixels (N, 2)."""
    P = np.atleast_2d(np.asarray(P, np.float64))
    fx, fy, cx, cy = K
    return np.stack([fx * P[:, 0] / P[:, 2] + cx, fy * P[:, 1] / P[:, 2] + cy], 1)


# ------------------------------------------------------------------------------------------------ the similarity
class Similarity:
    """u' = s u + tx, v' = s v + ty in OpenCV pixel coordinates (undistorted dataset image -> 640 x 480 device frame)."""

    def __init__(self, s, tx, ty):
        self.s, self.tx, self.ty = float(s), float(tx), float(ty)

    @classmethod
    def for_lens(cls, K, f_dev=DEV_F, c_dev_cv=DEV_C_CV):
        fx, fy, cx, cy = (float(v) for v in K)
        s = f_dev / (0.5 * (fx + fy))
        return cls(s, c_dev_cv[0] - s * cx, c_dev_cv[1] - s * cy)

    def apply(self, uv):
        uv = np.asarray(uv, np.float64)
        return np.stack([self.s * uv[..., 0] + self.tx, self.s * uv[..., 1] + self.ty], -1)

    def invert(self, uv):
        uv = np.asarray(uv, np.float64)
        return np.stack([(uv[..., 0] - self.tx) / self.s, (uv[..., 1] - self.ty) / self.s], -1)

    def shifted(self, dx, dy):
        return Similarity(self.s, self.tx + dx, self.ty + dy)

    def device_K(self, K):
        """OpenCV K' = [s fx, s fy, s cx + tx, s cy + ty]."""
        fx, fy, cx, cy = (float(v) for v in K)
        return np.array([self.s * fx, self.s * fy, self.s * cx + self.tx, self.s * cy + self.ty])

    def as_tuple(self):
        return (self.s, self.tx, self.ty)


def mpg_lens(K_cv):
    """The lens tuple for SET_LENS (fx, fy, cx, cy, k1, k2) from an OpenCV K': +0.5 on the principal point, no distortion."""
    fx, fy, cx, cy = (float(v) for v in K_cv)
    return (fx, fy, cx + 0.5, cy + 0.5, 0.0, 0.0)


def face_box(points_px, scale=FACE_BOX_SCALE):
    """(x0, y0, x1, y1): the landmark bounding box scaled by `scale` about its centre."""
    p = np.asarray(points_px, np.float64).reshape(-1, 2)
    p = p[np.isfinite(p).all(1)]
    lo, hi = p.min(0), p.max(0)
    c, half = 0.5 * (lo + hi), 0.5 * scale * (hi - lo)
    return np.array([c[0] - half[0], c[1] - half[1], c[0] + half[0], c[1] + half[1]])


def square_box(centre, side):
    c = np.asarray(centre, np.float64).ravel()
    return np.array([c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2])


def minimal_shift(box, w=DEV_W, h=DEV_H):
    """Smallest (dx, dy) that brings box inside [0, w] x [0, h]; an axis on which the box is larger than the frame is centred
    instead (design choice: no translation can contain it, centring loses the least on both sides)."""
    out = []
    for lo, hi, n in ((box[0], box[2], w), (box[1], box[3], h)):
        if hi - lo > n:
            out.append(n / 2 - 0.5 * (lo + hi))
        elif lo < 0:
            out.append(-lo)
        elif hi > n:
            out.append(n - hi)
        else:
            out.append(0.0)
    return float(out[0]), float(out[1])


def render(img, K, dist, sim, w=DEV_W, h=DEV_H):
    """The device frame: undistort `img` with (K, dist), then apply `sim`, in one resampling (BORDER_REPLICATE, never anisotropic).

    When s < 1 the source is first reduced with cv2.resize(INTER_AREA, fx = fy = s) (OpenCV then maps u_r = (u + 0.5) s - 0.5
    exactly), so the down-scale is area-averaged as in tools/we2/mount_data.render_mount; the remap then only applies the
    distortion and the sub-pixel translation (INTER_LINEAR)."""
    s = sim.s
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    u, v = (xs - sim.tx) / s, (ys - sim.ty) / s                      # undistorted dataset pixels
    if has_dist(dist):
        fx, fy, cx, cy = (float(q) for q in K)
        xd, yd = distort_norm((u - cx) / fx, (v - cy) / fy, dist)
        u, v = fx * xd + cx, fy * yd + cy
    src = img
    if s < 1.0:
        src = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        u, v = (u + 0.5) * s - 0.5, (v + 0.5) * s - 0.5
    return cv2.remap(src, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def device_landmarks(lm, w, h, K, dist, sim):
    """Float-cache landmarks (normalised to the w x h dataset image) -> normalised device-frame landmarks (x / 640, y / 480),
    for running the device gaze stage on float landmarks. Undistorted, mapped by sim, then shifted by +0.5 px into the
    mpgraph convention (x_norm * W is the mpgraph pixel). z is scaled with the image (unused by the gaze stage)."""
    lm = np.asarray(lm, np.float64)
    px = lm[:, :2] * np.array([w, h], np.float64)
    ud = undistort_px(px, K, dist)
    d = sim.apply(ud) + 0.5
    out = np.empty_like(lm)
    out[:, 0] = d[:, 0] / DEV_W
    out[:, 1] = d[:, 1] / DEV_H
    out[:, 2] = lm[:, 2] * w * sim.s / DEV_W
    return out.astype(np.float32)


def mpg_pixel_ray(uv_mpg, lens):
    """Unit ray through an mpgraph pixel for a pinhole SET_LENS tuple (mpg_lens_pixel_to_ray with k1 = k2 = 0)."""
    fx, fy, cx, cy = lens[:4]
    uv = np.atleast_2d(np.asarray(uv_mpg, np.float64))
    return unit(np.stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(uv))], 1))
