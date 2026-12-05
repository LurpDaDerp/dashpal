"""Small 3-D helpers shared by the runtime, the calibrator and the decision layer.

Conventions (camera frame, OpenCV): x right, y down, z away from the camera. A gaze vector points from the eyes to what the
driver looks at, so looking into the camera is (0, 0, -1). Deviation frames take a centre direction to (0, 0, -1).
"""
from __future__ import annotations

import math

import numpy as np

FWD = np.array([0.0, 0.0, -1.0])
DOWN = np.array([0.0, 1.0, 0.0])


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def ray_rotation(a):
    """Roll-free rotation that takes the unit vector a to (0, 0, 1)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    if a[2] < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    v = np.array([a[1], -a[0], 0.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + a[2])


def ray_rotation_rt(a):
    """The runtime's variant of ray_rotation (no special case for a = (0, 0, -1)); kept separate so the runtime matches its
    reference bit for bit."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    v = np.array([a[1], -a[0], 0.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + a[2])


def q_of(c):
    """Rotation taking the centre c to (0, 0, -1) (the deviation frame)."""
    return ray_rotation(-np.asarray(c, float))


def q_of_rt(c):
    return ray_rotation_rt(-np.asarray(c, float))


def ang_deg(a, b):
    """Angle between two 3-vectors, degrees (atan2 form, accurate at small angles)."""
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    cx, cy, cz = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
    return math.degrees(math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), a0 * b0 + a1 * b1 + a2 * b2))


def smedian(X, init=None, tol=1e-7, maxit=50):
    """Spherical median (Weiszfeld) of unit rows X."""
    c = X.sum(0) if init is None else np.asarray(init, float)
    c = c / np.linalg.norm(c)
    for _ in range(maxit):
        ang = np.arctan2(np.linalg.norm(np.cross(X, c), axis=1), X @ c)
        cn = (X / np.maximum(ang, 1e-6)[:, None]).sum(0)
        cn /= np.linalg.norm(cn)
        done = np.linalg.norm(cn - c) < tol
        c = cn
        if done:
            break
    return c


def mean_rotation(Rs):
    """Chordal L2 mean of rotations (n, 3, 3), projected onto SO(3)."""
    U, _, Vt = np.linalg.svd(np.asarray(Rs).mean(0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def roll_of(Q, down_cam):
    """Roll angle (rad) of the down axis down_cam (camera frame) seen in the deviation frame of Q: 0 = image +y."""
    u = Q @ down_cam
    return math.atan2(u[0], u[1])


def deviation(Q, g, phi=0.0):
    """(yaw, pitch) degrees of g in the deviation frame Q, de-rolled by phi (rad). yaw + = image right after de-rolling (the
    driver's left for a camera facing the driver), pitch + = up."""
    d = Q @ g
    if phi:
        c, s = math.cos(phi), math.sin(phi)
        d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
    return math.degrees(math.atan2(d[0], -d[2])), math.degrees(math.asin(max(-1.0, min(1.0, -d[1]))))


def offset_dir(c, yaw_deg, pitch_deg):
    """Direction at deviation (yaw, pitch) from c (inverse of deviation with phi = 0)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    d = np.array([math.cos(p) * math.sin(y), -math.sin(p), -math.cos(p) * math.cos(y)])
    return q_of(c).T @ d


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
