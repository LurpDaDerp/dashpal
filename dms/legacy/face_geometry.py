"""Face geometry from the landmark cloud: head pose and a face-shape signature.

Head pose (spec "Per-frame features": "PnP on stable landmarks").  The weak3d cloud's stable
landmarks (MediaPipe's Procrustes basis: nose, forehead, cheekbones, eye corners, upper face
contour) are rigidly registered to a canonical template with Horn's closed-form quaternion
method; the rotation's largest-eigenvalue quaternion comes from a cyclic Jacobi sweep of a 4 x 4
symmetric matrix, which the C engine (``dms_geometry.c``) reproduces operation for operation.
The template is the mean of 20,000 Look Both Ways clouds frontalised by the gaze network's own
auxiliary head rotation, so the head frame is the network's: on 3,000 held-out frames the
landmark head direction agrees with the network's within 2.5 deg median / 5.4 deg p90.  Head
pose therefore exists on every mesh frame, including those on which the (slow on the ESP32)
gaze network does not run.

Signature (spec "Driver change ... a large face-embedding change").  Ten rotation-invariant 3-D
distances between rigid landmarks, divided by the 3-D outer-eye-corner distance and scaled by
their pooled within-driver standard deviation, so the RMS difference of two signatures is in
within-driver standard deviations.  On the 75 LBW sessions of 28 drivers (per-session medians of
frontal frames, ``tools/signature_eval.py``): same-driver distance median 1.25 / p90 2.7, other
drivers p5 2.8 / median 5.5, AUC 0.977; a 2.0 threshold accepts 84 % of same-driver sessions
and falsely matches 1 % of other drivers.
"""

from __future__ import annotations

import math

import numpy as np

PROCRUSTES_BASIS = (4, 6, 10, 33, 54, 67, 117, 119, 121, 127, 129, 132, 133, 136, 143, 147, 198, 205,
                    263, 284, 297, 346, 348, 350, 356, 358, 361, 362, 365, 372, 376, 420, 425)

# the canonical template (centred) of the basis landmarks in the weak3d cloud's units
TEMPLATE = (
    (-0.00914, 0.14932, -0.57863),  # 4
    (-0.00948, -0.15412, -0.31672),  # 6
    (-0.01536, -0.74619, -0.11985),  # 10
    (-0.51441, -0.16846, -0.00125),  # 33
    (-0.67846, -0.53658, 0.23468),  # 54
    (-0.40665, -0.70300, -0.02662),  # 67
    (-0.59803, 0.02227, -0.02064),  # 117
    (-0.38346, 0.02627, -0.12562),  # 119
    (-0.21473, -0.04370, -0.15707),  # 121
    (-0.79647, -0.10444, 0.57971),  # 127
    (-0.24913, 0.22688, -0.24098),  # 129
    (-0.76210, 0.41151, 0.52808),  # 132
    (-0.20795, -0.16909, -0.06422),  # 133
    (-0.57883, 0.88011, 0.16344),  # 136
    (-0.70843, -0.11008, 0.16781),  # 143
    (-0.70274, 0.33354, 0.08795),  # 147
    (-0.16895, 0.08626, -0.33826),  # 198
    (-0.46458, 0.28979, -0.19323),  # 205
    (0.50621, -0.17685, -0.01552),  # 263
    (0.67602, -0.55738, 0.21551),  # 284
    (0.38726, -0.71777, -0.03754),  # 297
    (0.60327, 0.01152, -0.03530),  # 346
    (0.38005, 0.01913, -0.13551),  # 348
    (0.20538, -0.04775, -0.16315),  # 350
    (0.81373, -0.12100, 0.55753),  # 356
    (0.24053, 0.22362, -0.24328),  # 358
    (0.79148, 0.40208, 0.51120),  # 361
    (0.19420, -0.17235, -0.07304),  # 362
    (0.60872, 0.88043, 0.15676),  # 365
    (0.71790, -0.12405, 0.15036),  # 372
    (0.71990, 0.32393, 0.07352),  # 376
    (0.15708, 0.08362, -0.34099),  # 420
    (0.46718, 0.28251, -0.19912),  # 425
)

SIGNATURE_PAIRS = ((133, 362), (33, 133), (263, 362), (168, 2), (98, 327), (234, 454), (127, 356), (10, 168), (33, 4), (263, 4))
SIGNATURE_SCALE = (503.2, 730.9, 857.7, 180.3, 145.9, 108.2, 117.0, 201.9, 431.8, 442.7)   # 1 / pooled within-driver sd
SIGNATURE_LEN = len(SIGNATURE_PAIRS)
JACOBI_SWEEPS = 30


def _jacobi_max_eigenvector(n: list[list[float]]) -> list[float]:
    """Eigenvector of the largest eigenvalue of a symmetric 4 x 4 matrix (cyclic Jacobi, fixed order)."""

    a = [row[:] for row in n]
    v = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _ in range(JACOBI_SWEEPS):
        off = 0.0
        for p in range(4):
            for q in range(p + 1, 4):
                off += a[p][q] * a[p][q]
        if off < 1e-30:
            break
        for p in range(3):
            for q in range(p + 1, 4):
                apq = a[p][q]
                if abs(apq) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * apq)
                t = (1.0 if theta >= 0.0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(4):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(4):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(4):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    best = 0
    for i in range(1, 4):
        if a[i][i] > a[best][best]:
            best = i
    q = [v[k][best] for k in range(4)]
    if q[0] < 0.0:
        q = [-x for x in q]
    norm = math.sqrt(sum(x * x for x in q))
    return [x / norm for x in q]


def head_rotation(cloud: np.ndarray) -> np.ndarray:
    """Rotation ``R`` (3 x 3, column-vector) with ``cloud[basis] ~ R @ template`` (Horn 1987)."""

    c = np.asarray(cloud, dtype=np.float64)
    pts = [c[i] for i in PROCRUSTES_BASIS]
    m = len(pts)
    cx = sum(p[0] for p in pts) / m
    cy = sum(p[1] for p in pts) / m
    cz = sum(p[2] for p in pts) / m
    s = [[0.0] * 3 for _ in range(3)]      # s[a][b] = sum x_a y_b (x template, y cloud)
    for k in range(m):
        x = TEMPLATE[k]
        y = (pts[k][0] - cx, pts[k][1] - cy, pts[k][2] - cz)
        for a in range(3):
            for b in range(3):
                s[a][b] += x[a] * y[b]
    sxx, sxy, sxz = s[0]
    syx, syy, syz = s[1]
    szx, szy, szz = s[2]
    n = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    q0, q1, q2, q3 = _jacobi_max_eigenvector(n)
    return np.asarray([
        [q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q1 * q3 + q0 * q2)],
        [2.0 * (q2 * q1 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q2 * q3 - q0 * q1)],
        [2.0 * (q3 * q1 - q0 * q2), 2.0 * (q3 * q2 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3],
    ])


def signature(cloud: np.ndarray) -> np.ndarray:
    """The 10-wide face-shape signature (within-driver sd units, see the module docstring)."""

    c = np.asarray(cloud, dtype=np.float64)
    norm = math.sqrt(sum((c[33][k] - c[263][k]) ** 2 for k in range(3)))
    out = np.empty(SIGNATURE_LEN)
    for i, (a, b) in enumerate(SIGNATURE_PAIRS):
        d = math.sqrt(sum((c[a][k] - c[b][k]) ** 2 for k in range(3)))
        out[i] = SIGNATURE_SCALE[i] * d / norm if norm > 1e-9 else math.nan
    return out


def signature_distance(a, b) -> float:
    """RMS difference of two signatures (within-driver standard deviations); NaN if either is unknown."""

    total = 0.0
    for i in range(SIGNATURE_LEN):
        d = float(a[i]) - float(b[i])
        if not math.isfinite(d):
            return math.nan
        total += d * d
    return math.sqrt(total / SIGNATURE_LEN)
