"""MediaPipe landmarks -> the gaze network's inputs (weak3d cloud, camera context, validity,
subject statistic) and a few landmark geometry helpers.  A verbatim port of the research
loader (``gaze_direct.geometry`` / ``subject_stats``) as shipped in the demo; the C twin lives
in ``firmware/components/dms_core/src/gaze_inputs.c``.

Coordinate convention: OpenCV camera axes, ``+x`` image right, ``+y`` image down, ``+z`` away
from the camera.  Stored gaze ``s = diag(1, 1, -1) p``.  See docs/DESIGN.md §1.
"""

from __future__ import annotations

import numpy as np

from .util import DecayingHistogram1D

NUM_LANDMARKS = 478
OUTER_EYE_CORNERS = (33, 263)
RIGHT_EYE_CORNERS = (33, 133)
LEFT_EYE_CORNERS = (263, 362)
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
RIGHT_IRIS = [468, 469, 470, 471, 472]
LEFT_IRIS = [473, 474, 475, 476, 477]
RIGHT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
LEFT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
# MediaPipe 6-point eye aspect ratio landmarks (p1..p6): outer corner, upper x2, inner corner, lower x2
EAR_RIGHT = (33, 160, 158, 133, 153, 144)
EAR_LEFT = (362, 385, 387, 263, 373, 380)
MOUTH_INNER = (13, 14)      # upper / lower inner lip
MOUTH_CORNERS = (78, 308)   # inner mouth corners
STAT_NAMES = ("aperture", "iris_y_in_aperture", "upper_lid_v", "brow_v")
_STAT_EYES = (((33, 133), 468, 159, 145, 105, 1.0), ((263, 362), 473, 386, 374, 334, -1.0))


def _check(landmarks: np.ndarray) -> np.ndarray:
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (NUM_LANDMARKS, 3):
        raise ValueError(f"landmarks must have shape ({NUM_LANDMARKS}, 3), got {points.shape}")
    return points


def aspect_corrected(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """MediaPipe normalized ``(x/W, y/H, z/W)`` -> all axes in frame-width units."""

    points = _check(landmarks).copy()
    points[:, 1] *= float(height) / float(width)
    return points


def weak3d_cloud(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Eye-centred, interocular-normalized weak-3D cloud: the ``cloud`` input."""

    points = aspect_corrected(landmarks, width, height)
    right, left = OUTER_EYE_CORNERS
    relative = points - 0.5 * (points[right] + points[left])
    scale = float(np.linalg.norm(relative[right, :2] - relative[left, :2]))
    if not np.isfinite(scale) or scale < 1e-8:
        raise ValueError("degenerate interocular distance")
    return relative / scale


def eye_center_and_iod(landmarks: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """Eye midpoint (frame-width units, aspect-corrected) and the projected interocular distance."""

    points = aspect_corrected(landmarks, width, height)
    right, left = OUTER_EYE_CORNERS
    center = 0.5 * (points[right, :2] + points[left, :2])
    iod = float(np.linalg.norm(points[right, :2] - points[left, :2]))
    return center, iod


def camera_context(landmarks: np.ndarray, width: int, height: int, focal_scale: float) -> np.ndarray:
    """``(ray_x, ray_y, iod / focal)``: the calibrated ray through the eye midpoint and the
    projected-size-to-focal ratio; ``focal_scale = fx / width``; principal point = frame centre."""

    focal = float(focal_scale)
    if not np.isfinite(focal) or focal <= 0.0:
        raise ValueError("focal_scale must be positive")
    center, iod = eye_center_and_iod(landmarks, width, height)
    if not np.isfinite(iod) or iod < 1e-8:
        raise ValueError("degenerate interocular distance")
    ratio = float(height) / float(width)
    return np.asarray([(center[0] - 0.5) / focal, (center[1] - 0.5 * ratio) / focal, iod / focal], dtype=np.float64)


def landmark_validity(landmarks: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """``(478,)`` float32: 1 inside the image, 0 for a landmark placed outside it."""

    points = _check(landmarks)
    inside = ((points[:, 0] >= -margin) & (points[:, 0] <= 1.0 + margin)
              & (points[:, 1] >= -margin) & (points[:, 1] <= 1.0 + margin))
    return inside.astype(np.float32)


def row_statistics(cloud: np.ndarray) -> np.ndarray:
    """Per-frame eye statistics ``(4,)`` in eye widths (aperture, iris_y_in_aperture,
    upper_lid_v, brow_v), mean of both eyes with the left eye's signed axes flipped."""

    c = _check(cloud)
    out = np.zeros(4)
    for (a, b), iris, upper, lower, brow, sign in _STAT_EYES:
        centre = 0.5 * (c[a, :2] + c[b, :2])
        u = c[b, :2] - c[a, :2]
        width = float(np.linalg.norm(u))
        if not np.isfinite(width) or width < 1e-8:
            raise ValueError("degenerate eye width")
        u = u / width
        v = np.asarray([-u[1], u[0]])
        along_v = lambda i: float(np.dot(c[i, :2] - centre, v)) / width * sign  # noqa: E731
        up, lo, ir, br = along_v(upper), along_v(lower), along_v(iris), along_v(brow)
        out += np.asarray([abs(up - lo), ir - 0.5 * (up + lo), up, br])
    return 0.5 * out


def iris_x_in_eye(cloud: np.ndarray) -> float:
    """Mean horizontal iris offset along each eye's axis (outer -> inner corner) in corner
    widths, the LEFT eye's sign flipped so that both eyes add up for a lateral gaze instead of
    cancelling (without the flip the mean measures vergence).  Positive = irises toward image
    right (the subject's left); zero = eyes centred in their apertures."""

    c = _check(cloud)
    total = 0.0
    for (a, b), iris, sign in (((33, 133), 468, 1.0), ((263, 362), 473, -1.0)):
        u = c[b, :2] - c[a, :2]
        width = float(np.linalg.norm(u))
        if width < 1e-8:
            return float("nan")
        centre = 0.5 * (c[a, :2] + c[b, :2])
        total += sign * float(np.dot(c[iris, :2] - centre, u / width)) / width
    return 0.5 * total


def iris_in_head(cloud: np.ndarray, rotation: np.ndarray, vis_r: float, vis_l: float,
                 min_vis: float = 0.5) -> tuple[float, float]:
    """``(x, y)``: the pupils' place in the eyes in the HEAD's own frame, in eye widths - each iris centre (468 / 473)
    from the midpoint of its eye's corners, along the corners' axis and its normal, after the head rotation ``rotation``
    (``face_geometry.head_rotation``, cloud ~ R @ template) is taken out, so a head turned toward or away from the
    camera does not move it.  The left eye's signs are flipped (as in ``iris_x_in_eye``): + x = toward image right,
    + y = down, for both eyes.  The mean of the eyes whose visibility is at least ``min_vis``; NaN with none."""

    c = _check(cloud)
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    sx = sy = 0.0
    n = 0
    for (a, b), iris, sign, vis in (((33, 133), 468, 1.0, vis_r), ((263, 362), 473, -1.0, vis_l)):
        if not vis >= min_vis:
            continue
        u = r.T @ (c[b] - c[a])
        d = r.T @ (c[iris] - 0.5 * (c[a] + c[b]))
        w2 = float(u[0] * u[0] + u[1] * u[1])
        if not w2 > 1e-16:
            continue
        sx += sign * float(d[0] * u[0] + d[1] * u[1]) / w2
        sy += sign * float(d[1] * u[0] - d[0] * u[1]) / w2
        n += 1
    if n == 0:
        return float("nan"), float("nan")
    return sx / n, sy / n


def eye_aspect_ratios(cloud: np.ndarray) -> tuple[float, float]:
    """``(right, left)`` 6-point EAR on the cloud's x, y."""

    c = _check(cloud)

    def ear(p):
        p1, p2, p3, p4, p5, p6 = (c[i, :2] for i in p)
        horizontal = float(np.linalg.norm(p1 - p4))
        if horizontal < 1e-8:
            return float("nan")
        return (float(np.linalg.norm(p2 - p6)) + float(np.linalg.norm(p3 - p5))) / (2.0 * horizontal)

    return ear(EAR_RIGHT), ear(EAR_LEFT)


def mouth_aspect_ratio(cloud: np.ndarray) -> float:
    c = _check(cloud)
    width = float(np.linalg.norm(c[MOUTH_CORNERS[0], :2] - c[MOUTH_CORNERS[1], :2]))
    if width < 1e-8:
        return float("nan")
    return float(np.linalg.norm(c[MOUTH_INNER[0], :2] - c[MOUTH_INNER[1], :2])) / width


def eye_visibility(cloud: np.ndarray, low: float = 0.45, high: float = 0.65) -> tuple[float, float]:
    """``(right, left)`` visibility of each eye under the in-graph far-eye gate."""

    c = _check(cloud)
    wr = float(np.linalg.norm(c[33, :2] - c[133, :2]))
    wl = float(np.linalg.norm(c[263, :2] - c[362, :2]))
    if high <= low:
        return 1.0, 1.0
    if wr < 1e-8 or wl < 1e-8:
        return 0.0, 0.0   # a degenerate eye is not visible
    span = high - low
    return float(np.clip((wr / wl - low) / span, 0.0, 1.0)), float(np.clip((wl / wr - low) / span, 0.0, 1.0))


def mirror_cloud(cloud: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    mirrored = np.asarray(cloud, dtype=np.float64)[..., np.asarray(permutation, dtype=np.int64), :].copy()
    mirrored[..., 0] *= -1.0
    return mirrored


def mirror_context(context: np.ndarray) -> np.ndarray:
    out = np.asarray(context, dtype=np.float64).copy()
    out[..., 0] *= -1.0
    return out


def mirror_validity(validity: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    return np.asarray(validity, dtype=np.float32)[np.asarray(permutation, dtype=np.int64)]


class SubjectStatisticTracker:
    """Running median of the four per-frame statistics over a bounded, forgetting window
    (decaying histograms), returning the training-population mean until ``warmup`` frames
    have been admitted.  Only eyes-open frames should be pushed (the caller decides)."""

    def __init__(self, training_mean, *, warmup: int = 30, window_s: float = 120.0,
                 lo: float = -0.2, hi: float = 0.2, bin_width: float = 0.0025) -> None:
        self.default = np.asarray(training_mean, dtype=np.float64).reshape(4)
        self.warmup = int(warmup)
        # the four statistics live in different ranges: aperture ~0.3, offsets ~0, lid ~-0.2, brow ~-0.9
        self.hists = [DecayingHistogram1D(self.default[k] + lo * 4.0, self.default[k] + hi * 4.0, bin_width, window_s) for k in range(4)]
        self.count = 0
        self.last = self.default.copy()

    def reset(self) -> None:
        for h in self.hists:
            h.reset()
        self.count = 0
        self.last = self.default.copy()

    def push(self, stats: np.ndarray, t: float) -> np.ndarray:
        s = np.asarray(stats, dtype=np.float64).reshape(4)
        if np.all(np.isfinite(s)):
            for k in range(4):
                self.hists[k].add(float(s[k]), t)
            self.count += 1
        return self.current()

    def current(self) -> np.ndarray:
        if self.count < self.warmup:
            self.last = self.default.copy()
            return self.last
        out = self.default.copy()
        for k in range(4):
            m = self.hists[k].median()
            if m is not None:
                out[k] = m
        self.last = out
        return out
