"""Shared numeric helpers: the angle conventions (the C twins are in dms_geometry.c) and the
decaying 1-D histogram of the subject statistic (dms_frontend.c)."""

from __future__ import annotations

import math

import numpy as np

MIRROR_Z = np.diag([1.0, 1.0, -1.0])


# --- angles -----------------------------------------------------------------------------
def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def vector_to_angles(v: np.ndarray) -> tuple[float, float]:
    """Stored-convention unit vector -> (yaw, pitch) degrees: yaw = atan2(x, z) (+ image right),
    pitch = atan2(-y, hypot(x, z)) (+ up)."""

    x, y, z = (float(c) for c in np.asarray(v, dtype=np.float64)[:3])
    return math.degrees(math.atan2(x, z)), math.degrees(math.atan2(-y, math.hypot(x, z)))


def angles_to_vector(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.asarray([math.cos(p) * math.sin(y), -math.sin(p), math.cos(p) * math.cos(y)], dtype=np.float64)


def angular_distance_deg(a: np.ndarray, b: np.ndarray) -> float:
    d = float(np.dot(unit(a), unit(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


def head_direction(rotation: np.ndarray) -> np.ndarray:
    """Face-forward unit vector (stored convention) of the auxiliary head rotation ``R``."""

    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    return unit((MIRROR_Z @ r @ MIRROR_Z) @ np.asarray([0.0, 0.0, 1.0]))


def reference_rotation(reference: np.ndarray) -> np.ndarray:
    """Minimal rotation ``R`` with ``R @ e_z = reference`` (Rodrigues); ``R.T`` maps gaze vectors
    into the reference frame, where ``vector_to_angles`` gives the deviation angles."""

    r = unit(reference)
    z = np.asarray([0.0, 0.0, 1.0])
    k = np.cross(z, r)
    s = float(np.linalg.norm(k))
    c = float(np.dot(z, r))
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = k / s
    kx = np.asarray([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * kx + (1.0 - c) * (kx @ kx)


def relative_angles(gaze: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """``(dyaw, dpitch)`` degrees of ``gaze`` seen from the reference direction (+ image right, + up)."""

    return vector_to_angles(reference_rotation(reference).T @ unit(gaze))


class DecayingHistogram1D:
    """Exponentially forgetting 1-D histogram with quantile queries; O(bins) memory, O(1) add.

    The decay is applied lazily through a global scale (``self.scale``): a new sample of weight
    ``w`` at time ``t`` is stored as ``w / scale`` where ``scale`` shrinks by ``exp(-dt / tau)``;
    when ``scale`` becomes tiny the array is renormalised.  ``mass()`` is the decayed total
    weight (≈ the number of admitted frames in the effective window)."""

    def __init__(self, lo: float, hi: float, bin_width: float, tau_s: float) -> None:
        self.lo, self.hi, self.bin = float(lo), float(hi), float(bin_width)
        self.n = max(1, int(round((self.hi - self.lo) / self.bin)))
        self.tau = float(tau_s)
        self.counts = np.zeros(self.n, dtype=np.float64)
        self.scale = 1.0
        self.t_last: float | None = None

    def reset(self) -> None:
        self.counts[:] = 0.0
        self.scale = 1.0
        self.t_last = None

    def _advance(self, t: float) -> None:
        if self.t_last is not None and self.tau > 0.0:
            dt = max(0.0, float(t) - self.t_last)
            self.scale *= math.exp(-dt / self.tau)
            if self.scale < 1e-3:
                self.counts *= self.scale
                self.scale = 1.0
        self.t_last = float(t)

    def add(self, x: float, t: float, w: float = 1.0) -> None:
        self._advance(t)
        if not math.isfinite(x) or w <= 0.0:
            return
        i = int((float(x) - self.lo) / self.bin)
        i = min(max(i, 0), self.n - 1)
        self.counts[i] += w / self.scale

    def mass(self) -> float:
        return float(self.counts.sum()) * self.scale

    def quantile(self, q: float) -> float | None:
        total = float(self.counts.sum())
        if total <= 0.0:
            return None
        target = min(max(q, 0.0), 1.0) * total
        acc = 0.0
        for i in range(self.n):
            acc += self.counts[i]
            if acc >= target:
                # linear interpolation inside the bin
                prev = acc - self.counts[i]
                frac = (target - prev) / self.counts[i] if self.counts[i] > 0 else 0.5
                return self.lo + (i + frac) * self.bin
        return self.hi

    def median(self) -> float | None:
        return self.quantile(0.5)
