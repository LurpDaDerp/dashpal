"""Shared numeric helpers: angle conventions, decaying histograms, causal windows.

Everything here has a line-for-line counterpart in ``firmware/components/dms_core``;
keep the arithmetic simple (no numpy-only tricks that cannot be ported) and time-based.
"""

from __future__ import annotations

from collections import deque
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


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


# --- decaying histograms ----------------------------------------------------------------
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


class DecayingHistogram2D:
    """The 2-D counterpart (yaw x pitch) used by the forward-reference calibrator."""

    def __init__(self, x_range: tuple[float, float], y_range: tuple[float, float], bin_deg: float, tau_s: float) -> None:
        self.x0, self.x1 = (float(v) for v in x_range)
        self.y0, self.y1 = (float(v) for v in y_range)
        self.bin = float(bin_deg)
        self.nx = max(1, int(round((self.x1 - self.x0) / self.bin)))
        self.ny = max(1, int(round((self.y1 - self.y0) / self.bin)))
        self.tau = float(tau_s)
        self.counts = np.zeros((self.nx, self.ny), dtype=np.float64)
        self.scale = 1.0
        self.t_last: float | None = None

    def reset(self) -> None:
        self.counts[:] = 0.0
        self.scale = 1.0
        self.t_last = None

    def copy_from(self, other: "DecayingHistogram2D") -> None:
        self.counts[:] = other.counts * (other.scale / self.scale) if self.scale != 0 else other.counts * other.scale
        self.t_last = other.t_last

    def _advance(self, t: float) -> None:
        if self.t_last is not None and self.tau > 0.0:
            dt = max(0.0, float(t) - self.t_last)
            self.scale *= math.exp(-dt / self.tau)
            if self.scale < 1e-3:
                self.counts *= self.scale
                self.scale = 1.0
        self.t_last = float(t)

    def add(self, x: float, y: float, t: float, w: float = 1.0) -> None:
        self._advance(t)
        if not (math.isfinite(x) and math.isfinite(y)) or w <= 0.0:
            return
        i = min(max(int((x - self.x0) / self.bin), 0), self.nx - 1)
        j = min(max(int((y - self.y0) / self.bin), 0), self.ny - 1)
        self.counts[i, j] += w / self.scale

    def mass(self) -> float:
        return float(self.counts.sum()) * self.scale

    def smoothed(self, sigma_bins: float) -> np.ndarray:
        """Counts convolved with a separable 5 x 5 Gaussian (edges clipped)."""

        if sigma_bins <= 0.0:
            return self.counts.copy()
        r = 2
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_bins) ** 2)
        k /= k.sum()
        c = self.counts
        tmp = np.zeros_like(c)
        for d, kv in zip(range(-r, r + 1), k):
            src = c[max(0, -d): c.shape[0] - max(0, d)]
            tmp[max(0, d): c.shape[0] - max(0, -d)] += kv * src
        out = np.zeros_like(c)
        for d, kv in zip(range(-r, r + 1), k):
            src = tmp[:, max(0, -d): c.shape[1] - max(0, d)]
            out[:, max(0, d): c.shape[1] - max(0, -d)] += kv * src
        return out

    def mode(self, sigma_bins: float = 1.5) -> tuple[float, float, float] | None:
        """``(x, y, share)``: the smoothed mode refined by the 3 x 3 centroid, in the histogram's
        units (bin centres), and the share of the total (decayed) mass within the 3 x 3 block."""

        total = float(self.counts.sum())
        if total <= 0.0:
            return None
        s = self.smoothed(sigma_bins)
        i, j = np.unravel_index(int(np.argmax(s)), s.shape)
        i0, i1 = max(0, i - 1), min(self.nx, i + 2)
        j0, j1 = max(0, j - 1), min(self.ny, j + 2)
        block = s[i0:i1, j0:j1]
        bs = float(block.sum())
        if bs <= 0.0:
            return None
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
        ci = float((block * ii).sum() / bs)
        cj = float((block * jj).sum() / bs)
        x = self.x0 + (ci + 0.5) * self.bin
        y = self.y0 + (cj + 0.5) * self.bin
        return x, y, float(self.counts[i0:i1, j0:j1].sum() / total)

    def mass_within(self, x: float, y: float, radius: float) -> float:
        """Decayed mass inside a circle of ``radius`` (histogram units) around ``(x, y)``."""

        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.bin
        ys = self.y0 + (np.arange(self.ny) + 0.5) * self.bin
        dx = (xs - x)[:, None]
        dy = (ys - y)[None, :]
        inside = (dx * dx + dy * dy) <= radius * radius
        return float(self.counts[inside].sum()) * self.scale


# --- causal windows -----------------------------------------------------------------------
class CausalMedian:
    """Median of the last ``n`` values (a small ring buffer)."""

    def __init__(self, n: int) -> None:
        self.n = max(1, int(n))
        self.values: deque[float] = deque(maxlen=self.n)

    def reset(self) -> None:
        self.values.clear()

    def push(self, x: float) -> float:
        self.values.append(float(x))
        return float(np.median(self.values))


class TimeWindowSum:
    """Sum of ``value * dt`` over a sliding time window (seconds), e.g. eyes-off-road time in
    the last 30 s.  ``push(t, value, dt)`` then ``total()``; old samples fall off by time."""

    def __init__(self, window_s: float) -> None:
        self.window = float(window_s)
        self.items: deque[tuple[float, float]] = deque()
        self._sum = 0.0

    def reset(self) -> None:
        self.items.clear()
        self._sum = 0.0

    def push(self, t: float, value: float, dt: float) -> None:
        contribution = float(value) * float(dt)
        self.items.append((float(t), contribution))
        self._sum += contribution
        self._expire(t)

    def _expire(self, t: float) -> None:
        while self.items and self.items[0][0] < t - self.window:
            self._sum -= self.items.popleft()[1]

    def total(self, t: float | None = None, clamp: bool = True) -> float:
        """The window sum.  ``clamp`` (default) returns ``max(0, sum)``, guarding float drift on
        non-negative channels; ``clamp=False`` returns the signed sum (signed channels, e.g. a mean)."""
        if t is not None:
            self._expire(t)
        return max(0.0, self._sum) if clamp else self._sum

    def span(self) -> float:
        return (self.items[-1][0] - self.items[0][0]) if len(self.items) > 1 else 0.0


class BucketWindowSum:
    """Two sums (e.g. closed / usable seconds) over a long sliding window, accumulated in
    fixed-width time buckets: a ring of ``ceil(window / bucket) + 1`` buckets keyed by
    ``floor(t / bucket)``.  A bucket leaves the window once its start is older than
    ``t - window`` (the window then spans between window - bucket and window seconds).
    Bounded memory whatever the frame rate; ports to C as a fixed array (C: the slot is
    ``((k % n) + n) % n`` for negative keys, and an empty slot needs a valid flag)."""

    def __init__(self, window_s: float, bucket_s: float) -> None:
        self.window = float(window_s)
        self.bucket = float(bucket_s)
        self.n = int(math.ceil(self.window / self.bucket)) + 1
        self.reset()

    def reset(self) -> None:
        self.keys: list[int | None] = [None] * self.n
        self.a = [0.0] * self.n
        self.b = [0.0] * self.n

    def push(self, t: float, a: float, b: float) -> None:
        k = int(math.floor(float(t) / self.bucket))
        i = k % self.n
        if self.keys[i] != k:          # a stale bucket (one ring turn old, or empty) is recycled
            self.keys[i] = k
            self.a[i] = 0.0
            self.b[i] = 0.0
        self.a[i] += float(a)
        self.b[i] += float(b)

    def totals(self, t: float) -> tuple[float, float]:
        k_now = int(math.floor(float(t) / self.bucket))
        k_min = int(math.ceil((float(t) - self.window) / self.bucket))   # bucket start >= t - window
        sa = sb = 0.0
        for i in range(self.n):
            k = self.keys[i]
            if k is not None and k_min <= k <= k_now:
                sa += self.a[i]
                sb += self.b[i]
        return sa, sb


class EventCounter:
    """Timestamps of events inside a sliding window (``count(t)``)."""

    def __init__(self, window_s: float) -> None:
        self.window = float(window_s)
        self.times: deque[float] = deque()

    def reset(self) -> None:
        self.times.clear()

    def push(self, t: float) -> None:
        self.times.append(float(t))
        self._expire(t)

    def _expire(self, t: float) -> None:
        while self.times and self.times[0] < t - self.window:
            self.times.popleft()

    def count(self, t: float) -> int:
        self._expire(t)
        return len(self.times)
