"""Small fixed-capacity time windows shared by the rule modules (the C engine has the same
structures in ``dms_windows.c``; sums run sequentially in ring order on both sides)."""

from __future__ import annotations

import math


class BucketWindow:
    """Two running sums (e.g. closed time / valid time) over the last ``n`` buckets of ``width``
    seconds.  A frame's interval is attributed to the bucket of its timestamp."""

    def __init__(self, n: int, width: float) -> None:
        self.n, self.width = int(n), float(width)
        self.reset()

    def reset(self) -> None:
        self.a = [0.0] * self.n
        self.b = [0.0] * self.n
        self.cur = None            # bucket id of the newest bucket

    def _advance(self, t: float) -> None:
        bid = int(math.floor(t / self.width))
        if self.cur is None:
            self.cur = bid
            return
        if bid <= self.cur:
            return
        steps = bid - self.cur
        if steps >= self.n:
            for i in range(self.n):
                self.a[i] = self.b[i] = 0.0
        else:
            for k in range(1, steps + 1):
                i = (self.cur + k) % self.n
                self.a[i] = self.b[i] = 0.0
        self.cur = bid

    def add(self, t: float, a: float, b: float) -> None:
        self._advance(t)
        i = self.cur % self.n
        self.a[i] += a
        self.b[i] += b

    def sums(self, t: float) -> tuple[float, float]:
        self._advance(t)
        sa = sb = 0.0
        for i in range(self.n):
            sa += self.a[i]
            sb += self.b[i]
        return sa, sb


class SegmentWindow:
    """Union length of time segments inside the last ``window`` seconds (VATS)."""

    CAP = 256

    def __init__(self, window: float) -> None:
        self.window = float(window)
        self.reset()

    def reset(self) -> None:
        self.segs: list[list[float]] = []

    def add(self, a: float, b: float) -> None:
        if b <= a:
            return
        if self.segs and abs(self.segs[-1][1] - a) < 1e-9:
            self.segs[-1][1] = b
            return
        self.segs.append([a, b])
        if len(self.segs) > self.CAP:
            first = self.segs.pop(0)
            self.segs[0][0] = first[0]

    def total(self, t: float) -> float:
        lo = t - self.window
        while self.segs and self.segs[0][1] < lo:
            del self.segs[0]
        s = 0.0
        for a, b in self.segs:
            x = min(b, t) - max(a, lo)
            if x > 0.0:
                s += x
        return s


class SampleRing:
    """Timestamped 2-D samples at a fixed minimum spacing; dispersion over a trailing window."""

    def __init__(self, cap: int, spacing: float) -> None:
        self.cap, self.spacing = int(cap), float(spacing)
        self.reset()

    def reset(self) -> None:
        self.items: list[tuple[float, float, float]] = []
        self.last_t = -1e18

    def push(self, t: float, x: float, y: float) -> None:
        if t - self.last_t < self.spacing:
            return
        self.last_t = t
        self.items.append((t, x, y))
        if len(self.items) > self.cap:
            del self.items[0]

    def dispersion(self, t: float, window: float, min_count: int = 10) -> float:
        """sqrt(var x + var y) of the samples within ``window`` of ``t`` (NaN if too few)."""

        sel = [s for s in self.items if s[0] > t - window]
        n = len(sel)
        if n < min_count:
            return math.nan
        mx = my = 0.0
        for s in sel:
            mx += s[1]
            my += s[2]
        mx /= n
        my /= n
        v = 0.0
        for s in sel:
            v += (s[1] - mx) ** 2 + (s[2] - my) ** 2
        return math.sqrt(v / n)


def count_since(times: list[float], t0: float) -> int:
    n = 0
    for x in times:
        if x >= t0:
            n += 1
    return n


def prune_before(times: list, t0: float, key=None) -> None:
    while times and (times[0] if key is None else key(times[0])) < t0:
        del times[0]


def capped_append(items: list, value, cap: int) -> None:
    """Append, dropping the oldest entry beyond ``cap`` (the C rings have the same capacity)."""

    items.append(value)
    if len(items) > cap:
        del items[0]


# ring capacities shared with the C engine (dms_core.h)
CAP_EVENTS_LIST = 128      # yawns, nods
CAP_BLINKS = 512
CAP_SHORT = 32             # lap glances, microsleeps, repeat warnings
CAP_PITCH = 256            # head-pitch history of the nod detector
CAP_HEAD_SPEED = 64
CAP_POST_GAP = 512
CAP_TIMELINE = 1440
CAP_LEARN_PERCLOS = 64
