"""Gaze outlier guard: causal component-wise median of the last unit gaze vectors, renormalised.

Ported from the reference (gaze-deploy dms/system.py MedianGuard), which takes the frames of the last window_s seconds
(0.15 s: three frames at 15 fps). With fewer than three frames in the window the newest frame passes through unchanged. A
frame without a usable gaze (or with no readable eye) empties the window. window_s <= 0 switches it off.

DashPal adaptation (config 'guard.median_frames'): the guard is a median of the last median_frames frames (3), counted, not
timed, so it works at any frame rate (the device runs about 5 fps, where a 0.15 s window never holds three frames and the
guard would pass every frame through). window_s then only bounds the span of those frames: a frame older than window_s
leaves the window. median_frames 0 = the reference (every frame of the last window_s seconds).
"""
from __future__ import annotations

from collections import deque

import numpy as np


class MedianGuard:
    def __init__(self, window_s=0.15, frames=0):
        self.window_s = float(window_s)
        self.frames = int(frames or 0)
        self.buf = deque()

    def reset(self):
        self.buf.clear()

    def __call__(self, t, g):
        if g is None or self.window_s <= 0:
            self.buf.clear()
            return g
        self.buf.append((t, np.asarray(g, np.float64)))
        while self.buf and self.buf[0][0] < t - self.window_s - 1e-9:
            self.buf.popleft()
        if self.frames > 0:
            while len(self.buf) > self.frames:
                self.buf.popleft()
        if len(self.buf) < max(3, self.frames):
            return g
        m = np.median(np.array([b[1] for b in self.buf]), 0)
        nm = np.linalg.norm(m)
        return m / nm if nm > 0 else g
