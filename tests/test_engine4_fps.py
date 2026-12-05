"""Frame-rate sweep (docs/THRESHOLDS.md, "Frame-rate dependence"): the Python engine and the C engine run side by side
(DualEngine) on synthetic streams at 8, 12, 16 and 30 fps, and on a 12 fps stream with dropped frames.

Time rule: an alert with limit T is due T seconds after the first frame that shows the event (the first off-road frame of a
glance, the first closed frame of a closure). Every alert must come within one frame period of that time (within the
longest frame gap on the stream with drops), and both engines must agree on every frame.

Measured (docs/THRESHOLDS.md): closure alerts land exactly on the rule; LONG_GLANCE lands one frame after it at every rate,
because the 3-frame gaze median (guard.median_frames) needs two off-road frames before the decision layer sees the glance.
That frame is 125 ms at 8 fps and 33 ms at 30 fps.

The arming test pins a known frame-rate dependence: the open-eye level samples EAR at most once per drowsy.sample_dt_s
(0.2 s) since the last sample, so at 8, 12 and 16 fps the samples are 0.25 s apart and the 150 samples of the arming rule take
37.5 s instead of 30 s. A time-based fix must update this test and the document.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dms_engine_c as DC  # noqa: E402
from engine4_synth import Seg, calibrated_driver, events, run  # noqa: E402

RATES = (8.0, 12.0, 16.0, 30.0)
WARM_S = 45.0          # longer than the slowest arming (37.5 s) and the 30 s calibration
EPS = 1e-6


def _stream(fps, seg, speed=math.nan, drop_every=0):
    d = calibrated_driver(warm_s=WARM_S, fps=fps, segs=[seg, Seg(4.0, speed_kmh=speed)], blink_every_s=1e9, speed_kmh=speed)
    st = d.frames()
    if drop_every:
        st = [x for i, x in enumerate(st) if i % drop_every != drop_every - 1]
    return st


def _first_after(st, t0):
    return min(fr.t for fr, _ in st if fr.t > t0 + EPS)


def _max_gap(st):
    ts = [fr.t for fr, _ in st]
    return max(b - a for a, b in zip(ts, ts[1:]))


class FrameRateTiming(unittest.TestCase):
    def _run(self, st):
        eng = DC.DualEngine()
        outs = run(eng, st)
        self.assertEqual(eng.mismatches, [], "Python and C engines differ")
        return outs

    def _check(self, outs, kind, t_rule, tol, detail=None):
        ev = [e for e in events(outs, kind) if detail is None or e.detail == detail]
        self.assertTrue(ev, f"no {kind}")
        late = ev[0].t - t_rule
        self.assertGreaterEqual(late, -tol - EPS, f"{kind} {late:+.4f} s early")
        self.assertLessEqual(late, tol + EPS, f"{kind} {late:+.4f} s late")
        return late

    def _glance(self, fps, speed, limit_s, drop_every=0):
        st = _stream(fps, Seg(8.0, yaw=40.0, speed_kmh=speed), speed, drop_every)
        outs = self._run(st)
        t0 = _first_after(st, WARM_S)
        tol = _max_gap(st)
        self._check(outs, "LONG_GLANCE", t0 + limit_s, tol)
        lg = events(outs, "LONG_GLANCE")[0].t
        # no return within alerts.unresponsive_after_s (3 s) of the warning: UNRESPONSIVE no_return, timed from the warning
        self._check(outs, "UNRESPONSIVE", lg + 3.0, tol, "no_return")

    def _closure(self, fps, drop_every=0):
        st = _stream(fps, Seg(8.0, closed=True), drop_every=drop_every)
        outs = self._run(st)
        t0 = _first_after(st, WARM_S)
        tol = _max_gap(st)
        self._check(outs, "MICROSLEEP", t0 + 1.5, tol)
        self._check(outs, "SLEEP", t0 + 3.0, tol)
        self._check(outs, "UNRESPONSIVE", t0 + 6.0, tol, "eyes_closed")

    def test_glance_speed_unknown(self):
        for fps in RATES:
            with self.subTest(fps=fps):
                self._glance(fps, math.nan, 3.5)

    def test_glance_speed_tiers(self):
        for fps in (8.0, 16.0):
            for speed, limit in ((60.0, 3.0), (30.0, 4.0)):
                with self.subTest(fps=fps, speed=speed):
                    self._glance(fps, speed, limit)

    def test_closure(self):
        for fps in RATES:
            with self.subTest(fps=fps):
                self._closure(fps)

    def test_drops_12fps(self):
        # every fifth frame lost: gaps of 2 frame periods (0.167 s)
        self._glance(12.0, math.nan, 3.5, drop_every=5)
        self._closure(12.0, drop_every=5)

    def test_arming_time_by_rate(self):
        """Known frame-rate dependence (not a requirement): arming after 150 level samples spaced by whole frames."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, Seg(1.0))
                eng = DC.DualEngine()
                outs = run(eng, st)
                self.assertEqual(eng.mismatches, [])
                t_arm = next(o.t for o in outs if o.drowsy_armed)
                spacing = math.ceil(0.2 * fps - 1e-6) / fps
                expect = st[0][0].t + 149 * spacing
                self.assertAlmostEqual(t_arm, expect, delta=1.0 / fps + EPS)


if __name__ == "__main__":
    unittest.main()
