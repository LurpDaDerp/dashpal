"""Frame-rate sweep (docs/THRESHOLDS.md, "Frame-rate dependence"): the Python engine and the C engine run side by side
(DualEngine) on synthetic streams at 8, 12, 16 and 30 fps, and on a 12 fps stream with dropped frames.

Time rule: an alert with limit T is due T seconds after the first frame that shows the event (the first off-road frame of a
glance, the first closed frame of a closure). Every alert must come within one frame period of that time (within the
longest frame gap on the stream with drops), and both engines must agree on every frame.

Measured (docs/THRESHOLDS.md): closure alerts land exactly on the rule; LONG_GLANCE lands 0.5 to 1.5 frames after it at
every rate, because the 3-frame gaze median (guard.median_frames) needs two off-road frames before the decision layer sees
the glance (the glance starts half-way before that frame) and the warning waits for the next frame. A frame is 125 ms at
8 fps and 33 ms at 30 fps.

Time rules made frame-rate independent (each lands within one frame period of its stated time at every rate, and within
the longest frame gap with drops):
- the open-eye level sampler takes EAR samples on a 0.2 s grid (drowsy.sample_grid), so the closure alerts arm 30 s after
  the first frame with eye data (ceil(arm_level_s / sample_dt_s) + 1 = 151 samples, 150 intervals of 0.2 s) and the open
  level exists after min_samples samples (1.8 s) at any rate; the runtime's centre / head / lid sampler does the same
  (runtime.sample_grid; lid_min_samples);
- the return to the road after a distraction warning (alerts.return_min_s 0.3 s) is timed from half-way between the last
  off-road and the first on-road frame, so the warning sound stops 0.3 s after the return at any rate;
- the critical clear (adapter.critical_clear_s 1 s of open eyes on the road) counts its first good frame from half-way.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dms_engine_c as DC  # noqa: E402
from dms import config as C  # noqa: E402
from dms import events as E  # noqa: E402
from dms.decision import DecisionLayer  # noqa: E402
from engine4_synth import Seg, calibrated_driver, events, run  # noqa: E402

RATES = (8.0, 12.0, 16.0, 30.0)
WARM_S = 45.0          # longer than the arming (30 s) and the 30 s calibration
EPS = 1e-6


def _glance_limit(yaw_model_deg, speed=math.nan):
    """the single-glance limit of a steady sideways glance at this model yaw (decision.glance_curve), and the no-return
    delay after its warning: clamp(2.0 x T / 1.5, 2.0, 3.0) s"""
    cfg = C.load()
    dl = DecisionLayer(cfg["decision"])
    b = dl.gaze_bounds()
    r = yaw_model_deg / b[0]
    t = dl.channel_limit_s(r, r, 0.0, cfg["decision"]["true_deg"]) + dl._speed_add(speed)
    a = cfg["alerts"]
    return t, min(a["unresponsive_after_max_s"], max(a["unresponsive_after_s"], a["unresponsive_after_s"] * t / a["no_return_ref_s"]))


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

    def _glance(self, fps, speed, drop_every=0):
        limit_s, no_return_s = _glance_limit(40.0, speed)
        st = _stream(fps, Seg(8.0, yaw=40.0, speed_kmh=speed), speed, drop_every)
        outs = self._run(st)
        t0 = _first_after(st, WARM_S)
        tol = _max_gap(st)
        # the glance starts half-way between the decision layer's last on-road frame and its first off-road frame (one raw
        # frame after t0, the guard's median) and the warning comes on the first frame at or after onset + T: 0.5 to 1.5
        # frame periods after t0 + T. Plus 0.03 s for the gaze noise (0.8 model deg moves T by about 0.04 s per frame on
        # the curve's slope; the integrator averages it over the glance)
        self._check(outs, "LONG_GLANCE", t0 + limit_s, 1.5 * tol + 0.03)
        lg = events(outs, "LONG_GLANCE")[0].t
        # no return within the no-return delay of the warning: UNRESPONSIVE no_return, timed from the warning
        self._check(outs, "UNRESPONSIVE", lg + no_return_s, tol, "no_return")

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
                self._glance(fps, math.nan)

    def test_glance_speed_tiers(self):
        for fps in (8.0, 16.0):
            for speed in (60.0, 30.0):
                with self.subTest(fps=fps, speed=speed):
                    self._glance(fps, speed)

    def test_closure(self):
        for fps in RATES:
            with self.subTest(fps=fps):
                self._closure(fps)

    def test_drops_12fps(self):
        # every fifth frame lost: gaps of 2 frame periods (0.167 s)
        self._glance(12.0, math.nan, drop_every=5)
        self._closure(12.0, drop_every=5)

    def _streams_with_drops(self, seg, speed=math.nan):
        out = [(fps, _stream(fps, seg, speed)) for fps in RATES]
        out.append((12.0, _stream(12.0, seg, speed, drop_every=5)))
        return out

    def test_arming_time_by_rate(self):
        """The closure alerts arm 30 s (drowsy.arm_level_s) after the first frame with eye data, within one frame period."""
        for fps, st in self._streams_with_drops(Seg(1.0)):
            with self.subTest(fps=fps, n=len(st)):
                eng = DC.DualEngine()
                outs = run(eng, st)
                self.assertEqual(eng.mismatches, [])
                t_arm = next(o.t for o in outs if o.drowsy_armed)
                late = t_arm - (st[0][0].t + 30.0)
                self.assertGreaterEqual(late, -EPS)
                self.assertLessEqual(late, _max_gap(st) + EPS)

    def test_open_level_and_sampler_density(self):
        """The open level exists after drowsy.min_samples (10) samples = 1.8 s of eye data, and both samplers (open-eye level,
        runtime centre / head / lid buffers) hold one sample per 0.2 s at every rate."""
        for fps, st in self._streams_with_drops(Seg(1.0)):
            with self.subTest(fps=fps, n=len(st)):
                eng = DC.DualEngine()
                outs = run(eng, st)
                self.assertEqual(eng.mismatches, [])
                t0 = st[0][0].t
                t_lev = next(o.t for o in outs if math.isfinite(o.eye_openness))
                late = t_lev - (t0 + 9 * 0.2)
                self.assertGreaterEqual(late, -EPS)
                self.assertLessEqual(late, _max_gap(st) + EPS)
                t_end = st[-1][0].t
                lv = eng.py.drowsy.level.t
                span = t_end - max(t0, t_end - eng.py.cfg["drowsy"]["window_s"])
                self.assertLessEqual(abs(len(lv) - (span / 0.2 + 1)), 1.0 + EPS, len(lv))
                rt = eng.py.rt
                self.assertLessEqual(abs(len(rt.lbuf_t) - ((t_end - t0) / 0.2 + 1)), 1.0 + EPS, len(rt.lbuf_t))
                self.assertEqual(len(rt.lbuf_t), len(rt.buf_t))

    def test_return_ends_warning_sound(self):
        """After a LONG_GLANCE the warning sound stops once the gaze has been back on the road for alerts.return_min_s
        (0.3 s), timed from half-way between the decision layer's last off-road and first on-road frame: within one frame
        period of that instant + 0.3 s. (The decision layer itself sees the return one raw frame late, through the guard's
        3-frame median: F1, left as it is.)"""
        # 4 s at yaw 40: the warning comes at about 2.1 s, the no-return escalation (2.8 s later) does not
        for fps, st in self._streams_with_drops(Seg(4.0, yaw=40.0)):
            with self.subTest(fps=fps, n=len(st)):
                eng = DC.DualEngine()
                outs = run(eng, st)
                self.assertEqual(eng.mismatches, [])
                self.assertTrue(events(outs, "LONG_GLANCE"))
                self.assertEqual(events(outs, "UNRESPONSIVE"), [])
                t1 = _first_after(st, WARM_S + 4.0)
                self.assertEqual(next(o for o in outs if o.t >= t1 - EPS).sound, E.SOUND_WARNING)
                t_off = next(o.t for o in outs if o.t >= t1 - EPS and o.sound != E.SOUND_WARNING)
                # the decision layer's first on-road frame (one raw frame after t1: the guard's median, F1) and the frame before
                k = next(i for i, o in enumerate(outs) if o.t >= t1 - EPS and o.offroad is False)
                t_half = 0.5 * (outs[k - 1].t + outs[k].t)
                late = t_off - (t_half + 0.3)
                self.assertGreaterEqual(late, -EPS, late)
                self.assertLessEqual(late, _max_gap(st) + EPS, late)

    def test_critical_clear(self):
        """SLEEP (critical) clears after adapter.critical_clear_s (1 s) of open eyes on the road, counted from half-way before
        the first good frame: within one frame period of the first open frame + 1 s (+ the guard's frame, F1)."""
        for fps, st in self._streams_with_drops(Seg(4.0, closed=True)):
            with self.subTest(fps=fps, n=len(st)):
                eng = DC.DualEngine()
                outs = run(eng, st)
                self.assertEqual(eng.mismatches, [])
                self.assertTrue(events(outs, "SLEEP"))
                t1 = _first_after(st, WARM_S + 4.0)
                t_clr = next(o.t for o in outs if o.t >= t1 - EPS and o.critical_level == 0)
                late = t_clr - (t1 + 1.0)
                self.assertGreaterEqual(late, -_max_gap(st) / 2 - EPS, late)
                self.assertLessEqual(late, _max_gap(st) + EPS, late)

if __name__ == "__main__":
    unittest.main()
