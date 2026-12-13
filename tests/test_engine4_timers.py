"""dms decision-layer timer edges: the single-glance limit at exactly 3.0 s, speed tiers, the speed gate with its hysteresis,
on-road blips, VATS and its 2 s clear, glance logging. These run with decision.glance_curve false (the speed tiers, the old
behaviour that the switch must keep); the deviation-dependent limit is tested in test_engine4_curve.py."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dms import config as C  # noqa: E402
from dms.decision import DecisionLayer, FrameIn  # noqa: E402

OFF, ON = 40.0, 0.0


def layer(**over):
    cfg = C.load()["decision"]
    cfg.update(glance_curve=False)
    cfg.update(over)
    return DecisionLayer(cfg)


def feed(dl, script, speed=math.nan):
    """script: list of (t, yaw) frames; returns all events and the outputs."""
    ev, outs = [], []
    for item in script:
        t, y = item[0], item[1]
        sp = item[2] if len(item) > 2 else speed
        o = dl.step(FrameIn(t, "face", True, "both", y, 0.0, 0.0, 0.0, False, sp))
        ev += o.events
        outs.append(o)
    return ev, outs


def glance(on_until, off_from, off_until, step=0.1, back=True, tail=1.0):
    """On-road frames every `step` up to on_until, off-road frames from off_from to off_until, then on-road again."""
    fr, t = [], 0.0
    while t <= on_until + 1e-9:
        fr.append((round(t, 6), ON))
        t += step
    t = off_from
    while t <= off_until + 1e-9:
        fr.append((round(t, 6), OFF))
        t += step
    if back:
        t = off_until + step
        while t <= off_until + tail + 1e-9:
            fr.append((round(t, 6), ON))
            t += step
    return fr


def starts(ev, cause=None):
    return [e for e in ev if e.kind == "distraction_start" and (cause is None or e.cause == cause)]


class SingleGlance(unittest.TestCase):
    def test_exactly_2_5s_at_50kmh(self):
        # last on-road frame 1.0, first off-road frame 1.2: the glance starts half-way, at 1.1; off-road frames to 3.6
        ev, outs = feed(layer(), glance(1.0, 1.2, 3.6), speed=60.0)
        s = starts(ev, "long_glance")
        self.assertEqual(len(s), 1)
        self.assertAlmostEqual(s[0].t, 3.6, places=9)
        self.assertAlmostEqual(s[0].t - s[0].t_onset, 2.5, places=9)

    def test_2_4s_does_not_fire_at_50kmh(self):
        ev, _ = feed(layer(), glance(1.0, 1.2, 3.5), speed=60.0)
        self.assertEqual(starts(ev), [])

    def test_tier_20_to_50_is_3_5s(self):
        ev, _ = feed(layer(), glance(1.0, 1.2, 4.6), speed=30.0)
        s = starts(ev, "long_glance")
        self.assertEqual(len(s), 1)
        self.assertAlmostEqual(s[0].t - s[0].t_onset, 3.5, places=9)
        ev, _ = feed(layer(), glance(1.0, 1.2, 4.5), speed=30.0)
        self.assertEqual(starts(ev), [])

    def test_tier_unknown_speed_is_2_5s(self):
        ev, _ = feed(layer(), glance(1.0, 1.2, 3.6, step=0.1))
        s = starts(ev, "long_glance")
        self.assertEqual(len(s), 1)
        self.assertAlmostEqual(s[0].t - s[0].t_onset, 2.5, places=6)
        ev, _ = feed(layer(), glance(1.0, 1.2, 3.5, step=0.1))
        self.assertEqual(starts(ev), [])

    def test_boundary_50kmh_belongs_to_the_2_5s_tier(self):
        ev, _ = feed(layer(), glance(1.0, 1.2, 4.1), speed=50.0)
        self.assertEqual(len(starts(ev, "long_glance")), 1)
        ev, _ = feed(layer(), glance(1.0, 1.2, 4.1), speed=49.9)
        self.assertEqual(starts(ev), [])

    def test_below_20kmh_no_warning_but_glance_logged(self):
        ev, outs = feed(layer(), glance(1.0, 1.2, 9.0), speed=10.0)
        self.assertEqual(starts(ev), [])
        g = [e for e in ev if e.kind == "glance"]
        self.assertEqual(len(g), 1)
        self.assertAlmostEqual(g[0].detail, 9.05 - 1.1, places=6)   # from half-way before the first off-road frame to half-way after the last
        self.assertFalse(outs[-1].gate_open)

    def test_short_glance_not_logged(self):
        ev, _ = feed(layer(), glance(1.0, 1.2, 2.8), speed=60.0)
        self.assertEqual([e for e in ev if e.kind == "glance"], [])


class SpeedGate(unittest.TestCase):
    def _run(self, speeds_after):
        """Gate opened at 25 km/h, then the given (t, speed) frames on-road, then a 4 s glance at 25 km/h... returns gate states."""
        dl = layer()
        fr = [(round(0.1 * k, 6), ON, 25.0) for k in range(11)]
        fr += [(t, ON, s) for t, s in speeds_after]
        _, outs = feed(dl, fr)
        return outs

    def test_hysteresis_stays_open_above_15(self):
        outs = self._run([(1.0 + 0.1 * k, 17.0) for k in range(1, 60)])
        self.assertTrue(outs[-1].gate_open)

    def test_closes_after_2s_below_15(self):
        outs = self._run([(round(1.0 + 0.1 * k, 6), 14.0) for k in range(1, 22)])
        self.assertFalse(outs[-1].gate_open)

    def test_still_open_after_1_9s_below_15(self):
        outs = self._run([(round(1.0 + 0.1 * k, 6), 14.0) for k in range(1, 20)])
        self.assertTrue(outs[-1].gate_open)

    def test_closed_gate_ends_running_warning(self):
        dl = layer()
        fr = [(round(0.1 * k, 6), ON, 60.0) for k in range(11)] + [(round(1.1 + 0.1 * k, 6), OFF, 60.0) for k in range(40)]
        fr += [(round(5.1 + 0.1 * k, 6), OFF, 5.0) for k in range(30)]
        ev, outs = feed(dl, fr)
        self.assertEqual(len(starts(ev, "long_glance")), 1)
        self.assertTrue(any(e.kind == "distraction_end" and e.cause == "long_glance" for e in ev))
        self.assertEqual(outs[-1].active, ())

    def test_unknown_speed_keeps_gate_open(self):
        _, outs = feed(layer(), [(0.1 * k, ON, math.nan) for k in range(1, 10)])
        self.assertTrue(outs[-1].gate_open)


class Blips(unittest.TestCase):
    def test_short_blip_keeps_glance(self):
        # off-road 1.2-2.6, on-road blip frames 2.7-2.8 (0.2 s), off-road again 2.9-...: one glance, alert at 2.5 s from onset
        fr = [(round(0.1 * k, 6), ON) for k in range(11)] + [(round(1.2 + 0.1 * k, 6), OFF) for k in range(15)]
        fr += [(2.7, ON), (2.8, ON)] + [(round(2.9 + 0.1 * k, 6), OFF) for k in range(25)]
        ev, _ = feed(layer(), fr, speed=60.0)
        s = starts(ev, "long_glance")
        self.assertEqual(len(s), 1)
        self.assertAlmostEqual(s[0].t_onset, 1.1, places=6)
        self.assertAlmostEqual(s[0].t, 3.9, places=6)          # the 0.2 s blip itself does not count toward the 2.5 s

    def test_long_blip_ends_glance(self):
        fr = [(round(0.1 * k, 6), ON) for k in range(11)] + [(round(1.2 + 0.1 * k, 6), OFF) for k in range(15)]
        fr += [(round(2.7 + 0.1 * k, 6), ON) for k in range(5)] + [(round(3.2 + 0.1 * k, 6), OFF) for k in range(25)]
        ev, _ = feed(layer(), fr, speed=60.0)
        s = starts(ev, "long_glance")
        self.assertTrue(all(x.t_onset > 3.0 for x in s))      # the first glance ended; only the second one can alert


class Vats(unittest.TestCase):
    def _pattern(self, n, off_s=2.5, on_s=0.5, tail_on_s=3.0, step=0.1):
        fr, t = [], 0.0
        for k in range(11):
            fr.append((round(t, 6), ON))
            t += step
        for _ in range(n):
            for _ in range(int(round(off_s / step))):
                fr.append((round(t, 6), OFF))
                t += step
            for _ in range(int(round(on_s / step))):
                fr.append((round(t, 6), ON))
                t += step
        for _ in range(int(round(tail_on_s / step))):
            fr.append((round(t, 6), ON))
            t += step
        return fr

    def test_vats_fires_at_10s_in_30s(self):
        ev, outs = feed(layer(), self._pattern(5), speed=60.0)
        self.assertEqual(starts(ev, "long_glance"), [])
        v = starts(ev, "vats")
        self.assertEqual(len(v), 1)
        self.assertGreaterEqual(v[0].detail, 10.0 - 1e-6)

    def test_vats_not_before_10s(self):
        ev, _ = feed(layer(), self._pattern(3), speed=60.0)
        self.assertEqual(starts(ev, "vats"), [])

    def _clear_delay(self, clear_s):
        """Seconds between the return to the road and the VATS clear (window 12 s, limit 9 s so the 2 s rule binds)."""
        dl = layer(vats_window_s=12.0, vats_limit_s=9.0, vats_clear_onroad_s=clear_s)
        fr = self._pattern(5, tail_on_s=0.0)
        ev, outs = feed(dl, fr, speed=60.0)
        self.assertEqual(len(starts(ev, "vats")), 1)
        t = fr[-1][0]
        on_since = None
        for k in range(1, 200):
            tt = round(t + 0.1 * k, 6)
            o = dl.step(FrameIn(tt, "face", True, "both", ON, 0.0, 0.0, 0.0, False, 60.0))
            on_since = dl.on_since if on_since is None else on_since
            for e in o.events:
                if e.kind == "distraction_end" and e.cause == "vats":
                    return tt - on_since
        return math.inf

    def test_vats_cleared_after_2s_on_road(self):
        d = self._clear_delay(2.0)
        self.assertGreaterEqual(d, 2.0 - 1e-6)
        self.assertLess(d, 2.0 + 0.1 + 1e-6)

    def test_reference_clears_after_1s(self):
        self.assertLess(self._clear_delay(1.0), 2.0)
        self.assertEqual(C.reference_mode()["decision"]["vats_clear_onroad_s"], 1.0)
        self.assertEqual(C.load()["decision"]["vats_clear_onroad_s"], 2.0)


if __name__ == "__main__":
    unittest.main()
