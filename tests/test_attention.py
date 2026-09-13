"""AttentionRules: zones, glances, accumulation, buffer, phone pattern, head rules (DESIGN §5)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.alerts import EventType  # noqa: E402
from dms.attention import AttentionRules, classify, driver_relative  # noqa: E402
from dms.config import DmsConfig  # noqa: E402


def run(rules: AttentionRules, t0: float, seconds: float, left: float, up: float, fps: float = 30.0, usable: bool = True,
        confidence: str = "CONFIRMED", head_dev=None, head_pitch=None):
    events, states = [], []
    n = int(round(seconds * fps))
    for k in range(n):
        t = t0 + (k + 1) / fps
        st = rules.update(t, (left, up) if usable else None, usable, head_dev, head_pitch, confidence)
        events.extend(st.events)
        states.append(st)
    return t0 + n / fps, events, states


class ZoneTest(unittest.TestCase):
    def test_zone_mapping(self):
        z = DmsConfig().zones
        self.assertEqual(classify(0, 0, z).name, "ROAD")
        self.assertEqual(classify(14, 0, z).name, "ROAD")
        self.assertEqual(classify(20, 0, z).name, "ROAD_WIDE")
        self.assertEqual(classify(-30, 15, z).name, "REARVIEW_MIRROR")
        self.assertEqual(classify(50, -5, z).name, "LEFT_MIRROR")
        self.assertEqual(classify(-60, -5, z).name, "RIGHT_MIRROR")
        self.assertEqual(classify(0, -20, z).name, "CLUSTER")
        self.assertEqual(classify(-30, -25, z).name, "CENTER_STACK")
        self.assertEqual(classify(0, -40, z).name, "LAP")
        self.assertEqual(classify(-60, 10, z).name, "PASSENGER")
        self.assertEqual(classify(90, 0, z).name, "DRIVER_WINDOW")
        self.assertEqual(classify(0, 30, z).name, "UP")
        self.assertEqual(classify(-100, -40, z).name, "OTHER")

    def test_provisional_margin_widens_far_zones(self):
        z = DmsConfig().zones
        self.assertEqual(classify(0, -34, z).name, "LAP")
        self.assertNotEqual(classify(0, -34, z, 5.0).name, "LAP")
        self.assertEqual(classify(0, -40, z, 5.0).name, "LAP")
        self.assertEqual(classify(77, 0, z).name, "DRIVER_WINDOW")
        self.assertNotEqual(classify(77, 0, z, 5.0).name, "DRIVER_WINDOW")

    def test_driver_relative_mapping(self):
        a = DmsConfig().attention
        self.assertEqual(driver_relative(10.0, -3.0, a), (10.0, -3.0))
        a.image_right_is_driver_left = False
        self.assertEqual(driver_relative(10.0, -3.0, a), (-10.0, -3.0))
        a.image_right_is_driver_left = True
        a.driver_side = "right"
        self.assertEqual(driver_relative(10.0, -3.0, a), (-10.0, -3.0))
        a.driver_side = "left"
        a.rel_yaw_gain = 2.0
        self.assertEqual(driver_relative(10.0, -3.0, a), (20.0, -3.0))


class RulesTest(unittest.TestCase):
    def setUp(self):
        self.cfg = DmsConfig()
        self.rules = AttentionRules(self.cfg)

    def test_long_glance_with_gap_tolerance(self):
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        self.assertFalse(ev)
        t, ev, _ = run(self.rules, t, 2.5, -25, -20)      # centre stack 2.5 s (limit 3.0 s)
        self.assertFalse([e for e in ev if e.type == EventType.LONG_GLANCE])
        t, ev, _ = run(self.rules, t, 0.2, 0, 0)          # back to the road briefly (< gap tolerance)
        t, ev, _ = run(self.rules, t, 0.6, -25, -20)      # 2.5 + 0.2 + 0.6 = 3.3 s -> long glance
        self.assertTrue([e for e in ev if e.type == EventType.LONG_GLANCE])
        t, ev, _ = run(self.rules, t, 0.5, 0, 0)          # back for good
        t, ev, _ = run(self.rules, t, 2.9, -25, -20)      # a fresh 2.9 s glance: no event
        self.assertFalse([e for e in ev if e.type == EventType.LONG_GLANCE])

    def test_mirror_glance_uses_longer_limit_and_stare_escalates(self):
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, ev, _ = run(self.rules, t, 3.5, -30, 15)       # rear-view mirror 3.5 s: allowed (4 s)
        self.assertFalse([e for e in ev if e.type == EventType.LONG_GLANCE])
        t, ev, _ = run(self.rules, t, 3.0, -30, 15)       # 6.5 s -> long glance then prolonged stare
        types = [e.type for e in ev]
        self.assertIn(EventType.LONG_GLANCE, types)
        self.assertIn(EventType.PROLONGED_STARE, types)

    def test_far_glance_and_phone_pattern(self):
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        all_ev = []
        for _ in range(3):
            t, ev, _ = run(self.rules, t, 0.6, 0, -40)   # quick lap glances (0.6 s)
            all_ev += ev
            t, ev, _ = run(self.rules, t, 3.0, 0, 0)
            all_ev += ev
        far = [e for e in all_ev if e.type == EventType.OFF_ROAD_GLANCE]
        self.assertEqual(len(far), 3)
        self.assertTrue(all(not e.extra.get("audible", True) for e in far))
        self.assertTrue([e for e in all_ev if e.type == EventType.PHONE_PATTERN])
        t, ev, _ = run(self.rules, t, 1.2, 0, -40)       # a 1.2 s lap glance is audible
        self.assertTrue([e for e in ev if e.type == EventType.OFF_ROAD_GLANCE and e.extra.get("audible")])

    def test_far_rules_run_while_provisional_with_margin(self):
        t, ev, _ = run(self.rules, 0.0, 1.0, 0, -34, confidence="PROVISIONAL")
        self.assertFalse([e for e in ev if e.type == EventType.OFF_ROAD_GLANCE])
        t, ev, _ = run(self.rules, t, 1.0, 0, -45, confidence="PROVISIONAL")
        self.assertTrue([e for e in ev if e.type == EventType.OFF_ROAD_GLANCE])
        t, ev, _ = run(self.rules, t, 3.0, -25, -20, confidence="PROVISIONAL")
        self.assertFalse([e for e in ev if e.type == EventType.LONG_GLANCE])

    def test_vats_accumulation(self):
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        all_ev = []
        for _ in range(6):
            t, ev, _ = run(self.rules, t, 1.8, -25, -20)  # 1.8 s glances, never a long glance
            all_ev += ev
            t, ev, _ = run(self.rules, t, 1.0, 0, 0)
            all_ev += ev
        self.assertFalse([e for e in all_ev if e.type == EventType.LONG_GLANCE])
        self.assertTrue([e for e in all_ev if e.type == EventType.VATS_DISTRACTION])  # 10.8 s off road in 16.8 s

    def test_attend_buffer_dynamics(self):
        t, ev, st = run(self.rules, 0.0, 3.0, 0, 0)
        self.assertAlmostEqual(st[-1].buffer_s, 2.0, places=2)
        t, ev, st = run(self.rules, t, 1.0, -25, -20)
        self.assertAlmostEqual(st[-1].buffer_s, 1.0, delta=0.1)
        t, ev, st = run(self.rules, t, 1.0, -30, 15)      # mirror: 1 s delay before it decreases
        self.assertAlmostEqual(st[-1].buffer_s, 1.0, delta=0.1)
        t, ev, st = run(self.rules, t, 1.2, -30, 15)
        self.assertLess(st[-1].buffer_s, 0.05)
        self.assertTrue([e for e in ev if e.type == EventType.ATTENTION_BUFFER_EMPTY])
        t, ev, st = run(self.rules, t, 1.0, 0, 0)
        self.assertAlmostEqual(st[-1].buffer_s, 0.9, delta=0.1)   # refill after 0.1 s latency

    def test_head_rules_without_gaze(self):
        # eyes unreadable: the head rules are the fallback and become audible after head_rule_audible_s (4 s)
        t, ev, _ = run(self.rules, 0.0, 3.0, 0, 0, usable=False, confidence="NONE", head_dev=40.0, head_pitch=-5.0)
        self.assertFalse([e for e in ev if e.type == EventType.HEAD_TURNED])
        t, ev, _ = run(self.rules, t, 1.5, 0, 0, usable=False, confidence="NONE", head_dev=40.0, head_pitch=-5.0)
        turned = [e for e in ev if e.type == EventType.HEAD_TURNED]
        self.assertTrue(turned)
        self.assertTrue(turned[0].extra.get("audible", True))
        t, ev, _ = run(self.rules, t, 4.5, 0, 0, usable=False, confidence="NONE", head_dev=25.0, head_pitch=-25.0)
        types = [e.type for e in ev]
        self.assertIn(EventType.HEAD_DOWN, types)
        self.assertNotIn(EventType.HEAD_TURNED, types)

    def test_head_rules_silent_while_gaze_is_readable(self):
        # a normal mirror check turns the head 45 deg with a readable gaze: logged at 2 s, never voiced
        self.rules.reset()
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, ev, _ = run(self.rules, t, 2.5, -30, 15, head_dev=45.0, head_pitch=0.0)
        turned = [e for e in ev if e.type == EventType.HEAD_TURNED]
        self.assertTrue(turned)
        self.assertFalse(turned[0].extra.get("audible", True))

    def test_unusable_gaze_holds_then_resets(self):
        t, ev, _ = run(self.rules, 0.0, 3.0, 0, 0)
        t, ev, _ = run(self.rules, t, 2.5, -25, -20)
        t, ev, _ = run(self.rules, t, 1.0, 0, 0, usable=False)   # hold: unreadable time counts neither way
        t, ev, st = run(self.rules, t, 0.3, -25, -20)              # 2.8 s observed: not yet
        self.assertFalse([e for e in ev if e.type == EventType.LONG_GLANCE])
        t, ev, st = run(self.rules, t, 0.4, -25, -20)              # 3.2 s observed -> long glance
        self.assertTrue([e for e in ev if e.type == EventType.LONG_GLANCE])
        t, ev, _ = run(self.rules, t, 2.5, 0, 0, usable=False)   # > 2 s unusable: reset
        t, ev, _ = run(self.rules, t, 1.0, -25, -20)
        self.assertFalse([e for e in ev if e.type == EventType.LONG_GLANCE])

    def test_gaze_concentration_info(self):
        t, ev, st = run(self.rules, 0.0, 65.0, 0, 0)
        self.assertTrue([e for e in ev if e.type == EventType.GAZE_CONCENTRATION])
        self.assertGreaterEqual(st[-1].prc, 0.99)


if __name__ == "__main__":
    unittest.main()
