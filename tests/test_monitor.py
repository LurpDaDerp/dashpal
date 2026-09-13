"""DriverMonitor end to end on synthetic streams (DESIGN §7)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from dms.alerts import Event, EventType, Severity  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.monitor import AlertArbiter, DriverMonitor, FrameFeatures  # noqa: E402
from synthetic import SyntheticDriver  # noqa: E402


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.cfg = DmsConfig()
        self.m = DriverMonitor(self.cfg, gaze_model=False)

    def test_end_to_end_calibrates_and_flags_a_long_glance(self):
        d = SyntheticDriver()
        outs = d.run(self.m, 100.0)
        self.assertEqual(outs[-1].confidence, "CONFIRMED")
        self.assertEqual(outs[-1].zone, "ROAD")
        self.assertLess(abs(outs[-1].rel_left), 6.0)
        outs = d.run(self.m, 4.0, left=-25.0, up=-20.0, head_follow=0.3)
        types = [e.type for o in outs for e in o.events]
        self.assertIn(EventType.LONG_GLANCE, types)
        self.assertEqual(outs[-1].zone, "CENTER_STACK")
        voiced = [o.voiced for o in outs if o.voiced is not None]
        self.assertTrue(voiced)
        self.assertEqual(voiced[0].type, EventType.LONG_GLANCE)
        outs = d.run(self.m, 2.0)
        self.assertEqual(outs[-1].zone, "ROAD")

    def test_driver_not_visible(self):
        d = SyntheticDriver()
        d.run(self.m, 5.0)
        outs = d.run(self.m, 12.0, face=False)
        ev = [e for o in outs for e in o.events if e.type == EventType.DRIVER_NOT_VISIBLE]
        self.assertTrue(ev)
        self.assertFalse(ev[0].extra.get("audible"))
        self.assertTrue(any(e.extra.get("audible") for e in ev))
        self.assertFalse(outs[-1].face_present)
        self.assertIsNone(outs[-1].gaze)

    def test_arbiter_priority_and_cooldown(self):
        arb = AlertArbiter(self.cfg)
        e1 = Event(EventType.LONG_GLANCE, 10.0, 8.0)
        e2 = Event(EventType.MICROSLEEP, 10.0, 7.0)
        e3 = Event(EventType.BLINK, 10.0, 10.0)
        voiced, active = arb.update(10.0, [e1, e3, e2])
        self.assertEqual(voiced.type, EventType.MICROSLEEP)
        self.assertIn("LONG_GLANCE", active)
        self.assertNotIn("BLINK", active)
        voiced, _ = arb.update(11.0, [Event(EventType.LONG_GLANCE, 11.0, 8.0)])
        self.assertIsNone(voiced)                       # a lower-priority alert waits 3 s after the siren
        voiced, _ = arb.update(13.5, [Event(EventType.LONG_GLANCE, 13.5, 8.0)])
        self.assertEqual(voiced.type, EventType.LONG_GLANCE)
        voiced, _ = arb.update(14.5, [Event(EventType.LONG_GLANCE, 14.5, 8.0)])
        self.assertIsNone(voiced)                       # 4 s cooldown
        voiced, _ = arb.update(17.6, [Event(EventType.LONG_GLANCE, 17.6, 8.0)])
        self.assertEqual(voiced.type, EventType.LONG_GLANCE)
        voiced, _ = arb.update(18.0, [Event(EventType.OFF_ROAD_GLANCE, 18.0, 17.0, extra={"audible": False})])
        self.assertIsNone(voiced)
        voiced, _ = arb.update(18.2, [Event(EventType.MICROSLEEP, 18.2, 16.7)])
        self.assertEqual(voiced.type, EventType.MICROSLEEP)   # a higher priority interrupts at once
        voiced, _ = arb.update(18.7, [Event(EventType.MICROSLEEP, 18.7, 16.7)])
        self.assertIsNone(voiced)
        voiced, _ = arb.update(19.8, [Event(EventType.MICROSLEEP, 19.8, 16.7)])
        self.assertEqual(voiced.type, EventType.MICROSLEEP)   # critical repeats every 1.5 s

    def test_jsonl_round_trip(self):
        d = SyntheticDriver()
        outs = d.run(self.m, 25.0)
        line = json.dumps(outs[-1].to_dict())
        back = json.loads(line)
        self.assertEqual(back["confidence"], outs[-1].confidence)
        self.assertIsInstance(back["events"], list)
        self.assertIn("quality", back)
        self.assertTrue(all(isinstance(v, (int, float, str, list, dict, bool)) or v is None for v in back.values()))

    def test_reset_clears_everything(self):
        d = SyntheticDriver()
        d.run(self.m, 30.0)
        self.assertNotEqual(self.m.process_prediction(*d.frame()).confidence, "NONE")
        self.m.reset()
        self.assertEqual(self.m.process_prediction(*d.frame()).confidence, "NONE")

    def test_head_rules_before_calibration(self):
        d = SyntheticDriver()
        d.run(self.m, 20.0)
        outs = d.run(self.m, 3.0, left=-70.0, up=0.0, head_follow=0.8)
        self.assertIn(EventType.HEAD_TURNED, [e.type for o in outs for e in o.events])


if __name__ == "__main__":
    unittest.main()
