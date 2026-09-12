"""ForwardReference on synthetic gaze streams (docs/DESIGN.md §3)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from dms.alerts import EventType  # noqa: E402
from dms.calibration import ForwardReference  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.monitor import FrameFeatures  # noqa: E402
from dms.util import angles_to_vector, angular_distance_deg  # noqa: E402
from synthetic import SyntheticDriver, quality_for  # noqa: E402


def drive(ref: ForwardReference, driver: SyntheticDriver, seconds: float, **kw):
    states, events = [], []
    for _ in range(int(round(seconds * driver.fps))):
        t, g, r, f = driver.frame(**kw)
        st = ref.update(t, g, quality_for(f, kw.get("eyes_open", True)), f)
        states.append(st)
        events.extend(st.events)
    return states, events


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = DmsConfig()

    def test_converges_to_the_road_mode(self):
        ref = ForwardReference(self.cfg)
        d = SyntheticDriver(yaw0=8.0, pitch0=-4.0)
        states, events = drive(ref, d, 90.0)
        truth = angles_to_vector(8.0, -4.0)
        self.assertEqual(states[-1].confidence, "CONFIRMED")
        self.assertLess(angular_distance_deg(states[-1].reference, truth), 1.0)
        types = [e.type for e in events]
        self.assertIn(EventType.CALIBRATION_PROVISIONAL, types)
        self.assertIn(EventType.CALIBRATION_CONFIRMED, types)
        t_prov = next(e.t for e in events if e.type == EventType.CALIBRATION_PROVISIONAL)
        self.assertLess(t_prov, 25.0)

    def test_mirror_glances_do_not_move_it(self):
        ref = ForwardReference(self.cfg)
        d = SyntheticDriver()
        drive(ref, d, 60.0)
        for _ in range(12):
            drive(ref, d, 1.0, left=-30.0, up=15.0)   # rear-view mirror checks
            drive(ref, d, 4.0)
        st = drive(ref, d, 5.0)[0][-1]
        self.assertLess(angular_distance_deg(st.reference, angles_to_vector(5.0, -3.0)), 1.0)

    def test_ignores_a_90s_stare(self):
        ref = ForwardReference(self.cfg)
        d = SyntheticDriver()
        before = drive(ref, d, 90.0)[0][-1].reference
        states, events = drive(ref, d, 90.0, left=-5.0, up=-35.0, head_follow=0.3, noise=1.0)
        after = drive(ref, d, 30.0)[0][-1].reference
        self.assertLess(angular_distance_deg(before, after), 1.0)
        self.assertLess(max(angular_distance_deg(before, s.reference) for s in states), 1.0)
        self.assertNotIn(EventType.RECALIBRATED, [e.type for e in events])

    def test_replaces_on_a_persistent_shift(self):
        ref = ForwardReference(self.cfg)
        d = SyntheticDriver()
        drive(ref, d, 90.0)
        # the camera is bumped: everything (gaze, head, eyes neutral) moves by 12 deg yaw
        d.yaw0 += 12.0
        d.head_yaw0 += 12.0
        states, events = drive(ref, d, 150.0)
        recal = [e for e in events if e.type == EventType.RECALIBRATED]
        self.assertEqual(len(recal), 1)
        self.assertLess(recal[0].t - 90.0, self.cfg.calibration.recal_persist_s + self.cfg.calibration.tau_short_s + 30.0)
        self.assertLess(angular_distance_deg(states[-1].reference, angles_to_vector(17.0, -3.0)), 1.5)

    def test_fast_path_after_absence(self):
        ref = ForwardReference(self.cfg)
        d = SyntheticDriver()
        drive(ref, d, 90.0)
        _, ev_gap = drive(ref, d, 70.0, face=False)
        self.assertIn(EventType.REFERENCE_STALE, [e.type for e in ev_gap])
        # a different driver with a different forward direction sits down
        d2 = SyntheticDriver(yaw0=-6.0, pitch0=2.0, head_yaw=-5.0, iris_x0=0.03, iris_y0=0.02, ear_open=0.27, seed=3)
        d2.t0 = d.t
        states, events = drive(ref, d2, 60.0)
        # either the statistics jump (DRIVER_CHANGE, fresh bootstrap) or the disagreeing short mode
        # (RECALIBRATED) must hand the reference to the new driver quickly
        fast = [e for e in events if e.type in (EventType.RECALIBRATED, EventType.DRIVER_CHANGE)]
        self.assertTrue(fast, [e.type for e in events])
        settled = next(s.t for s in zip(states, range(len(states))) if False) if False else None
        ok_t = [d2.t0 + (k + 1) / d2.fps for k, s in enumerate(states)
                if s.reference is not None and s.confidence != "STALE" and angular_distance_deg(s.reference, angles_to_vector(-6.0, 2.0)) < 1.5]
        self.assertTrue(ok_t, "reference never settled on the new driver")
        self.assertLess(ok_t[0] - d2.t0, 45.0)
        self.assertLess(angular_distance_deg(states[-1].reference, angles_to_vector(-6.0, 2.0)), 1.5)

    def test_revalidates_the_same_driver_after_absence(self):
        ref = ForwardReference(self.cfg)
        d = SyntheticDriver()
        drive(ref, d, 90.0)
        drive(ref, d, 70.0, face=False)
        states, events = drive(ref, d, 40.0)
        self.assertNotIn(EventType.RECALIBRATED, [e.type for e in events])
        self.assertIn("PROVISIONAL", [s.confidence for s in states])
        self.assertLess(angular_distance_deg(states[-1].reference, angles_to_vector(5.0, -3.0)), 1.0)

    def test_camera_moved_geometry_trigger(self):
        ref = ForwardReference(self.cfg)
        d = SyntheticDriver()
        drive(ref, d, 60.0)
        _, events = drive(ref, d, 20.0, center=(0.75, 0.4))
        self.assertIn(EventType.CAMERA_MOVED, [e.type for e in events])

    def test_reset(self):
        ref = ForwardReference(self.cfg)
        d = SyntheticDriver()
        drive(ref, d, 40.0)
        ref.reset()
        self.assertEqual(ref.update(d.t, None, quality_for(FrameFeatures(t=d.t, face_present=False)), FrameFeatures(t=d.t, face_present=False)).confidence, "NONE")


if __name__ == "__main__":
    unittest.main()
