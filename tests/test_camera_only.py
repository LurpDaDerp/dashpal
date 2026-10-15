"""Camera-only policy: calibration and alerts with no vehicle sensors, in Python and C."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unittest
from unittest.mock import patch

import numpy as np

from dms.landmarks import LandmarkFrame
from dms.monitor import DriverMonitor
from dms.features import FrameInput
from tests import parity_streams as ps
from tests.scenarios import events, run
from tests.test_c_core_parity import Report, run_stream


def without_vehicle_context(stream):
    for frame in stream.frames:
        frame.speed_kmh = frame.yaw_rate_dps = frame.local_min = math.nan
    return stream


class TestCameraOnly(unittest.TestCase):
    def check_stream(self, stream):
        stream = without_vehicle_context(stream)
        core, outputs = run(stream.frames, stream.cfg)
        self.assertTrue(any(o.calibrated for o in outputs))
        self.assertTrue(all(not o.speed_known for o in outputs))
        self.assertTrue(all(o.speed_kmh == 50.0 for o in outputs))
        ctx = core.context.state
        self.assertTrue(ctx.calib_ok)
        self.assertTrue(ctx.alert_ok and ctx.critical_ok)
        self.assertFalse(ctx.stationary or ctx.night)
        self.assertEqual((ctx.ext_left_deg, ctx.ext_right_deg), (0.0, 0.0))
        self.assertTrue(math.isnan(ctx.yaw_rate_dps) and math.isnan(ctx.local_min))
        report = Report()
        run_stream(report, "camera_only", stream)
        self.assertEqual(report.errors, [])
        return outputs

    def test_attentive_camera_only_calibrates_without_false_alerts(self):
        outs = self.check_stream(ps.build_stage1_mode())
        self.assertEqual(events(outs, audible=True), [])

    def test_camera_only_look_away_budget_edges(self):
        """No speed source: distraction.buffer_unknown_s (3.5 s)."""
        for duration, count in ((3.49, 0), (3.51, 1)):
            with self.subTest(duration=duration):
                outs = self.check_stream(ps.build_glance(30, -25, duration))
                hit = events(outs, "LONG_GLANCE")
                self.assertEqual(len(hit), count)
                if hit:
                    self.assertTrue(hit[0].audible)

    def test_camera_only_eye_closure(self):
        outs = self.check_stream(ps.build_closure(3.2))
        self.assertTrue(events(outs, "MICROSLEEP"))
        self.assertTrue(events(outs, "SLEEP"))

    def test_camera_only_face_absence_never_sounds(self):
        """No speed source: the no-face alert needs the phone's speed, so an absence is logged and stays silent."""
        outs = self.check_stream(ps.build_face_gone(60.0, 80.0))
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertFalse(f[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertTrue(all(o.sound == 0 for o in outs))

    def test_camera_only_fatigue(self):
        outs = self.check_stream(ps.build_fatigue_rise())
        self.assertTrue(outs[-1].fatigue_active)
        self.assertGreaterEqual(max(o.fatigue_score for o in outs), 60.0)

    def test_live_frontend_supplies_only_camera_features(self):
        monitor = DriverMonitor(gaze_model=False)
        # Guard both the face and face-missing paths at the live frontend boundary.
        for face in (False, True):
            frame = LandmarkFrame(1.0, np.zeros((478, 3)) if face else None, 640, 480, face, 1.0)
            with patch("dms.monitor.weak3d_cloud", return_value=np.ones((478, 3))), \
                 patch("dms.monitor.row_statistics", return_value=np.zeros(4)), \
                 patch("dms.monitor.extract", return_value=FrameInput(t=1.0)) as extract, \
                 patch.object(monitor.core, "step", wraps=monitor.core.step) as step:
                monitor.process(frame)
                inp = step.call_args.args[0]
                self.assertTrue(all(math.isnan(getattr(inp, k)) for k in ("speed_kmh", "yaw_rate_dps", "local_min")))
                if face:
                    self.assertFalse({"speed_kmh", "yaw_rate_dps", "local_min"} & extract.call_args.kwargs.keys())


if __name__ == "__main__":
    unittest.main()
