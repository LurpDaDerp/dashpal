"""firmware/xiao_esp32s3_sense/demo_config.json: the demo profile (quick calibration, short look-away
limit) is a valid board config and does what it promises on the camera-only board (speed unknown)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from dms.config import DmsConfig  # noqa: E402
from scenarios import Driver, run  # noqa: E402

DEMO = ROOT / "firmware" / "xiao_esp32s3_sense" / "demo_config.json"
NAN = float("nan")


class DemoConfigTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(DEMO.read_text(encoding="utf-8"))
        self.cfg = DmsConfig().update(self.data).validate()

    def test_valid_board_config(self):
        import dms_device
        self.assertEqual(dms_device.check_config(self.data), [])

    def drive(self, fps, look_s=None):
        d = Driver(cfg=self.cfg, fps=fps, speed=NAN, seed=3)
        d.road(120)
        t0 = d.t
        if look_s:
            d.glance(30, -25, look_s)   # the centre stack
            d.road(15)
        _, outs = run(d.frames, self.cfg)
        return t0, outs

    def test_quick_calibration_and_no_false_alert(self):
        for fps in (2.0, 1.0, 0.5):
            _, outs = self.drive(fps)
            calibrated = next(o.t for o in outs if o.calib_status == "CALIBRATED")
            self.assertLess(calibrated, 25.0, fps)
            self.assertEqual([e.type.value for o in outs for e in o.events if e.audible], [], fps)

    def test_short_look_away_alerts(self):
        for fps in (2.0, 1.0, 0.5):
            t0, outs = self.drive(fps, look_s=3.0)
            hits = [e for o in outs for e in o.events if e.t >= t0 and e.audible and e.type.value == "LONG_GLANCE"]
            self.assertTrue(hits, fps)
            self.assertLessEqual(hits[0].t - t0, 2.0 + 1e-6, fps)


if __name__ == "__main__":
    unittest.main()
