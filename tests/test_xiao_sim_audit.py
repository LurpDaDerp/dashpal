"""The XIAO app's glue fixes of the audit (docs/rewrite/tracks/AUDIT.md), end to end in firmware/host/xiao_sim (main.cpp as it
is, the engine wrapper and dms_engine, the vision-board link core, the Bluetooth link cores):

- a vision board that reports a camera-path error sends FRAMEs without a usable front end: they do not reach the engine
  (no face-lost rule, no aim watch, no stored re-aim flag), and STATUS is camera error;
- the engine task keeps one time base: ticks never stamp an output earlier than a FRAME's, so a critical level never steps
  back (the phone's ALERT levels only rise during a closure);
- a mount quarter-turn change in the FRAMEs (orient_k) makes the engine learn its centre again (CALIBRATION_RESET).
Skipped without the cryptography package or the mbedTLS tree (as tests/test_xiao_sim.py)."""
from __future__ import annotations

import dataclasses
import unittest

from tests import xiao_sim_harness as H

ERR_MODEL = 1 << 5


def frames_of(driver):
    return [(fr.t, fr) for fr, _ in driver.frames()]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if H.dp is None:
            raise unittest.SkipTest("the cryptography package is not installed")
        H.build()

    def run_drive(self, drive):
        sim = H.XSim("xiao_sim")
        try:
            sim.run(drive)
        finally:
            sim.close()
        return sim, H.parse_trace(sim.lines)


class CameraErrorFrames(Base):
    def test_frames_of_a_broken_front_end_do_not_feed_the_engine(self):
        from tests.engine4_synth import Driver, Seg
        dr = Driver(fps=5.0, seed=4, segs=[Seg(40.0), Seg(170.0, face=False)])
        t_fault = 1.5 + 40.0                     # XIAO time: the WE2 reports a missing model from here (HEALTH bit 5)
        drive = H.make_drive(frames_of(dr), speed_fn=lambda t: 60.0, health_err_fn=lambda t: ERR_MODEL if t >= t_fault else 0)
        sim, calls = self.run_drive(drive)
        ids = [e[0] for e in H.got_events(sim)]
        self.assertNotIn(32, ids)                # no CAMERA_AIM (a model fault is not a camera to re-aim)
        self.assertNotIn(5, ids)                 # no FACE_LOST
        late = [c for c in calls if c.kind == "f" and c.now_us * 1e-6 > t_fault + 1.5]
        self.assertEqual(late, [])               # no FRAME reached the engine once the fault was reported
        ticks = [c for c in calls if c.kind == "k" and c.now_us * 1e-6 > t_fault + 3.0]
        self.assertTrue(ticks and all(c.camera_ok == 0 for c in ticks))
        states = [f["state"] for n, f in sim.rx_frames if n == "STATUS"]
        self.assertEqual(states[-1], 6)          # camera error
        self.assertFalse([ln for ln in sim.lines if ln.startswith("NVS dms_aim")])   # the re-aim flag is not stored


class OneTimeBase(Base):
    def test_critical_level_never_steps_back(self):
        from tests.engine4_synth import Driver, Seg
        dr = Driver(fps=5.0, seed=5, segs=[Seg(60.0), Seg(12.0, closed=True), Seg(10.0)])
        drive = H.make_drive(frames_of(dr), speed_fn=lambda t: 80.0, latency_ms=200.0, jitter_ms=40.0)
        sim, calls = self.run_drive(drive)
        out = [c for c in calls if c.kind in "fk" and not c.dropped]
        times = [c.t for c in out]
        self.assertEqual([i for i in range(1, len(times)) if times[i] <= times[i - 1]], [])   # one increasing time base
        lv = [(c.t, c.level) for c in out if c.sound == 3]
        self.assertGreater(len(lv), 20)
        self.assertEqual([(a, b) for a, b in zip(lv, lv[1:]) if b[1] < a[1]], [])          # no step back
        levels = [f["level"] for n, f in sim.rx_frames if n == "ALERT" and f["tier"] == 3]
        self.assertEqual(levels, sorted(levels))


class OrientChange(Base):
    def test_quarter_turn_change_recalibrates(self):
        from tests.engine4_synth import Driver, Seg
        dr = Driver(fps=5.0, seed=6, segs=[Seg(60.0), Seg(20.0)])
        frames = [(t, dataclasses.replace(fr, orient_k=1) if t > 60.0 else fr) for t, fr in frames_of(dr)]
        sim, calls = self.run_drive(H.make_drive(frames, speed_fn=lambda t: 60.0))
        ids = [e[0] for e in H.got_events(sim)]
        self.assertIn(20, ids)                   # CALIBRATED (before)
        self.assertIn(22, ids)                   # CALIBRATION_RESET at the change
        self.assertNotIn(3, ids)                 # no LONG_GLANCE while the driver looks ahead


if __name__ == "__main__":
    unittest.main()
