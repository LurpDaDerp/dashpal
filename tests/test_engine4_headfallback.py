"""dms head-pose calibration fallback (T4 open issue 9): a driver whose eyes are never readable is calibrated from the resting
head direction and monitored head-only; when readable eyes return, the gaze centre takes over. Also the histogram edge bin
and the MONITORING_LIMITED start on gaze-skipped frames (T4 final check, open note 1)."""
from __future__ import annotations

import dataclasses
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine4_synth import Driver, Seg, calibrated_driver, events, run  # noqa: E402

from dms import config as C  # noqa: E402
from dms import events as E  # noqa: E402
from dms import geometry as G  # noqa: E402
from dms.calibration import _Hist  # noqa: E402
from dms.engine import Engine  # noqa: E402
from dms.frame import F_GAZE, F_GAZE_RAN  # noqa: E402

DARK = (False, False)        # eyes never readable (dark sunglasses, infrared glare)


def no_gaze(stream):
    """The vision board sends no gaze when no eye is readable (bit 1 clear, bit 10 set: the model ran, no valid gaze)."""
    out = []
    for fr, ctx in stream:
        if fr.face and not (fr.flags & (1 << 3) or fr.flags & (1 << 4)):
            fr = dataclasses.replace(fr, flags=(fr.flags & ~F_GAZE) | F_GAZE_RAN, gaze=(math.nan,) * 3)
        out.append((fr, ctx))
    return out


def sunglasses(segs, **kw):
    d = Driver(**kw)
    d.segs = segs
    return no_gaze(d.frames())


def cal_events(outs):
    return [e for e in events(outs, "CALIBRATED")]


class HeadOnlyCalibration(unittest.TestCase):
    def test_never_readable_eyes_calibrate_from_the_head(self):
        outs = run(Engine(), sunglasses([Seg(60, eyes_ok=DARK)]))
        ce = cal_events(outs)
        self.assertEqual(len(ce), 1)
        self.assertEqual(ce[0].detail, "head_only")
        self.assertGreaterEqual(ce[0].t, 30.0)
        self.assertLess(ce[0].t, 32.5)
        after = [o for o in outs if o.t > ce[0].t]
        self.assertTrue(all(o.calibrated and o.status == E.ST_MONITORING for o in after))
        # head deviations are measured against the learned head centre (the driver keeps the head still: near 0)
        self.assertTrue(all(abs(o.head_yaw) < 1.0 and abs(o.head_pitch) < 1.0 for o in after))
        self.assertTrue(all(math.isnan(o.dev_yaw) for o in after))
        # MONITORING_LIMITED (head-only view) was reported, and never restored
        self.assertEqual(len(events(outs, "MONITORING_LIMITED")), 1)
        self.assertEqual(events(outs, "MONITORING_RESTORED"), [])

    def test_head_turn_warns_in_head_only_mode(self):
        outs = run(Engine(), sunglasses([Seg(90, eyes_ok=DARK), Seg(8, yaw=60, head_yaw=60.0, eyes_ok=DARK), Seg(10, eyes_ok=DARK)]))
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertAlmostEqual(lg[0].t - 90.0, 2.0, delta=0.2)          # head 60 deg = r 2 on the 30 deg head zone: 2.0 s
        self.assertTrue(lg[0].audible)
        self.assertIn(lg[0].detail, ("left", "right"))

    def test_eyes_only_glance_is_not_seen_in_head_only_mode(self):
        # gaze moves, head does not: in head-only mode only the head decides (the eyes cannot be read)
        outs = run(Engine(), sunglasses([Seg(60, eyes_ok=DARK), Seg(6, yaw=40, eyes_ok=DARK), Seg(5, eyes_ok=DARK)]))
        self.assertEqual(events(outs, "LONG_GLANCE"), [])

    def test_gaze_centre_takes_over_when_eyes_return(self):
        eng = Engine()
        outs = run(eng, sunglasses([Seg(45, eyes_ok=DARK), Seg(40), Seg(5), Seg(5.0, yaw=40, blinks=False), Seg(5)]))
        self.assertFalse(eng.rt.head_fb)
        ce = cal_events(outs)
        self.assertEqual([e.detail for e in ce], ["head_only"])
        # the handover needs 30 s of readable-eye face time decayed with tau_s 120 s (about 34.5 s of continuous readable
        # eyes): eyes back at 45 s, gaze centre from about 79.5 s, restored 2 s later
        rest = events(outs, "MONITORING_RESTORED")
        self.assertEqual(len(rest), 1)
        self.assertGreater(rest[0].t, 79.0)
        self.assertLess(rest[0].t, 86.0)
        # head-only decisions until then: no gaze deviation reported before the handover, then the gaze is used
        self.assertTrue(all(math.isnan(o.dev_yaw) for o in outs if 45.0 < o.t < 74.5))
        self.assertTrue(any(math.isfinite(o.dev_yaw) for o in outs if o.t > 80.0))
        # an eyes-only glance now warns (gaze path)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertAlmostEqual(lg[0].t - 90.0, 2.08, delta=0.3)        # 40 model deg left = 57.8 true deg: 2.08 s

    def test_short_readable_stretch_during_fallback_keeps_head_only(self):
        eng = Engine()
        outs = run(eng, sunglasses([Seg(45, eyes_ok=DARK), Seg(10), Seg(10, eyes_ok=DARK)]))
        self.assertTrue(eng.rt.head_fb)
        self.assertEqual(events(outs, "MONITORING_RESTORED"), [])
        self.assertTrue(all(o.status == E.ST_MONITORING for o in outs if o.t > 33.0))

    def test_normal_driver_is_unchanged(self):
        d = calibrated_driver(segs=[Seg(30)])
        on = run(Engine(), d.frames())
        cfg = C.load()
        cfg["runtime"]["head_fallback"] = False
        off = run(Engine(cfg), d.frames())
        self.assertEqual([(e.type, e.t, e.detail) for o in on for e in o.events], [(e.type, e.t, e.detail) for o in off for e in o.events])
        self.assertEqual([e.detail for e in cal_events(on)], [""])
        eng = Engine()
        run(eng, d.frames())
        # the head calibrator stops at the normal calibration
        self.assertLess(eng.rt.hcal.face_s, 31.0)

    def test_reference_mode_keeps_the_reference_behaviour(self):
        outs = run(Engine(C.reference_mode()), sunglasses([Seg(60, eyes_ok=DARK)]))
        self.assertFalse(outs[-1].calibrated)
        self.assertEqual(outs[-1].status, E.ST_CALIBRATING)
        self.assertEqual(cal_events(outs), [])

    def test_recalibration_restarts_the_fallback(self):
        eng = Engine()
        run(eng, sunglasses([Seg(40, eyes_ok=DARK)]))
        self.assertTrue(eng.rt.head_fb)
        eng.force_recalibration(eng.t_last_in)
        self.assertFalse(eng.rt.head_fb)
        self.assertFalse(eng.rt.calibrated)
        st = sunglasses([Seg(40, eyes_ok=DARK)])
        t0 = eng.t_last_in
        outs = [eng.step(dataclasses.replace(fr, t=fr.t + t0), ctx) for fr, ctx in st]
        ce = cal_events(outs)
        self.assertEqual([e.detail for e in ce], ["head_only"])
        self.assertAlmostEqual(ce[0].t - t0, 31.0, delta=1.5)

    def test_head_centre_follows_the_resting_pose_not_the_glances(self):
        # resting head 10 deg to the right of the camera axis offset, with regular 2 s head checks to the left
        segs = []
        for _ in range(12):
            segs += [Seg(4, head_yaw=-10.0, eyes_ok=DARK), Seg(2, head_yaw=25.0, eyes_ok=DARK)]
        eng = Engine()
        outs = run(eng, sunglasses(segs))
        rest = [o.head_yaw for o in outs if o.t > 40.0 and o.calibrated and abs(o.head_yaw) < 5.0]
        self.assertGreater(len(rest), 100)
        self.assertLess(abs(float(np.median(rest))), 1.5)

    def test_short_readable_burst_during_a_head_turn_uses_the_head_fallback(self):
        # review T7: 0.6 s of readable eyes during a 35 deg head turn, then the eyes are unreadable and the driver looks at
        # the road. One readable sample must not fix the centres at the turned pose (it gave a critical alarm for the whole
        # drive); the head fallback calibrates instead.
        outs = run(Engine(), sunglasses([Seg(4.9, eyes_ok=DARK), Seg(0.6, yaw=25, head_yaw=35, eyes_ok=(True, True)),
                                         Seg(90, eyes_ok=DARK)]))
        ce = cal_events(outs)
        self.assertEqual([e.detail for e in ce], ["head_only"])
        after = [o for o in outs if o.t > ce[0].t]
        self.assertFalse(any(o.offroad for o in after))
        self.assertTrue(all(o.critical_level == 0 and o.sound == 0 for o in after))
        self.assertLess(abs(float(np.median([o.head_yaw for o in after]))), 1.0)
        for typ in ("LONG_GLANCE", "UNRESPONSIVE"):
            self.assertEqual(events(outs, typ), [], typ)

    def test_flickering_eye_flags_use_the_head_fallback(self):
        # infrared glare: one readable frame every 2 s (0.5 s of readable-eye face time each, max_sample_s), the head still;
        # 90 s give 22 s of readable-eye face time, short of startup_s
        segs = []
        for k in range(45):
            segs += [Seg(2.0 - 1 / 15, eyes_ok=DARK), Seg(1 / 15, yaw=20.0 if k == 3 else 0.0, head_yaw=20.0 if k == 3 else 0.0)]
        outs = run(Engine(), sunglasses(segs))
        ce = cal_events(outs)
        self.assertEqual([e.detail for e in ce], ["head_only"])
        self.assertAlmostEqual(ce[0].t, 30.0, delta=2.5)
        after = [o for o in outs if o.t > ce[0].t]
        self.assertFalse(any(o.offroad for o in after))
        self.assertLess(abs(float(np.median([o.head_yaw for o in after]))), 1.0)
        self.assertEqual(events(outs, "MONITORING_RESTORED"), [])
        # a later head turn still warns in head-only mode
        outs2 = run(Engine(), sunglasses(segs + [Seg(8, yaw=60, head_yaw=60.0, eyes_ok=DARK), Seg(5, eyes_ok=DARK)]))
        self.assertEqual(len(events(outs2, "LONG_GLANCE")), 1)

    def test_gaze_takes_over_at_startup_s_of_readable_eyes_after_a_dark_start(self):
        # 10 s of unreadable eyes, then readable. At 30 s of face time the gaze calibrator has only 20 s of readable-eye face
        # time, so the head fallback calibrates; the gaze centre takes over once the gaze calibrator has 30 s of readable-eye
        # face time decayed with tau_s 120 s (head_fallback_handover_s; about 34.5 s of continuous readable eyes), at about
        # 44.5 s, and MONITORING_RESTORED follows
        outs = run(Engine(), sunglasses([Seg(10, eyes_ok=DARK), Seg(70)]))
        self.assertEqual([e.detail for e in cal_events(outs)], ["head_only"])
        rest = [e for e in events(outs, "MONITORING_RESTORED") if e.t > 30.0]
        self.assertEqual(len(rest), 1)
        self.assertGreater(rest[0].t, 44.0)
        self.assertLess(rest[0].t, 49.0)          # the restore follows the hand-over after the limited-mode hold
        self.assertTrue(any(math.isfinite(o.dev_yaw) for o in outs if o.t > 45.0))


class Monitoring(unittest.TestCase):
    def test_limited_starts_on_gaze_skipped_frames_once_the_hold_is_stale(self):
        # the vision board stops running the gaze model (bit 10 clear, bit 1 clear on every face frame)
        eng = Engine()
        run(eng, calibrated_driver(segs=[Seg(2)]).frames())
        t0 = eng.t_last_in
        outs = []
        for fr, ctx in Driver(segs=[Seg(5.0)]).frames():
            fr = dataclasses.replace(fr, t=fr.t + t0, flags=(fr.flags & ~F_GAZE) & ~F_GAZE_RAN, gaze=(math.nan,) * 3)
            outs.append(eng.step(fr, ctx))
        ml = events(outs, "MONITORING_LIMITED")
        self.assertEqual(len(ml), 1)
        self.assertAlmostEqual(ml[0].t - t0, 2.25, delta=0.2)     # head-only from 0.25 s (hold expired), degraded after 2 s


class HistogramEdge(unittest.TestCase):
    def test_sample_rounding_onto_the_far_edge_is_outside(self):
        cfg = C.load()["calibration"]
        h = _Hist(cfg, cfg["tau_s"], G.FWD)
        # a direction 60 deg away whose x + 60 rounds to exactly 120.0
        x = math.nextafter(60.0, 0.0)
        self.assertEqual(int((x + 60.0) / 1.0), 120)
        self.assertIsNone(h._bin(x, 0.0))
        self.assertEqual(h._bin(59.5, -59.5), (119, 0))
        g = G.offset_dir(G.FWD, 60.0, 0.0)
        h.add(0.0, g, 1.0)          # must not raise


if __name__ == "__main__":
    unittest.main()
