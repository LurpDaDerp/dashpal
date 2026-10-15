"""Looking down vs eyes closed, readiness of the initial calibration, and the calibration edge cases
(docs/DESIGN.md §2 and §5).  Every stream here is also replayed through the C engine by
tests/test_c_core_parity.py (parity_streams.edge_streams)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parity_streams as ps  # noqa: E402
from scenarios import Driver, events, run  # noqa: E402

CLOSURE = ("MICROSLEEP", "SLEEP")


def audible(outs, t0=-1e9):
    return sorted({e.type.value for e in events(outs, audible=True) if e.t >= t0})


def ready_t(outs):
    return next((o.t for o in outs if o.ready), math.nan)


class TestLookDown(unittest.TestCase):
    """A downward look lowers the lids (the upper lid follows the eye): it must never read as a
    closure, and a long one is a distraction.  The gaze network under-reads vertical gaze (gain 0.3)."""

    def check(self, kind, fps, want, forbid=CLOSURE, prob=False):
        s = ps.build_gaze_down(kind, fps, prob=prob)
        core, outs = run(s.frames, s.cfg)
        got = audible(outs, 80.0)
        for name in want:
            self.assertIn(name, got, (kind, fps, prob, got))
        for name in forbid:
            self.assertNotIn(name, [e.type.value for e in events(outs) if e.t >= 80.0], (kind, fps, prob))
        return outs

    def test_short_downward_looks_are_silent(self):
        for fps in (8.0, 15.0, 20.0):
            for kind in ("lizard_glance", "cluster", "deep_cluster"):
                for prob in (False, True):
                    outs = self.check(kind, fps, [], prob=prob)
                    self.assertEqual(audible(outs, 80.0), [], (kind, fps, prob))

    def test_long_downward_looks_are_distraction(self):
        for fps in (8.0, 15.0, 20.0):
            for prob in (False, True):
                self.check("lizard_text", fps, ["LONG_GLANCE"], prob=prob)
                self.check("owl_text", fps, ["LONG_GLANCE"], prob=prob)
                self.check("texting", fps, ["PHONE_PATTERN"], prob=prob)

    def test_closures_are_still_detected(self):
        for fps in (8.0, 15.0, 20.0):
            for prob in (False, True):
                self.check("microsleep", fps, ["MICROSLEEP"], forbid=(), prob=prob)
                self.check("nod_off", fps, ["MICROSLEEP"], forbid=(), prob=prob)

    def test_head_down_closure(self):
        # lids and head going down together: with an eye-closure probability a closure; from the
        # landmarks alone the RAISED lower lid (closing lids) vetoes the head's look-down evidence
        for fps in (8.0, 15.0, 20.0):
            for prob in (True, False):
                self.check("head_down_closure", fps, ["MICROSLEEP", "SLEEP"], forbid=(), prob=prob)

    def test_probability_glitch_on_open_eyes_is_ignored(self):
        d = Driver(fps=15, seed=5)
        d.closed_p = lambda openness, ip: 0.99           # a broken model: "closed" all the time
        d.road(140)
        core, outs = run(d.frames)
        self.assertEqual([e for e in events(outs) if e.type.value in CLOSURE], [])


class TestReadiness(unittest.TestCase):
    def test_ready_within_a_minute_and_once(self):
        for build in (ps.build_calib_glances, ps.build_calib_phone_start, ps.build_calib_side_start, ps.build_occlusion,
                      ps.build_glare, ps.build_offaxis):
            s = build()
            core, outs = run(s.frames, s.cfg)
            t = ready_t(outs)
            self.assertLessEqual(t, 60.0, build.__name__)
            self.assertEqual(len(events(outs, "CALIBRATED")), 1, build.__name__)

    def test_typical_ready_near_30_s(self):
        for fps in (8.0, 15.0, 20.0):
            d = Driver(fps=fps, seed=7)
            d.road(70)
            core, outs = run(d.frames)
            self.assertLess(ready_t(outs), 35.0, fps)

    def test_nothing_but_closures_sound_before_ready(self):
        d = Driver(fps=15, seed=8)
        d.road(8)
        d.glance(30, -25, 6.0)           # a long infotainment glance before the calibration: silent
        d.road(4)
        d.closure(1.5)                   # a microsleep after the eye baseline exists: sounds
        d.road(10)
        core, outs = run(d.frames)
        early = {e.type.value for o in outs if not o.ready for e in o.events if e.audible}
        self.assertEqual(early - {"MICROSLEEP", "FATIGUE_DROWSY"}, set())
        self.assertIn("MICROSLEEP", early)

    def test_no_closure_alert_before_the_eye_baseline(self):
        d = Driver(fps=15, seed=9)
        d.road(3)
        d.closure(2.0)                   # 3 s after the face appeared: no open-eye baseline yet
        d.road(5)
        core, outs = run(d.frames)
        self.assertEqual(events(outs, "MICROSLEEP"), [])

    def test_calibrated_again_only_for_a_new_epoch(self):
        s = ps.build_stop(11, new_driver=True)            # a driver change: ready again for the new driver
        core, outs = run(s.frames, s.cfg)
        self.assertEqual(len(events(outs, "DRIVER_CHANGE")), 1)
        d = Driver(fps=15, seed=10)
        d.road(70)
        core, outs = run(d.frames)
        self.assertTrue(outs[-1].ready)
        core.force_recalibration(d.t)                       # a manual recalibration resets readiness ...
        n0 = len(d.frames)
        d.road(70)
        outs = [core.step(x) for x in d.frames[n0:]]
        self.assertFalse(outs[0].ready)
        self.assertEqual(len(events(outs, "CALIBRATED")), 1)   # ... and the next pass is ready (and beeps) again
        self.assertTrue(outs[-1].ready)


class TestGuaranteedReadiness(unittest.TestCase):
    """Detection begins within 60 s of the face appearing in every drive: on a tentative centre with
    conservative detection when no confident mode exists yet, easing off as the centre is confirmed."""

    def test_looking_around_the_first_minute(self):
        for fps in (8.0, 15.0, 20.0):
            s = ps.build_look_around_start(fps)
            core, outs = run(s.frames, s.cfg)
            t = ready_t(outs)
            self.assertLessEqual(t, 60.0, fps)
            self.assertEqual(len(events(outs, "CALIBRATED")), 1, fps)
            # no alert storm at the readiness transition, nor while the calibration settles
            self.assertEqual([e.type.value for e in events(outs, audible=True) if e.t < 165.0], [], fps)
            # real distractions afterwards are detected
            lg = [e for e in events(outs, "LONG_GLANCE", audible=True) if e.t > 165.0]
            self.assertEqual(len(lg), 2, fps)
            self.assertLess(math.hypot(outs[-1].centre_yaw - 8.0, outs[-1].centre_pitch + 6.0), 2.0, fps)
            self.assertFalse(core.calibration.state.tentative, fps)
            self.assertEqual(outs[-1].fatigue_level, "ALERT", fps)

    def test_long_stare_while_tentative_is_detected(self):
        s = ps.build_look_around_start(15.0, stare_s=12.0)
        core, outs = run(s.frames, s.cfg)
        tentative = [o.t for o in outs if o.ready and not o.calibrated or (o.ready and o.t < 100.0)]
        self.assertTrue(tentative)
        lg = [e for e in events(outs, "LONG_GLANCE", audible=True) if 92.0 <= e.t <= 104.0]
        self.assertEqual(len(lg), 1)                 # the conservative (3x 3.5 s) budget still catches a 12-s stare

    def test_eyes_never_readable(self):
        s = ps.build_eyes_unreadable()
        core, outs = run(s.frames, s.cfg)
        self.assertLessEqual(ready_t(outs), 60.0)
        self.assertEqual(events(outs, "CALIBRATED")[0].detail, "head")
        self.assertEqual([e.type.value for e in events(outs, audible=True) if e.t < 120.0], [])
        self.assertTrue([e for e in events(outs, "LONG_GLANCE", audible=True) if e.t > 120.0])

    def test_phone_most_of_the_first_minute(self):
        for fps in (15.0, 20.0):
            s = ps.build_phone_first_minute(fps)
            core, outs = run(s.frames, s.cfg)
            self.assertLessEqual(ready_t(outs), 60.0, fps)
            cal = events(outs, "CALIBRATED")[0]
            self.assertLess(math.hypot(cal.extra["yaw"] - 8.0, cal.extra["pitch"] + 6.0), 4.0, fps)   # not the phone
            self.assertEqual([e.type.value for e in events(outs, audible=True) if e.t < 145.0], [], fps)
            self.assertTrue([e for e in events(outs, "LONG_GLANCE", audible=True) if e.t > 145.0], fps)


class TestCalibrationEdges(unittest.TestCase):
    def centre_err(self, outs, want):
        o = outs[-1]
        return math.hypot(o.centre_yaw - want[0], o.centre_pitch - want[1])

    def test_glances_during_calibration(self):
        core, outs = run(ps.build_calib_glances().frames)
        self.assertLess(self.centre_err(outs, (8.0, -6.0)), 2.0)
        self.assertEqual(audible(outs), [])

    def test_distracted_from_the_start_is_not_learned_as_the_road(self):
        core, outs = run(ps.build_calib_phone_start().frames)
        cal = events(outs, "CALIBRATED")[0]
        self.assertLess(math.hypot(cal.extra["yaw"] - 8.0, cal.extra["pitch"] + 6.0), 3.0)   # the road, not the phone
        self.assertLess(self.centre_err(outs, (8.0, -6.0)), 2.0)

    def test_long_side_look_at_the_start_is_corrected(self):
        core, outs = run(ps.build_calib_side_start().frames)
        self.assertLess(self.centre_err(outs, (8.0, -6.0)), 2.0)
        late = [e for e in events(outs, "LONG_GLANCE", audible=True) if e.t > 70.0]
        self.assertEqual(late, [])

    def test_off_axis_mount(self):
        core, outs = run(ps.build_offaxis().frames)
        self.assertLessEqual(ready_t(outs), 60.0)
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)

    def test_glare_and_occlusion(self):
        for build in (ps.build_glare, ps.build_occlusion):
            core, outs = run(build().frames)
            self.assertEqual(audible(outs), [], build.__name__)
            self.assertLess(self.centre_err(outs, (8.0, -6.0)), 2.0, build.__name__)

    def test_face_lost_and_regained(self):
        core, outs = run(ps.build_face_regained().frames)
        self.assertEqual(events(outs, "DRIVER_CHANGE"), [])
        self.assertEqual(len(events(outs, "CALIBRATED")), 1)
        # both losses at a known 60 km/h: the 20-s one during calibration (no road centre is needed) and the 12-s one
        self.assertEqual(len(events(outs, "FACE_LOST", audible=True)), 2)

    def test_passenger_face(self):
        core, outs = run(ps.build_passenger().frames)
        self.assertTrue(any(o.other_face for o in outs))
        self.assertEqual(events(outs, "LONG_GLANCE"), [])            # the passenger's phone look is not the driver's
        self.assertEqual(events(outs, "DRIVER_CHANGE"), [])
        self.assertEqual(len(events(outs, "FACE_LOST")), 1)          # the driver was out of view for 8 s

    def test_passenger_first_then_driver(self):
        core, outs = run(ps.build_passenger_first().frames)
        self.assertEqual(len(events(outs, "DRIVER_CHANGE")), 1)
        self.assertLess(self.centre_err(outs, (8.0, -6.0)), 2.0)
        self.assertTrue(outs[-1].ready)

    def test_lighting_changes(self):
        core, outs = run(ps.build_lighting().frames)
        self.assertEqual([e for e in events(outs) if e.type.value in CLOSURE], [])
        self.assertEqual(audible(outs), [])

    def test_mirrored_camera(self):
        s = ps.build_mirrored()
        core, outs = run(s.frames, s.cfg)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertGreater(lg[0].t, 80.0 + 5 * 7.5)

    def test_frame_rate_changes_jitter_and_drops(self):
        core, outs = run(ps.build_fps_change().frames)
        self.assertEqual(len(events(outs, "MICROSLEEP")), 1)       # at 5 fps
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)      # at 20 fps with jitter
        self.assertEqual(events(outs, "CAMERA_BUMP"), [])

    def test_long_stop_on_the_phone_never_moves_the_centre(self):
        core, outs = run(ps.build_stationary_phone().frames)
        self.assertLess(self.centre_err(outs, (8.0, -6.0)), 2.0)
        self.assertEqual([e for e in events(outs, "RECENTRED") if e.detail in ("relock", "drift") and e.extra.get("dpitch", 0) < -5], [])

    def test_drowsy_from_the_start(self):
        core, outs = run(ps.build_drowsy_start().frames)
        lv = {o.fatigue_level for o in outs if o.t > 700.0}
        self.assertTrue(lv & {"DROWSY", "SEVERE"}, lv)              # not learned as "normal"


if __name__ == "__main__":
    unittest.main()
