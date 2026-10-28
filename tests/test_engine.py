"""Rule-edge tests of dms-core (spec "Validation plan" stage 1: "Unit-test every rule edge: a
3.49 s vs 3.51 s glance, a 1.5 s mirror grace, blink hold-through, the looking-down gate")."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parity_streams as ps  # noqa: E402
from scenarios import Driver, events, run  # noqa: E402

from dms.alerts import SOUND_CHIME, SOUND_CRITICAL, SOUND_NO_FACE, SOUND_NONE, SOUND_WARNING  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.context import VehicleContext  # noqa: E402
from dms.engine import DmsCore  # noqa: E402


def names(evs):
    return [e.type.value for e in evs]


def reanchors(outs):
    """RECENTRED events of re-anchoring (not the confirmation of an early Stage-1 pass)."""
    return [e for e in events(outs, "RECENTRED") if e.detail != "confirm"]


class TestCalibration(unittest.TestCase):
    def test_stage1_ready_early_then_confirmed(self):
        core, outs = run(ps.build_stage1_mode().frames)
        cal = events(outs, "CALIBRATED")
        self.assertEqual(len(cal), 1)                     # detection ready once ...
        self.assertGreaterEqual(cal[0].t, 20.0)           # ... after min_collect_s of a stable, confident mode ...
        self.assertLess(cal[0].t, 35.0)                   # ... well inside the 60-s requirement
        conf = [e for e in events(outs, "RECENTRED") if e.detail == "confirm"]
        self.assertEqual(len(conf), 1)                    # the full Stage 1 at collect_s refines it
        self.assertGreaterEqual(conf[0].t, 60.0)
        s = core.calibration.state
        self.assertLess(math.hypot(s.yaw - 14.0, s.pitch + 8.0), 2.0)
        self.assertTrue(8.0 <= s.radius <= 15.0)

    def test_without_pupils_the_eye_weight_changes_nothing(self):
        """No pupils read (iris NaN): eyes_weight 2 and 1 (the default) give the same events and centre."""
        for build in (ps.build_stage1_mode, ps.build_calib_phone_start, ps.build_posture_shift):
            frames = build().frames
            _, a = run(frames, ps.eyes_on_cfg())
            _, b = run(frames)
            self.assertEqual([(e.type, e.t, e.detail) for o in a for e in o.events],
                             [(e.type, e.t, e.detail) for o in b for e in o.events], build.__name__)
            self.assertEqual((a[-1].centre_yaw, a[-1].centre_pitch), (b[-1].centre_yaw, b[-1].centre_pitch), build.__name__)

    def test_every_pupil_centred_changes_nothing(self):
        """Every sample eyes-centred (each counts double): the mode, the phone guard's choice and the events are those of
        no pupils at all."""
        s = ps.build_eyes_all_centred()
        _, a = run(s.frames, s.cfg)
        _, b = run(ps.build_calib_phone_start().frames)
        self.assertEqual([(e.type, e.t, e.detail) for o in a for e in o.events],
                         [(e.type, e.t, e.detail) for o in b for e in o.events])
        self.assertEqual((a[-1].centre_yaw, a[-1].centre_pitch), (b[-1].centre_yaw, b[-1].centre_pitch))

    def test_the_road_wins_over_a_screen_watched_with_the_eyes(self):
        """65 % of the time on a screen beside the road with the eyes alone: the plain gaze mode is the screen; the
        eye-centred road mode keeps the road (the eyes are centred only there)."""
        road = (8.0, -6.0)                                                 # the Driver's road centre (camera frame)
        core, _ = run(ps.build_eyes_screen().frames, ps.eyes_on_cfg())
        s = core.calibration.state
        self.assertLess(math.hypot(s.yaw - road[0], s.pitch - road[1]), 2.5)
        core, _ = run(ps.build_eyes_screen().frames)                       # the default: eyes_weight 1, off
        s = core.calibration.state
        self.assertGreater(math.hypot(s.yaw - road[0], s.pitch - road[1]), 8.0)

    def test_eyes_override_holds_the_early_pass(self):
        """70 % on a screen 9 deg beside the road, with the eyes alone: both clusters lie within the confidence radius, so
        the plain mode on the screen passes early.  With the eye cue the eyes-only mode (the road) overrides the weighted
        one and the early pass waits: ready at the deadline, on the road."""
        road = (8.0, -6.0)
        frames = ps.build_eyes_screen(screen_s=7.0, road_s=3.0, target=(9.0, -3.0)).frames
        _, outs = run(frames, ps.eyes_on_cfg())
        cal = events(outs, "CALIBRATED")
        self.assertEqual(len(cal), 1)
        self.assertGreaterEqual(cal[0].t, DmsConfig().calibration.ready_deadline_s)
        self.assertLess(math.hypot(cal[0].extra["yaw"] - road[0], cal[0].extra["pitch"] - road[1]), 2.5)
        _, outs = run(frames)
        cal = events(outs, "CALIBRATED")
        self.assertLess(cal[0].t, 35.0)
        self.assertGreater(math.hypot(cal[0].extra["yaw"] - road[0], cal[0].extra["pitch"] - road[1]), 8.0)

    def test_provisional_centre_after_15_s_and_widened_zones(self):
        core, outs = run(ps.build_provisional().frames)
        self.assertEqual(outs[-1].calib_status, "PROVISIONAL")
        self.assertEqual(outs[-1].calib_source, "running")
        self.assertFalse(outs[-1].calibrated)

    def test_no_learning_below_20_kmh(self):
        core, outs = run(ps.build_no_learning_below_20_kmh().frames)
        self.assertEqual(events(outs, "CALIBRATED"), [])
        self.assertEqual(outs[-1].calib_status, "NONE")

    def test_low_confidence_after_three_minutes_of_scatter(self):
        core, outs = run(ps.build_low_confidence().frames)
        self.assertEqual(len(events(outs, "CALIBRATION_LOW_CONFIDENCE")), 1)

    def test_ema_drift_is_capped_then_reanchored(self):
        core, outs = run(ps.build_ema_drift().frames)    # the driver's forward gaze shifts 5 deg for good at t = 75 s
        conf = next(e for e in events(outs, "RECENTRED") if e.detail == "confirm")
        s0 = [o for o in outs if o.t >= conf.t][0]       # the centre after the full Stage 1 confirmed the early pass
        rec = reanchors(outs)
        self.assertIn(len(rec), (1, 2))                                  # the re-anchor (+ its one refinement)
        self.assertEqual({e.detail for e in rec}, {"drift"})
        before = [o for o in outs if o.t < rec[0].t][-1]
        moved = math.hypot(before.centre_yaw - s0.centre_yaw, before.centre_pitch - s0.centre_pitch)
        self.assertLessEqual(moved, 0.5 * (rec[0].t - 75.0) / 60 + 0.3)   # the EMA: 0.5 deg per minute
        self.assertLess(rec[0].t - 75.0, 90.0)                            # re-anchored within 1.5 min
        self.assertLess(abs(outs[-1].centre_yaw - 13.0), 1.0)             # on the new forward gaze (8 + 5)
        self.assertTrue(outs[-1].calibrated)

    def test_posture_change_reanchors_on_the_new_posture(self):
        for fps, within in ((10.0, 90.0), (1.0, 120.0)):
            core, outs = run(ps.build_posture_shift(fps=fps).frames)   # seat moved at t = 180 s, gaze read (+3, -2)
            p = events(outs, "POSTURE_CHANGE")
            self.assertEqual(len(p), 1, fps)
            self.assertLess(p[0].t - 180.0, 30.0)
            rec = reanchors(outs)
            self.assertEqual(rec[0].detail, "posture", fps)
            self.assertLess(rec[0].t - 180.0, within, fps)
            self.assertLess(math.hypot(outs[-1].centre_yaw - 11.0, outs[-1].centre_pitch + 8.0), 1.5, fps)
            self.assertEqual(events(outs, audible=True), [], fps)

    def test_posture_change_learns_only_at_speed(self):
        """The same seat move at a known stop counts only once it has held posture_persist_s after the car drives
        on (the stop resets the change's clock); at 60 km/h or with no speed it counts as usual."""
        persist = DmsConfig().calibration.posture_persist_s
        for speed in (0.0, 60.0, math.nan):
            with self.subTest(speed=speed):
                _, outs = run(ps.build_posture_shift_at_stop(speed).frames)
                p = events(outs, "POSTURE_CHANGE")
                self.assertEqual(len(p), 1)
                if speed == 0.0:
                    self.assertGreaterEqual(p[0].t, 211.0 + persist)
                    self.assertLess(p[0].t, 211.0 + persist + 3.0)
                else:
                    self.assertAlmostEqual(p[0].t, 196.3, delta=0.5)

    def test_baselines_learn_only_while_moving_with_a_known_speed(self):
        """120 s of half-closed eyes after calibrating at 60 km/h: at a known 0 or 15 km/h the eye baselines take no
        sample (the ring and the open-eye EAR stay); at 60 km/h or with no speed the open-eye EAR follows them."""
        for speed in (0.0, 15.0, 60.0, math.nan):
            with self.subTest(speed=speed):
                s = ps.build_squint_at_speed(speed)
                core = DmsCore(s.cfg)
                hold_t0 = 75.0
                ring0 = ear10 = None
                for x in s.frames:
                    if ring0 is None and x.t >= hold_t0 - 1e-9:
                        ring0 = list(core.calibration.ear_ring)
                        ear0 = core.calibration.state.ear_open
                    if ear10 is None and x.t >= hold_t0 + 10.0 - 1e-9:
                        ear10 = core.calibration.state.ear_open
                    core.step(x)
                ear = core.calibration.state.ear_open
                self.assertTrue(math.isfinite(ear0))
                if speed in (0.0, 15.0):
                    self.assertEqual(core.calibration.ear_ring, ring0)
                    self.assertAlmostEqual(ear, ear10, delta=1e-9)
                else:
                    self.assertLess(ear, 0.95 * ear0)

    def test_baselines_get_a_first_estimate_at_any_speed(self):
        """A parked driver who never drives (a known 0) gets an open-eye EAR within 15 s: the first estimate is taken
        at any speed, so the eye-closure rules work from a parked start."""
        d = Driver(fps=10, speed=0.0, seed=3, noise=0.0, blinks=False)
        d.road(15.0)
        core, _ = run(d.frames)
        self.assertTrue(math.isfinite(core.calibration.state.ear_open))

    def test_large_posture_change_reopens_stage1(self):
        core, outs = run(ps.build_posture_large().frames)   # the forward gaze read moves 12 deg (> the road radius)
        rec = reanchors(outs)
        self.assertEqual(rec[0].detail, "posture_large")
        after = [o for o in outs if o.t > rec[0].t]
        self.assertEqual(after[0].calib_status, "PROVISIONAL")
        self.assertEqual([e for e in events(outs, "CALIBRATED") if e.t > rec[0].t], [])      # ready once: no beep again
        self.assertEqual(len([e for e in events(outs, "RECENTRED") if e.t > rec[0].t and e.detail == "stage1"]), 1)
        self.assertLess(abs(outs[-1].centre_yaw - 20.0), 1.5)
        self.assertTrue(outs[-1].calibrated)

    def test_glances_inside_the_road_do_not_move_the_centre(self):
        core, outs = run(ps.build_posture_not_drift().frames)   # 2-s looks 7 deg right / 3 deg down every 8 s
        self.assertEqual(reanchors(outs), [])
        self.assertEqual(events(outs, "POSTURE_CHANGE"), [])
        self.assertLess(abs(outs[-1].centre_yaw - 8.0), 1.0)

    def test_camera_bump_is_relocked_without_false_alerts(self):
        # the camera turns 10 deg at t = 120 s: the face jumps in the image, the head pose and size stay,
        # the gaze read follows 100 % / 40 % of the rotation (yaw) or 100 % (pitch)
        for gain, pitch, want in ((1.0, False, (18.0, -6.0)), (0.4, False, (12.0, -6.0)), (1.0, True, (8.0, 2.0))):
            s = ps.build_camera_bump(bump=8.0 if pitch else 10.0, gaze_gain=gain, pitch=pitch)
            core, outs = run(s.frames, s.cfg)
            b = events(outs, "CAMERA_BUMP")
            self.assertEqual(len(b), 1, (gain, pitch))
            self.assertLess(b[0].t - 120.0, 10.0)                       # detected within seconds
            rel = [e for e in events(outs, "RECENTRED") if e.detail == "bump"]
            if gain == 1.0:
                self.assertEqual(len(rel), 1)
                self.assertLess(rel[0].t - 120.0, 40.0)                # re-locked within ~30 s
            self.assertLess(math.hypot(outs[-1].centre_yaw - want[0], outs[-1].centre_pitch - want[1]), 1.5, (gain, pitch))
            self.assertEqual(events(outs, audible=True), [], (gain, pitch))
            self.assertEqual(len(events(outs, "CALIBRATED")), 1)       # ready once: a bump is no new calibration

    def test_head_turn_is_not_a_bump(self):
        core, outs = run(ps.build_head_turn_not_bump().frames)     # a 25-s look out of the side window
        self.assertEqual(events(outs, "CAMERA_BUMP"), [])

    def test_driver_change_at_a_stop(self):
        core, outs = run(ps.build_stop(11, new_driver=True).frames)   # a different face shape and seat
        ch = events(outs, "DRIVER_CHANGE")
        self.assertEqual(len(ch), 1)
        self.assertEqual(outs[-1].calib_status, "NONE")

    def test_same_driver_after_a_stop_is_kept(self):
        core, outs = run(ps.build_stop(12, new_driver=False).frames)
        self.assertEqual(events(outs, "DRIVER_CHANGE"), [])
        self.assertTrue(outs[-1].calibrated)


def aim_driver(place: float, limit: int = 0, speed: float = 60.0, seed: int = 41) -> Driver:
    d = Driver(fps=10, speed=speed, seed=seed)
    d.aim = (place, limit)
    return d


class TestAimWatch(unittest.TestCase):
    """The aim watch (dms/aim_watch.py): the camera's placement while the driver faces the road, and the face out of
    view at speed, raise CAMERA_AIM (aim_state 2) after watch_raise_s of bad seconds; watch_clear_s good ones clear it."""

    def test_a_bad_view_flags_the_camera_once(self):
        _, outs = run(aim_driver(0.30, limit=0).road(200).frames)
        ev = events(outs, "CAMERA_AIM")
        self.assertEqual(len(ev), 1)
        self.assertTrue(119.0 <= ev[0].t <= 125.0, ev[0].t)
        self.assertEqual((int(ev[0].tier), ev[0].audible, ev[0].detail), (1, True, "frame"))
        self.assertTrue(next(o for o in outs if o.t == ev[0].t).chime)
        self.assertEqual(outs[-1].aim_state, 2)
        self.assertEqual([o.aim_state for o in outs if o.t < ev[0].t - 0.05][-1], 0)

    def test_the_limiting_part_is_the_detail(self):
        for limit, name in ((1, "size"), (2, "angle"), (3, "roll")):
            _, outs = run(aim_driver(0.30, limit=limit).road(130).frames)
            self.assertEqual([e.detail for e in events(outs, "CAMERA_AIM")], [name], name)

    def test_a_middling_view_never_flags(self):
        """0.55: an acceptable off-axis mount - neither bad nor good."""
        _, outs = run(aim_driver(0.55).road(300).frames)
        self.assertEqual(events(outs, "CAMERA_AIM"), [])
        self.assertEqual(outs[-1].aim_state, 0)

    def test_a_good_view_clears_the_flag(self):
        d = aim_driver(0.30).road(130)
        d.aim = (0.70, 0)
        _, outs = run(d.road(260).frames)
        self.assertEqual(len(events(outs, "CAMERA_AIM")), 1)
        cleared = next(o.t for o in outs if o.aim_state == 1)
        self.assertTrue(245.0 <= cleared <= 256.0, cleared)
        self.assertEqual(outs[-1].aim_state, 1)

    def test_head_away_and_lost_frames_count_nothing(self):
        """A head turned past watch_head_deg from the resting pose, and a lost face with no known speed, neither fill
        nor drain the bad seconds."""
        for share, want in ((1.0, 0.0), (0.2, 3.0)):   # a 45-deg look with the head turned 45 deg, or only 9 deg
            d = aim_driver(0.55).road(80)               # neutral frames: calibrated, the resting head pose known
            d.aim = (0.30, 0)
            d.glance(45, 0, 3.0, head_share=share)
            core, outs = run(d.frames)
            self.assertAlmostEqual(core.aim_watch.bad_s, want, delta=0.15, msg=share)
        d = aim_driver(0.30, speed=math.nan).road(10)
        d.lost(200)
        core, outs = run(d.frames)
        self.assertEqual(events(outs, "CAMERA_AIM"), [])
        self.assertAlmostEqual(core.aim_watch.bad_s, 10.0, delta=0.6)

    def test_no_face_at_speed_flags_the_camera(self):
        """The face out of view at speed (a camera aimed away) counts as bad: CAMERA_AIM with detail no_face, audible
        although the face is out of view."""
        d = aim_driver(0.95, speed=40.0).road(20)
        d.lost(160)
        _, outs = run(d.frames)
        ev = events(outs, "CAMERA_AIM")
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0].detail, ev[0].audible), ("no_face", True))
        self.assertTrue(140.0 <= ev[0].t <= 150.0, ev[0].t)

    def test_an_old_recording_is_never_flagged(self):
        """A recording without the placement columns (NaN on every frame): absences at speed add nothing, so the watch
        never raises, however many there are (the stream's events are the old engine's)."""
        s = ps.build_aim_watch_old()
        core, outs = run(s.frames, s.cfg)
        self.assertGreaterEqual(len([e for e in events(outs, "FACE_LOST") if e.audible]), 6)   # the absences were at speed
        self.assertEqual(events(outs, "CAMERA_AIM"), [])
        self.assertEqual({o.aim_state for o in outs}, {0})
        self.assertEqual((core.aim_watch.bad_s, core.aim_watch.good_s), (0.0, 0.0))

    def test_a_camera_aimed_away_from_the_start_is_flagged(self):
        """The face never seen at speed, the placement measured (aim_limit -1): CAMERA_AIM, detail no_face."""
        s = ps.build_aim_away_from_start()
        _, outs = run(s.frames, s.cfg)
        ev = events(outs, "CAMERA_AIM")
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0].detail, ev[0].audible), ("no_face", True))
        self.assertTrue(155.0 <= ev[0].t <= 175.0, ev[0].t)

    def test_it_sounds_before_ready_and_in_the_warm_up(self):
        cfg = DmsConfig()
        cfg.aim.watch_raise_s = 8.0
        _, outs = run(aim_driver(0.30).road(15).frames, cfg)
        ev = events(outs, "CAMERA_AIM")
        self.assertEqual(len(ev), 1)
        o = next(o for o in outs if o.t == ev[0].t)
        self.assertFalse(o.ready)
        self.assertTrue(o.warmup)
        self.assertTrue(ev[0].audible)

    def test_recalibration_restarts_it_and_a_quick_second_raise_is_silent(self):
        """force_recalibration resets the watch (state 0, no bad seconds); raised again within alerts.advisory_repeat_s
        of the first, CAMERA_AIM is logged without sound."""
        cfg = DmsConfig()
        cfg.aim.watch_raise_s = 20.0
        frames = aim_driver(0.30).road(80).frames
        core = DmsCore(cfg)
        outs = []
        for x in frames:
            if abs(x.t - 40.0) < 1e-6:
                core.force_recalibration(x.t)
                self.assertEqual((core.aim_watch.state, core.aim_watch.bad_s), (0, 0.0))
            outs.append(core.step(x))
        ev = events(outs, "CAMERA_AIM")
        self.assertEqual(len(ev), 2)
        self.assertEqual([e.audible for e in ev], [True, False])


class TestDistraction(unittest.TestCase):
    def _glance(self, yaw, pitch, seconds, speed=60.0, head_share=0.5, cfg=None, **kw):
        s = ps.build_glance(yaw, pitch, seconds, speed=speed, head_share=head_share, cfg=cfg, **kw)
        core, outs = run(s.frames, s.cfg)
        return [e for e in events(outs, "LONG_GLANCE")], outs

    def test_highway_budget_edges(self):
        """3.5 s at >= 50 km/h (EU ADDW's limit)."""
        self.assertEqual(self._glance(30, -25, 3.49)[0], [])
        hit, outs = self._glance(30, -25, 3.51)
        self.assertEqual(len(hit), 1)
        self.assertTrue(hit[0].audible)
        self.assertEqual(hit[0].detail, "CENTRE_STACK")
        self.assertEqual(max(o.buffer_max_s for o in outs), 3.5)

    def test_mirror_grace(self):
        self.assertEqual(self._glance(-45, 0, 4.99)[0], [])          # 1.5 s grace + 3.5 s
        self.assertEqual(len(self._glance(-45, 0, 5.01)[0]), 1)

    def test_lap_drains_faster(self):
        self.assertEqual(self._glance(0, -40, 2.79)[0], [])          # 3.5 / 1.25
        self.assertEqual(len(self._glance(0, -40, 2.81)[0]), 1)

    def test_far_lateral_and_shoulder_check(self):
        cfg = ps.shoulder_cfg()      # an instantaneous synthetic turn is not a shoulder check here
        self.assertEqual(self._glance(-75, 0, 2.79, head_share=0.8, cfg=cfg)[0], [])     # 3.5 / 1.25
        self.assertEqual(len(self._glance(-75, 0, 2.81, head_share=0.8, cfg=cfg)[0]), 1)
        # a fast head turn into the far zone is a shoulder check: 1.5 s of grace first
        s = ps.build_shoulder_check()                           # 0.1 s head swing at > 100 deg/s, 3.4 s far lateral
        core, outs = run(s.frames)
        self.assertEqual(events(outs, "LONG_GLANCE"), [])
        core, outs = run(s.frames, ps.shoulder_cfg())          # the same look without the shoulder-check grace
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)

    def test_city_budget(self):
        self.assertEqual(self._glance(30, -25, 5.99, speed=35.0)[0], [])
        self.assertEqual(len(self._glance(30, -25, 6.01, speed=35.0)[0]), 1)

    def test_logging_only_below_the_alert_speed(self):
        hit, _ = self._glance(30, -25, 7.0, speed=12.0)        # below alert_off_kmh (15) for > 2 s
        self.assertEqual(len(hit), 1)
        self.assertFalse(hit[0].audible)

    def test_sensitivity_low_is_capped(self):
        cfg = ps.low_sensitivity_cfg()
        self.assertEqual(self._glance(30, -25, 3.99, cfg=cfg)[0], [])
        self.assertEqual(len(self._glance(30, -25, 4.01, cfg=cfg)[0]), 1)      # 3.5 x 1.15 = 4.025, capped at 4.0

    def test_blink_hold_through(self):
        # a 0.3-s blink inside a glance does not end it; a blink on the road does not start one
        core, outs = run(ps.build_blink_hold_through().frames)
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)       # 1.8 + 0.3 + 1.6 = 3.7 s
        self.assertEqual(len(events(outs, "GLANCE")), 1)

    def test_short_return_does_not_end_the_glance(self):
        core, outs = run(ps.build_short_return().frames)      # 50 ms on the road: an artefact
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)

    def test_rearm_after_half_refill(self):
        core, outs = run(ps.build_rearm().frames)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 2)
        self.assertTrue(lg[0].audible)
        self.assertFalse(lg[1].audible)                      # ~9 s after the first one that sounded: logged, quiet

    def test_realert_needs_15_s(self):
        """A LONG_GLANCE within distraction.realert_min_s (15 s) of the last one that sounded is logged without
        sound; later it sounds again."""
        for road_s, audible in ((10.0, False), (12.0, True)):
            core, outs = run(ps.build_realert(road_s).frames)
            lg = events(outs, "LONG_GLANCE")
            self.assertEqual(len(lg), 2, road_s)
            self.assertTrue(lg[0].audible)
            self.assertAlmostEqual(lg[1].t - lg[0].t, road_s + 4.0, delta=0.05)
            self.assertEqual(lg[1].audible, audible, road_s)
            during = [o.sound for o in outs if lg[1].t <= o.t < lg[1].t + 0.3]
            self.assertEqual(set(during), {SOUND_WARNING} if audible else {SOUND_NONE}, road_s)

    def test_vats(self):
        core, outs = run(ps.build_vats().frames)
        v = events(outs, "VATS")
        self.assertEqual(len(v), 1)
        self.assertTrue(v[0].audible)
        self.assertEqual(events(outs, "LONG_GLANCE"), [])

    def test_vats_after_a_long_glance_is_quiet_but_arms_d4(self):
        core, outs = run(ps.build_vats_after_glance().frames)
        lg, v, u = events(outs, "LONG_GLANCE"), events(outs, "VATS"), events(outs, "UNRESPONSIVE")
        self.assertEqual(len(lg), 1)
        self.assertTrue(lg[0].audible)
        self.assertEqual(len(v), 1)
        self.assertLess(v[0].t - lg[0].t, 30.0)
        self.assertFalse(v[0].audible)                       # a LONG_GLANCE sounded in the last 30 s
        self.assertEqual(len(u), 1)                          # ... yet the quiet VATS armed D4
        self.assertEqual(u[0].detail, "no_return")
        self.assertTrue(u[0].audible)
        self.assertAlmostEqual(u[0].t_start, v[0].t, delta=1e-9)
        self.assertAlmostEqual(u[0].t - v[0].t, 5.0, delta=0.05)

    def test_mirrors_never_count_for_vats(self):
        core, outs = run(ps.build_mirrors_vats().frames)
        self.assertEqual(events(outs, "VATS"), [])

    def test_phone_pattern(self):
        core, outs = run(ps.build_phone_pattern().frames)
        p = events(outs, "PHONE_PATTERN")
        self.assertEqual(len(p), 1)
        self.assertTrue(p[0].audible)

    def test_d4_unresponsive_after_warning(self):
        core, outs = run(ps.build_glance_then_road(10.0, 3).frames)
        u = events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0].detail, "no_return")
        lg = events(outs, "LONG_GLANCE")[0]
        self.assertAlmostEqual(u[0].t - lg.t, 5.0, delta=0.05)
        self.assertAlmostEqual(u[0].t_start, lg.t, delta=1e-9)      # the condition began with the warning

    def test_d4_survives_short_returns(self):
        """Three 4-s looks with 1.5-s returns at 100 km/h: returns under 2 s do not cancel D4 - it fires by the
        third look (during the second); 2.5-s returns cancel it every time."""
        core, outs = run(ps.build_glance_train().frames)
        lg, u = events(outs, "LONG_GLANCE"), events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0].detail, "no_return")
        self.assertTrue(u[0].audible)
        self.assertAlmostEqual(u[0].t - lg[0].t, 5.0, delta=0.05)
        third_end = 75.0 + 3 * 4.0 + 2 * 1.5
        self.assertLess(u[0].t, third_end)
        core, outs = run(ps.build_glance_train(return_s=2.5).frames)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual([e.audible for e in lg], [True, False, False])   # repeats within 15 s: logged, quiet
        self.assertFalse(events(outs, "VATS")[0].audible)
        r = events(outs, "REPEATED_DISTRACTION")
        self.assertEqual(len(r), 1)                                      # the quiet repeats still count
        self.assertFalse(r[0].audible)

    def test_warning_sound_capped_at_10_s(self):
        """The distraction warning sounds at most alerts.warning_max_s (10 s); D4 keeps its own deadline."""
        s = ps.build_warning_cap()                       # D4 at 30 s here (warning_cap_cfg), a 40-s look away
        core, outs = run(s.frames, s.cfg)
        lg = events(outs, "LONG_GLANCE")[0]
        self.assertTrue(all(o.sound == SOUND_WARNING for o in outs if lg.t <= o.t < lg.t + 9.95))
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if lg.t + 10.05 <= o.t < lg.t + 29.95))
        u = events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        self.assertAlmostEqual(u[0].t - lg.t, 30.0, delta=0.05)
        self.assertTrue(any(o.sound == SOUND_CRITICAL for o in outs if o.t > u[0].t))

    def test_warning_stops_on_return(self):
        core, outs = run(ps.build_glance_then_road(4.0, 2).frames)
        fired = [o for o in outs if any(e.type.value == "LONG_GLANCE" for e in o.events)][0]
        self.assertEqual(fired.sound, SOUND_WARNING)
        after = [o for o in outs if o.t > fired.t + 0.6]
        self.assertEqual(after[-1].sound, SOUND_NONE)
        first_road = next(o for o in outs if o.t > fired.t and o.zone_category == "on_road")
        self.assertEqual(first_road.sound, SOUND_NONE)

    def test_turn_extends_the_forward_road(self):
        core, outs = run(ps.build_turn().frames)      # a passenger-side glance while turning right at a junction
        self.assertEqual(events(outs, "LONG_GLANCE"), [])

    def test_look_back_after_fast_turn(self):
        core, outs = run(ps.build_look_back().frames)      # 5 s out of view after a fast turn: far lateral, shoulder grace
        self.assertEqual(len(events(outs, "LOOK_BACK")), 1)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertFalse(lg[0].audible)                    # out of view: only the no-face alert may start
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        lost = [o for o in outs if o.quality == "LOST"]
        self.assertTrue(lost and all(o.sound != SOUND_WARNING for o in lost))

    def test_warmup_only_d1(self):
        core, outs = run(ps.build_warmup_d1().frames)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)             # D1 runs on the provisional centre with widened zones
        self.assertTrue(outs[-1].warmup)


    def test_tiredness_sounds_during_warmup(self):
        """Eye-closure tiredness alerts do not wait for the gaze warm-up / calibration."""
        core, outs = run(ps.build_warmup_microsleep().frames)
        m = events(outs, "MICROSLEEP")
        self.assertEqual(len(m), 1)
        self.assertTrue(m[0].audible)
        at = next(o for o in outs if any(e.type.value == "MICROSLEEP" for e in o.events))
        self.assertTrue(at.warmup)
        self.assertFalse(at.calibrated)
        drowsy = events(outs, "FATIGUE_DROWSY")
        self.assertEqual(len(drowsy), 1)          # F1 holds the fatigue level at DROWSY
        self.assertTrue(drowsy[0].audible)
        self.assertTrue(any(o.sound == SOUND_WARNING for o in outs if o.t > m[0].t))


class TestDrowsiness(unittest.TestCase):
    def _closure(self, seconds, openness=0.02, speed=60.0, head=None, pitch=0.0):
        return run(ps.build_closure(seconds, openness, speed, head, pitch).frames)

    def test_microsleep_edges(self):
        self.assertEqual(events(self._closure(0.99)[1], "MICROSLEEP"), [])
        _, outs = self._closure(1.01)
        m = events(outs, "MICROSLEEP")
        self.assertEqual(len(m), 1)
        self.assertTrue(m[0].audible)
        self.assertTrue(any(o.sound == SOUND_CRITICAL for o in outs))

    def test_sleep_and_unresponsive(self):
        _, outs = self._closure(6.2)
        self.assertEqual(names(e for e in events(outs) if e.type.value in ("MICROSLEEP", "SLEEP", "UNRESPONSIVE")),
                         ["MICROSLEEP", "SLEEP", "UNRESPONSIVE"])
        u = events(outs, "UNRESPONSIVE")
        self.assertEqual(u[0].detail, "eyes_closed")

    def test_no_return_after_a_critical(self):
        """F3: the eyes open after a microsleep but stay off the road 3 s: UNRESPONSIVE no_return_critical."""
        _, outs = run(ps.build_critical_no_return().frames)
        m, u = events(outs, "MICROSLEEP"), events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0].detail, "no_return_critical")
        self.assertAlmostEqual(u[0].t - m[0].t, 3.0, delta=0.05)

    def test_critical_louder_every_2_s_and_clears_after_1_s(self):
        _, outs = self._closure(5.0)
        levels = [o.critical_level for o in outs if o.sound == SOUND_CRITICAL]
        self.assertEqual(max(levels), 2)
        last = max(o.t for o in outs if o.sound == SOUND_CRITICAL)
        reopen = next(o.t for o in outs if o.t > 75.0 and not o.eyes_closed)
        self.assertAlmostEqual(last - reopen, 1.0, delta=0.05)

    def test_squint_is_not_a_closure(self):
        _, outs = self._closure(10.0, openness=0.4)
        self.assertEqual(events(outs, "MICROSLEEP"), [])

    def _look_down(self, seconds, openness, prob=False):
        return run(ps.build_look_down(seconds, openness, prob).frames)[1]

    def test_looking_down_gate(self):
        # lowered lids while looking down: not closed, no PERCLOS - whatever the openness reads
        for openness in (0.2, 0.05, 0.0):
            outs = self._look_down(4.0, openness)
            self.assertEqual(events(outs, "MICROSLEEP"), [], openness)
            self.assertEqual(events(outs, "HEAD_NOD"), [], openness)
            self.assertTrue(any(o.eyes_lowered for o in outs), openness)
        # with an eye-closure probability a closure while looking down counts, from 1.5 s
        self.assertEqual(events(self._look_down(1.4, 0.05, prob=True), "MICROSLEEP"), [])

    def test_microsleep_needs_20_kmh_to_sound(self):
        _, outs = self._closure(1.5, speed=15.0)
        m = events(outs, "MICROSLEEP")
        self.assertEqual(len(m), 1)
        self.assertFalse(m[0].audible)

    def test_closure_at_12_kmh_sounds_sleep_not_microsleep(self):
        """At a known 12 km/h a microsleep is silent (it needs `alert_ok`: from 20 km/h) but a sleep
        sounds (`critical_ok`: at any speed). The app scores DashPal events only at 10 mph
        (16.09 km/h) or more, so this alarm costs no points."""
        _, outs = self._closure(3.5, speed=12.0)
        m, s = events(outs, "MICROSLEEP"), events(outs, "SLEEP")
        self.assertEqual(len(m), 1)
        self.assertFalse(m[0].audible)
        self.assertEqual(len(s), 1)
        self.assertTrue(s[0].audible)
        self.assertAlmostEqual(s[0].t - m[0].t, 2.0, delta=0.05)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        critical = [o.t for o in outs if o.sound == SOUND_CRITICAL]
        self.assertTrue(critical)
        self.assertGreaterEqual(min(critical), s[0].t - 1e-6)    # silent until the sleep

    def test_repeat_microsleep_forces_severe(self):
        core, outs = run(ps.build_repeat_microsleep().frames)
        self.assertEqual(len(events(outs, "REPEAT_MICROSLEEP")), 1)
        self.assertEqual(outs[-1].fatigue_level, "SEVERE")
        self.assertTrue(events(outs, "FATIGUE_SEVERE"))

    def test_single_microsleep_holds_drowsy(self):
        _, outs = self._closure(1.3)
        self.assertEqual(outs[-1].fatigue_level, "DROWSY")

    def test_low_frame_rate_needs_three_closed_frames(self):
        core, outs = run(ps.build_low_rate_closures().frames)     # 2 then 3 closed frames at 2 fps
        self.assertEqual(len(events(outs, "MICROSLEEP")), 1)

    def test_yawn_talk_laugh(self):
        core, outs = run(ps.build_yawn_talk_laugh().frames)
        y = events(outs, "YAWN")
        self.assertEqual(len(y), 1)
        self.assertEqual(y[0].value, 1.0)

    def test_short_mouth_opening_is_not_a_yawn(self):
        core, outs = run(ps.build_short_mouth_opening().frames)
        self.assertEqual(events(outs, "YAWN"), [])

    def test_covered_yawn(self):
        """Hand over the mouth (proxy): head back >= 10 deg, eyes squinting to 0.2-0.6, mouth not reading open, held
        >= 2 s -> half a yawn, detail "covered", logged only (it feeds the fatigue score's yawn row)."""
        core, outs = run(ps.build_covered_yawn(2.5).frames)
        y = events(outs, "YAWN")
        self.assertEqual([(e.value, e.detail, e.audible, e.tier) for e in y], [(0.5, "covered", False, 0)])
        self.assertAlmostEqual(y[0].t - y[0].t_start, DmsConfig().drowsiness.half_yawn_hold_s, delta=1.5 / 30)
        self.assertEqual(max(o.yawns_15min for o in outs), 0.5)
        _, outs = run(ps.build_covered_yawn(1.9).frames)                  # held 1.9 s: nothing
        self.assertEqual(events(outs, "YAWN"), [])
        _, outs = run(ps.build_covered_yawn(4.0, talking=True).frames)    # the same pose while talking: nothing
        self.assertEqual(events(outs, "YAWN"), [])

    def test_head_nod(self):
        core, outs = run(ps.build_nod(openness=0.4).frames)
        self.assertEqual(len(events(outs, "HEAD_NOD")), 1)
        self.assertEqual(events(outs, "MICROSLEEP"), [])
        core, outs = run(ps.build_nod(openness=0.02).frames)
        m = events(outs, "MICROSLEEP")
        self.assertEqual(len(m), 1)                      # the closure (1.1 s) or the nod with it

    def test_slow_look_down_is_not_a_nod(self):
        core, outs = run(ps.build_slow_look_down().frames)
        self.assertEqual(events(outs, "HEAD_NOD"), [])


class TestFatigue(unittest.TestCase):
    def test_score_rises_with_perclos_and_long_blinks(self):
        core, outs = run(ps.build_fatigue_rise().frames)   # 10 min of baseline, then 25 % closed in 0.6-s closures
        self.assertTrue(outs[-1].fatigue_active)
        self.assertGreaterEqual(outs[-1].fatigue_score, 40.0)
        self.assertTrue(events(outs, "FATIGUE_EARLY") or events(outs, "FATIGUE_DROWSY"))

    def test_drowsy_blinking_reaches_the_drowsy_warning_at_every_frame_rate(self):
        """PERCLOS ~0.25 in 0.6-s closures for 5 min: the audible FATIGUE_DROWSY from 5 to 30 fps.  Below 15 fps the
        blink rows cannot be measured and PERCLOS carries the eye-closure weight, so the score is the same."""
        scores = {}
        for fps in (5.0, 8.0, 10.0, 15.0, 20.0, 30.0):
            with self.subTest(fps=fps):
                _, outs = run(ps.build_drowsy_blinking(fps).frames)
                drowsy = events(outs, "FATIGUE_DROWSY")
                self.assertTrue(drowsy and drowsy[0].audible)
                self.assertLessEqual(drowsy[0].t - 80.0, 120.0 + 1.0)      # within 2 min of the closures starting
                self.assertFalse(any(e.audible for e in events(outs, "FATIGUE_EARLY")))
                scores[fps] = max(o.fatigue_score for o in outs)
        self.assertLess(max(scores.values()) - min(scores.values()), 1e-6, scores)

    def test_closure_rows_share_their_weight(self):
        """The same sub-scores give the same score whether or not the blink rows can be measured."""
        from dms.context import ContextState
        from dms.fatigue import Fatigue
        cfg = DmsConfig()
        f = Fatigue(cfg)
        for k in range(20):                                             # 20 long (0.6-s) blinks in the 5-min window
            f.blinks.append((20.0 + 10.0 * k, 0.6))
        ctx = ContextState()
        hi = f._score(220.0, ctx, 0.25, 30.0)                            # every closure row saturated
        lo = f._score(220.0, ctx, 0.25, 10.0)                            # blink rows dropped: PERCLOS carries them
        self.assertAlmostEqual(hi, lo, places=9)
        w = cfg.fatigue
        closure = w.perclos_weight + w.long_blink_weight + w.blink_duration_weight
        self.assertAlmostEqual(lo, 100.0 * closure / (closure + w.nod_weight + w.yawn_weight), places=9)
        self.assertEqual(f._score(220.0, ctx, math.nan, 10.0), 0.0)     # no closure row at all: the others only

    def test_active_from_ready_on_population_priors(self):
        core, outs = run(ps.build_fatigue_learning().frames)       # 5 min of an alert driver: still learning ...
        ready = next(o.t for o in outs if o.ready)
        self.assertLess(ready, 60.0)
        self.assertFalse(any(o.fatigue_active for o in outs if not o.ready))
        self.assertTrue(outs[-1].fatigue_active)                    # ... yet scored against the priors from ready on
        self.assertTrue(core.fatigue.learning)
        self.assertEqual(outs[-1].fatigue_level, "ALERT")
        self.assertLess(max(o.fatigue_score for o in outs), 40.0)


class TestPhoneHandheld(unittest.TestCase):
    """PHONE_HANDHELD: the device's behaviour model + k-of-n rule (FrameInput.phone_handheld = 1 on the frame it
    fired, 0 while it watched, NaN = no model).  Tier 1, gated like the other distraction advisories."""

    @staticmethod
    def drive(fires, seconds=420.0, watched=True, cfg=None):
        d = Driver(cfg=cfg, fps=10.0)
        d.road(seconds)
        for x in d.frames:
            x.phone_handheld = 0.0 if watched else math.nan
        for tf in fires:
            min(d.frames, key=lambda x: abs(x.t - tf)).phone_handheld = 1.0
        return run(d.frames, cfg)

    def test_absent_input_never_fires(self):
        _, outs = self.drive([], watched=False)
        self.assertEqual(events(outs, "PHONE_HANDHELD"), [])
        _, outs = self.drive([])
        self.assertEqual(events(outs, "PHONE_HANDHELD"), [])

    def test_tier_and_gating(self):
        _, outs = self.drive([10.0, 100.0, 130.0, 200.0])
        ev = events(outs, "PHONE_HANDHELD")
        self.assertEqual([round(e.t) for e in ev], [10, 100, 200])   # 130: within handheld_repeat_s (60 s) of 100
        self.assertTrue(all(int(e.tier) == 1 for e in ev))
        self.assertFalse(ev[0].audible)                              # before detection is ready / in the warm-up: logged, silent
        self.assertTrue(ev[1].audible)                               # ready, past the warm-up: one advisory chime
        self.assertFalse(ev[2].audible)                              # the advisory rate limit (alerts.advisory_repeat_s)
        chimes = [round(o.t) for o in outs if o.chime]
        self.assertEqual(chimes, [100])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))    # an advisory: no continuous warning
        self.assertEqual(ev[1].message, "Phone at your ear. Hands on the wheel, eyes on the road.")

    def test_shadow_mode_logs_without_sound(self):
        _, outs = self.drive([100.0], cfg=ps.shadow_cfg())
        ev = events(outs, "PHONE_HANDHELD")
        self.assertEqual(len(ev), 1)
        self.assertTrue(ev[0].audible)                               # "would sound" (validation logs)
        self.assertFalse(any(o.chime for o in outs))

    def test_trip_reset_clears_repeat_limit(self):
        core, outs = self.drive([100.0])
        core.reset()
        d = Driver(fps=10.0, t0=200.0)
        d.road(5.0)
        for x in d.frames:
            x.phone_handheld = 1.0
        outs = [core.step(x) for x in d.frames]
        self.assertEqual(len(events(outs, "PHONE_HANDHELD")), 1)     # a new trip: fires again (once), silent before ready
        self.assertFalse(events(outs, "PHONE_HANDHELD")[0].audible)


class TestAlerts(unittest.TestCase):
    def test_shadow_mode_is_silent_but_logs(self):
        s = ps.build_glance_then_road(4.0, 2, ps.shadow_cfg())
        core, outs = run(s.frames, s.cfg)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertTrue(lg[0].audible)
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_repeated_distraction_is_logged_not_sounded(self):
        core, outs = run(ps.build_repeated_distraction().frames)
        r = events(outs, "REPEATED_DISTRACTION")
        self.assertEqual(len(r), 1)
        self.assertFalse(r[0].audible)
        self.assertFalse(any(o.chime for o in outs))

    def test_monitoring_limited_after_10_s(self):
        core, outs = run(ps.build_monitoring_limited().frames)
        m = events(outs, "MONITORING_LIMITED")
        self.assertEqual(len(m), 1)
        self.assertAlmostEqual(m[0].t - 75.0, 10.0, delta=0.1)
        self.assertFalse(m[0].audible)                   # logged, never sounded
        self.assertFalse(any(o.chime for o in outs))
        self.assertEqual(len(events(outs, "MONITORING_RESTORED")), 1)

    def test_fatigue_early_is_logged_not_sounded(self):
        core, outs = run(ps.build_fatigue_early().frames)
        f = events(outs, "FATIGUE_EARLY")
        self.assertTrue(f)
        self.assertFalse(any(e.audible for e in f))
        self.assertFalse(any(o.chime for o in outs))

    def test_face_lost_edges(self):
        """At a known 60 km/h a face out of view 4 s gives FACE_LOST and the no-face sound (3.9 s does not); the
        sound stops once the face has been back 1 s."""
        _, outs = run(ps.build_face_lost(3.9).frames)
        self.assertEqual(events(outs, "FACE_LOST"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))
        _, outs = run(ps.build_face_lost(4.1).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertTrue(f[0].clip)
        self.assertAlmostEqual(f[0].t - 75.0, 4.0, delta=0.05)
        back = 75.0 + 4.1
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < back + 0.95))
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t >= back + 1.05))
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t < f[0].t))
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])

    def test_face_lost_does_not_escalate(self):
        """10 s out of view without the slump signature: the no-face sound until the return is confirmed, no
        warning, no critical (FACE_LOST no longer arms D4)."""
        _, outs = run(ps.build_face_lost(10.0).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        back = 75.0 + 10.0
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < back + 0.95))
        self.assertFalse(any(o.sound in (SOUND_CRITICAL, SOUND_WARNING) for o in outs))
        self.assertEqual(outs[-1].sound, SOUND_NONE)

    def test_face_lost_shadow_mode(self):
        cfg = ps.shadow_cfg()
        _, outs = run(ps.build_face_lost(10.0).frames, cfg)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)                    # "would sound"
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_face_lost_arming_is_kept(self):
        """Arming survives FACE_LOST: every absence of 4 s after the first 5 s of face is logged, the returns of 3 s
        and 6 s between them end each absence (1 s of face)."""
        _, outs = run(ps.build_face_lost_rearm().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 3)
        self.assertTrue(all(e.audible for e in f))
        self.assertAlmostEqual(f[1].t - f[0].t, 5 + 3, delta=0.1)
        self.assertAlmostEqual(f[2].t - f[1].t, 5 + 6, delta=0.1)
        starts = [o.t for prev, o in zip(outs, outs[1:]) if o.sound == SOUND_NO_FACE and prev.sound != SOUND_NO_FACE]
        self.assertEqual(len(starts), 3)

    def test_face_lost_needs_a_face_seen_for_a_while(self):
        """A face seen 3 s (under quality.face_lost_arm_s) and the car moving under 30 s: no FACE_LOST."""
        _, outs = run(ps.build_face_lost_unarmed().frames)
        self.assertEqual(events(outs, "FACE_LOST"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_face_lost_at_low_frame_rates(self):
        """One missing frame proves at most timing.single_sample_s: at 1 fps the 5th missing frame
        fires (0.5 + 1 + 1 + 1 + 1 s), at 0.2 fps the 2nd (0.5 + 5 s).  The first frame back counts at most
        0.5 s too: at 1 fps the absence ends on the 2nd frame back; at 0.2 fps one frame back does not end it."""
        _, outs = run(ps.build_face_lost(8.0, fps=1.0).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].t - 75.0, 4.0, delta=0.01)
        back = [o for o in outs if o.t >= 83.0]
        self.assertEqual([o.sound for o in back[:3]], [SOUND_NO_FACE, SOUND_NONE, SOUND_NONE])
        _, outs = run(ps.build_face_lost(20.0, fps=0.2).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].t - 75.0, 5.0, delta=0.01)
        self.assertEqual(outs[-1].quality, "TRACKING")
        self.assertEqual(outs[-1].sound, SOUND_NO_FACE)


class TestNoFace(unittest.TestCase):
    """The no-face alert sounds only while the phone reports the car moving (a known 10 km/h or more; a known stop
    of 3 s or 3 s without a speed ends it); with no speed it never sounds."""

    @staticmethod
    def starts(outs, sound=SOUND_NO_FACE):
        return [o.t for prev, o in zip(outs, outs[1:]) if o.sound == sound and prev.sound != sound]

    @staticmethod
    def stops(outs, sound=SOUND_NO_FACE):
        return [o.t for prev, o in zip(outs, outs[1:]) if o.sound != sound and prev.sound == sound]

    def test_speed_unknown_is_silent(self):
        """Calibrated, then the speed unknown (no phone) and the face gone 60 s: one silent FACE_LOST, nothing
        sounds, no escalation and no stand-down."""
        _, outs = run(ps.build_face_gone(60.0, math.nan).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertFalse(f[0].audible)
        self.assertFalse(f[0].clip)
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertEqual(events(outs, "CRITICAL_STAND_DOWN"), [])

    def test_known_moving_repeats_until_the_face_is_back(self):
        _, outs = run(ps.build_face_gone(60.0, 80.0).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        back = 75.0 + 60.0
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < back + 0.85))
        self.assertAlmostEqual(self.stops(outs)[0] - back, 1.0, delta=0.15)
        self.assertEqual(len(self.starts(outs)), 1)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])

    def test_speed_lost_stops_after_3_s(self):
        """At 80 km/h, then the speed unknown 10 s into the absence (the link dropped): silent 3 s later."""
        _, outs = run(ps.build_face_gone(60.0, 80.0, after=math.nan).frames)
        nan_t = 75.0 + 10.0
        self.assertEqual(len(self.starts(outs)), 1)
        self.assertEqual(len(self.stops(outs)), 1)
        self.assertAlmostEqual(self.stops(outs)[0] - nan_t, 3.0, delta=0.15)
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t >= nan_t + 3.05))

    def test_parked_is_silent(self):
        _, outs = run(ps.build_no_face_parked().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertFalse(f[0].audible)
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_parked_then_drives(self):
        """FACE_LOST silent at 4 s (parked), a second one audible when the car counts as moving: 30 km/h from 8 s into
        the absence, one speed value, so after the 6-s hold (alerts.no_face_move_hold_max_s); the sound from then."""
        _, outs = run(ps.build_no_face_parked_then_drives().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual([e.audible for e in f], [False, True])
        self.assertAlmostEqual(f[0].value, 4.0, delta=0.05)
        self.assertAlmostEqual(f[1].t - 10.0, 8.0 + 6.0, delta=0.15)
        self.assertEqual(self.starts(outs), [f[1].t])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t < f[1].t))

    def test_speed_drop(self):
        """A 1.5-s dip to 5 km/h keeps the sound (the warnings' gate closes only after 2 s below 15 km/h); a 6-s dip
        stops it 2 s in (the gate, before the moving latch's 3-s stop), and it starts again once a steady 60 (one
        value) has held 6 s after the dip (the latch's start hold, past the 5-s restart quiet); 14.9 km/h stops it 2 s
        in."""
        _, outs = run(ps.build_no_face_speed_drop().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t, 78.9, delta=0.15)
        t0 = 75.0
        starts, stops = self.starts(outs), self.stops(outs)
        self.assertEqual(len(starts), 2)
        self.assertEqual(len(stops), 2)
        dip = t0 + 8 + 1.5 + 6                     # the 6-s dip begins
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < dip + 1.85))
        self.assertAlmostEqual(stops[0] - dip, 2.0, delta=0.15)
        self.assertGreaterEqual(starts[1] - stops[0], 5.0 - 1e-6)
        self.assertAlmostEqual(starts[1] - (dip + 6.0), 6.0, delta=0.15)
        slow = t0 + 8 + 1.5 + 6 + 6 + 8             # 14.9 km/h from here
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if starts[1] <= o.t < slow + 1.85))
        self.assertAlmostEqual(stops[1] - slow, 2.0, delta=0.15)

    def test_speed_jitter_at_the_moving_threshold(self):
        """The speed alternating 11 / 9 km/h through a 30-s absence: below the warnings' gate, so FACE_LOST is silent
        and nothing sounds."""
        _, outs = run(ps.build_no_face_flap().frames)
        self.assertEqual([e.audible for e in events(outs, "FACE_LOST")], [False])
        self.assertTrue(all(o.sound != SOUND_NO_FACE for o in outs))

    def test_speed_jitter_at_the_alert_gate(self):
        """The speed alternating 16 / 14 km/h through a 30-s absence: below 15 km/h never lasts 2 s, so the alert
        sounds from FACE_LOST until 1 s after the face is back."""
        _, outs = run(ps.build_no_face_flap_alert_gate().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual([e.audible for e in f], [True])
        self.assertAlmostEqual(f[0].t, 78.9, delta=0.15)
        self.assertEqual(self.starts(outs), [f[0].t])
        self.assertEqual(len(self.stops(outs)), 1)
        self.assertAlmostEqual(self.stops(outs)[0] - (75.0 + 30.0), 1.0, delta=0.15)

    def test_no_face_waits_for_20_kmh(self):
        """Moving at 12 km/h (the latch on, below the warnings' gate): FACE_LOST silent; at 25 km/h a second, audible
        FACE_LOST on the first frame and the sound from it until 1 s after the face is back."""
        _, outs = run(ps.build_no_face_slow_then_faster().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual([e.audible for e in f], [False, True])
        self.assertAlmostEqual(f[0].t, 88.9, delta=0.15)
        self.assertAlmostEqual(f[1].t, 95.0, delta=1e-6)
        self.assertEqual(self.starts(outs), [f[1].t])
        self.assertEqual(len(self.stops(outs)), 1)
        self.assertAlmostEqual(self.stops(outs)[0] - (75.0 + 10.0 + 20.0), 1.0, delta=0.15)
        self.assertTrue(all(o.sound != SOUND_NO_FACE for o in outs if o.t < f[1].t))

    def test_no_face_from_a_stop_starts_at_20_kmh(self):
        """From a known stop the speed rises to 19.9 km/h (the latch on after its 6-s hold) and then to exactly 20.0:
        the alert starts on the first 20.0 frame."""
        _, outs = run(ps.build_no_face_rise_to_20().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual([e.audible for e in f], [False, True])
        at20 = 75.0 + 10.0 + 6.0 + 8.0
        self.assertAlmostEqual(f[1].t, at20, delta=1e-6)
        self.assertEqual(self.starts(outs), [f[1].t])
        self.assertAlmostEqual(self.stops(outs)[0] - (at20 + 4.0), 1.0, delta=0.15)
        self.assertTrue(all(o.sound != SOUND_NO_FACE for o in outs if o.t < at20))

    def test_single_frames_without_a_speed(self):
        """Single frames without a speed while moving keep the sound; 4 s without one stop it 3 s in; a steady 60
        afterwards (one value) counts as moving again after the 6-s start hold."""
        _, outs = run(ps.build_no_face_speed_valid_blips().frames)
        starts, stops = self.starts(outs), self.stops(outs)
        run_t = 75.0 + 20.0                          # 4 s without a speed from here
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if starts[0] <= o.t < run_t + 2.9))
        self.assertAlmostEqual(stops[0] - run_t, 3.0, delta=0.15)
        self.assertEqual(len(starts), 2)
        self.assertGreaterEqual(starts[1] - stops[0], 5.0 - 1e-6)
        self.assertAlmostEqual(starts[1] - (run_t + 4.0), 6.0, delta=0.15)

    def test_flicker_is_one_absence(self):
        _, outs = run(ps.build_no_face_flicker().frames)
        self.assertEqual(len(events(outs, "FACE_LOST")), 1)
        self.assertEqual(len(self.starts(outs)), 1)
        self.assertEqual(len(self.stops(outs)), 1)
        final_back = 75.0 + 3 * 4.6 + 4.5
        self.assertAlmostEqual(self.stops(outs)[0] - final_back, 1.0, delta=0.15)

    def test_face_never_seen_arms_after_30_s_moving(self):
        """A known 60 km/h from 5 s (one value: moving after the 6-s hold), the rule armed after 30 s of moving."""
        _, outs = run(ps.build_no_face_unseen().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t - 5.0, 6.0 + 30.0, delta=0.15)
        self.assertEqual(self.starts(outs), [f[0].t])

    def test_glance_then_gone_hands_over(self):
        """A sounding LONG_GLANCE, then the face out of view: the warning turns into the no-face sound at 4 s of
        absence, and D4 is dropped (no UNRESPONSIVE)."""
        _, outs = run(ps.build_glance_then_gone().frames)
        lg, f = events(outs, "LONG_GLANCE"), events(outs, "FACE_LOST")
        self.assertTrue(lg[0].audible)
        self.assertEqual(len(f), 1)
        at = next(o for o in outs if o.t >= f[0].t)
        self.assertEqual(at.sound, SOUND_NO_FACE)
        self.assertTrue(all(o.sound == SOUND_WARNING for o in outs if lg[0].t <= o.t < f[0].t))
        self.assertFalse(any(o.sound == SOUND_WARNING for o in outs if o.t >= f[0].t))
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])

    def test_glance_then_gone_without_a_speed_holds_d4(self):
        """The same with no speed: no no-face sound, the warning runs to its 10-s cap, and D4 fires on the first
        frame the face is back still looking away."""
        _, outs = run(ps.build_glance_then_gone(math.nan).frames)
        lg, f, u = events(outs, "LONG_GLANCE"), events(outs, "FACE_LOST"), events(outs, "UNRESPONSIVE")
        self.assertFalse(f[0].audible)
        self.assertFalse(any(o.sound == SOUND_NO_FACE for o in outs))
        self.assertTrue(all(o.sound == SOUND_WARNING for o in outs if lg[0].t <= o.t < lg[0].t + 9.95))
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0].detail, "no_return")
        self.assertTrue(u[0].audible)
        first_back = next(o for o in outs if o.t > f[0].t and o.quality != "LOST")
        self.assertAlmostEqual(u[0].t, first_back.t, delta=1e-9)

    def test_d4_held_out_of_view_ends_when_the_driver_left(self):
        """No phone: a sounding LONG_GLANCE, then the face out of view 60 s. The held D4 ends at 30 s of absence (the
        critical stand-down's rule), so the driver back in the seat looking down hears no critical."""
        _, outs = run(ps.build_glance_then_left().frames)
        self.assertTrue(events(outs, "LONG_GLANCE")[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertFalse(any(o.sound == SOUND_CRITICAL for o in outs))
        self.assertEqual(events(outs, "CRITICAL_STAND_DOWN"), [])

    def test_d4_holds_through_a_short_loss(self):
        _, outs = run(ps.build_glance_short_loss().frames)
        lg, u = events(outs, "LONG_GLANCE"), events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        lost = [o.t for o in outs if o.quality == "LOST"]
        self.assertGreater(lg[0].t + 5.0, lost[0])                      # the deadline falls inside the loss ...
        self.assertLess(lg[0].t + 5.0, lost[-1])
        first_back = next(o for o in outs if o.t > lost[0] and o.quality != "LOST")
        self.assertAlmostEqual(u[0].t, first_back.t, delta=1e-9)        # ... and D4 fires on the first frame back
        self.assertEqual(events(outs, "FACE_LOST"), [])

    def test_slump_escalates_at_9_s_while_moving(self):
        _, outs = run(ps.build_slump_quick_drop().frames)
        f, u = events(outs, "FACE_LOST"), events(outs, "UNRESPONSIVE")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0].detail, "no_return")
        self.assertTrue(u[0].audible)                                   # a critical voiced out of view sounds
        self.assertTrue(u[0].clip)
        self.assertAlmostEqual(u[0].t - f[0].t, 5.0, delta=0.15)
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < u[0].t))
        back = max(o.t for o in outs if o.quality == "LOST")
        self.assertTrue(all(o.sound == SOUND_CRITICAL for o in outs if u[0].t <= o.t <= back))
        self.assertEqual(events(outs, "CRITICAL_STAND_DOWN"), [])
        self.assertEqual(outs[-1].sound, SOUND_NONE)

    def test_slump_without_a_speed_is_silent(self):
        _, outs = run(ps.build_slump_quick_drop(math.nan).frames)
        self.assertFalse(events(outs, "FACE_LOST")[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_slump_after_the_phone_stopped_is_silent(self):
        """The phone's updates stop at 80 km/h and a slump follows 2 s later. The engine still holds the speed 10 s,
        but with no live phone (3 s after the last update) nothing out of view sounds: FACE_LOST silent, no slump
        escalation, no sound at all."""
        s = ps.build_slump_phone_stopped()
        _, outs = run(s.frames)
        self.assertTrue(any(math.isfinite(x.speed_kmh) and x.phone_live == 0.0 and not x.face for x in s.frames))
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertFalse(f[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_phone_disconnect_stops_the_no_face_sound_at_once(self):
        """A clean disconnect 10 s into an absence at 80 km/h: the no-face sound ends on that frame (no 3-s wait for
        the speed), and nothing sounds for the rest of the absence."""
        s = ps.build_face_gone_phone_dropped()
        _, outs = run(s.frames)
        t_drop = next(x.t for x in s.frames if x.phone_live == 0.0)
        self.assertTrue(events(outs, "FACE_LOST")[0].audible)
        self.assertEqual(len(self.starts(outs)), 1)
        self.assertEqual(self.stops(outs), [t_drop])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t >= t_drop))

    def test_d4_held_out_of_view_ends_after_the_phone_stopped(self):
        """The phone's updates stop at 80 km/h, then a sounding LONG_GLANCE and the face out of view 60 s, starting
        while the engine still holds the dead phone's speed. The held D4 ends at 30 s of absence, so the driver back in
        the seat looking down hears no critical."""
        s = ps.build_glance_phone_stopped_left()
        _, outs = run(s.frames)
        lost0 = next(x.t for x in s.frames if not x.face)
        self.assertTrue(any(x.t == lost0 and math.isfinite(x.speed_kmh) and x.phone_live == 0.0 for x in s.frames))
        self.assertTrue(events(outs, "LONG_GLANCE")[0].audible)
        self.assertFalse(events(outs, "FACE_LOST")[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertFalse(any(o.sound == SOUND_CRITICAL for o in outs))

    def test_d4_held_out_of_view_ends_after_a_disconnect_early_in_the_absence(self):
        """A sounding LONG_GLANCE at 80 km/h, the face out of view 60 s, the phone disconnecting 2 s into the absence
        (before the no-face alert takes over at 4 s). The held D4 ends at 30 s of absence: no critical on the driver's
        return, though the speed was known at the start of the absence."""
        _, outs = run(ps.build_glance_gone_phone_dropped().frames)
        self.assertTrue(events(outs, "LONG_GLANCE")[0].audible)
        self.assertFalse(events(outs, "FACE_LOST")[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertFalse(any(o.sound == SOUND_CRITICAL for o in outs))

    def test_turn_aside_is_not_a_slump(self):
        _, outs = run(ps.build_turn_aside_gone().frames)
        self.assertTrue(events(outs, "FACE_LOST")[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertFalse(any(o.sound == SOUND_CRITICAL for o in outs))

    def test_microsleep_then_gone_keeps_the_critical(self):
        _, outs = run(ps.build_microsleep_then_gone().frames)
        m, f = events(outs, "MICROSLEEP"), events(outs, "FACE_LOST")
        self.assertTrue(m[0].audible)
        self.assertTrue(f[0].audible)
        back = max(o.t for o in outs if o.quality == "LOST")
        self.assertTrue(all(o.sound == SOUND_CRITICAL for o in outs if m[0].t <= o.t <= back))
        self.assertEqual(events(outs, "CRITICAL_STAND_DOWN"), [])

    def test_fatigue_repeat_out_of_view_is_silent(self):
        _, outs = run(ps.build_fatigue_hold_face_gone().frames)
        lost = [o.t for o in outs if o.quality == "LOST"]
        inside = [e for e in events(outs, "FATIGUE_DROWSY") if lost[0] <= e.t <= lost[-1]]
        self.assertEqual(len(inside), 1)
        self.assertFalse(inside[0].audible)
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if inside[0].t <= o.t <= lost[-1]))

    def test_nuisance_tag_and_recalibration(self):
        s = ps.build_nuisance_tag()          # the calls come before the stream's last frame
        (i, _, t_tag), _ = s.actions
        core, outs = run(s.frames[:i])
        tag = core.tag_last_alert(t_tag)
        self.assertEqual(tag.detail, "LONG_GLANCE")
        core.force_recalibration(t_tag)
        out = core.step(s.frames[i])
        self.assertIn("NUISANCE_TAG", names(out.events))
        self.assertIn("CALIBRATION_RESET", names(out.events))
        self.assertFalse(out.calibrated)


class TestNoFaceAbsence(unittest.TestCase):
    """What counts as an absence for the no-face rule: only a face facing the road counts as back (a face turned
    away, with closed eyes or unreadable with the head dropped holds the clock); the drain (quality.face_drain_rate
    0.5 while the clock is under quality.face_drain_below_s = 1 s by default, and up to face_lost_s at 2 with
    drain_cfg); the slump signature; the first frame of a run; stream gaps."""

    starts = staticmethod(TestNoFace.starts)
    stops = staticmethod(TestNoFace.stops)

    @staticmethod
    def clock_at(frames, upto_t: float) -> float:
        """The absence clock of a stream where every LOST frame from the first counts (the engine's own summation)."""
        g, prev = 0.0, None
        for x in frames:
            if x.t > upto_t + 1e-9:
                break
            if prev is not None and not x.face:
                g += x.t - prev
            prev = x.t
        return g

    def test_shoulder_checks_add_up_past_the_drain_floor(self):
        """Five 1.3-s looks over the shoulder with 0.6 s back facing the road: each look passes the 1-s drain floor, so
        by default the returns hold the clock and the looks add up to FACE_LOST in the 4th; with the drain up to
        face_lost_s (2) each return takes off 1.2 s and nothing fires."""
        _, outs = run(ps.build_no_face_shoulder_checks().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t - 75.0, 3 * 1.9, delta=0.05)          # the 4th look's first frame
        s = ps.build_no_face_shoulder_checks(ps.drain_cfg())
        _, outs = run(s.frames, s.cfg)
        self.assertEqual(events(outs, "FACE_LOST"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_intermittent_misses_with_and_without_the_drain(self):
        """An upright driver facing the road whose face is missed on 60 % of the frames for 40 s: FACE_LOST with the
        default rule (the clock soon passes the 1-s floor); nothing with the drain up to face_lost_s at 2 (the clock
        grows only while more than 2/3 of the frames are missed)."""
        _, outs = run(ps.build_no_face_intermittent().frames)
        self.assertEqual(len(events(outs, "FACE_LOST")), 1)
        s = ps.build_no_face_intermittent(cfg=ps.drain_cfg())
        _, outs = run(s.frames, s.cfg)
        self.assertEqual(events(outs, "FACE_LOST"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_a_profile_turned_away_never_drains_or_ends_an_absence(self):
        """60 % misses with the face in view only as a profile turned away: FACE_LOST once the misses alone reach 4 s,
        before calibration too, at the same frame with the drain on; audible (FACE_LOST sounds before detection is
        ready)."""
        for calibrated in (True, False):
            s = ps.build_no_face_profile_intermittent(calibrated)
            t0 = next(x.t for x in s.frames if not x.face)
            want = None
            g, prev = 0.0, None
            for x in s.frames:
                if prev is not None and x.t > t0 - 1e-9 and not x.face:
                    g += x.t - prev
                    if g >= 4.0 and want is None:
                        want = x.t
                prev = x.t
            for cfg in (None, ps.drain_cfg()):
                with self.subTest(calibrated=calibrated, drain=cfg is not None):
                    _, outs = run(s.frames, ps._driver_cfg(calibrated, cfg))
                    inview = [o for o in outs if o.t >= t0 and o.quality != "LOST" and o.t < want]
                    self.assertTrue(inview and all(o.quality == "HEAD_ONLY" for o in inview))
                    self.assertEqual(outs[-1].ready, calibrated)
                    f = events(outs, "FACE_LOST")
                    self.assertEqual(len(f), 1)
                    self.assertTrue(f[0].audible)
                    self.assertAlmostEqual(f[0].t, want, delta=1e-9)

    def test_a_profile_return_holds_the_alert(self):
        """The face back after 8 s as a profile turned away for 5 s: the alert keeps sounding through it and ends 1 s
        after the face is back facing the road (calibrated and not)."""
        for calibrated in (True, False):
            with self.subTest(calibrated=calibrated):
                s = ps.build_no_face_profile_return(calibrated)
                _, outs = run(s.frames, s.cfg)
                back = max(x.t for x in s.frames if not x.face) + 0.1
                f = events(outs, "FACE_LOST")
                self.assertEqual(len(f), 1)
                self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < back + 5.0 + 0.85))
                self.assertEqual(self.starts(outs), [f[0].t])
                self.assertAlmostEqual(self.stops(outs)[0] - (back + 5.0), 1.0, delta=0.15)

    def test_glare_sweeps_still_alert(self):
        """3 s out of view, 0.4 s back, eight times: FACE_LOST in the second sweep (clock 3.0 + 1.0; with the drain on
        3.0 - 0.8 + 1.8), then the sound holds through every short return until the face is back 1 s."""
        for cfg, at in ((None, 3.4 + 0.9), (ps.drain_cfg(), 3.4 + 1.7)):
            with self.subTest(drain=cfg is not None):
                s = ps.build_no_face_glare_sweeps(cfg)
                _, outs = run(s.frames, s.cfg)
                f = events(outs, "FACE_LOST")
                self.assertEqual(len(f), 1)
                self.assertTrue(f[0].audible)
                self.assertAlmostEqual(f[0].t - 75.0, at, delta=0.15)
                self.assertEqual(len(self.starts(outs)), 1)
                self.assertAlmostEqual(self.stops(outs)[0] - (75.0 + 7 * 3.4 + 3.0), 1.0, delta=0.15)

    def test_the_drain_takes_off_twice_the_return(self):
        """3.5 s out, 0.8 s back facing the road, 3 s out: with the drain up to face_lost_s at 2 the clock is 3.5 - 1.6
        = 1.9 after the return and reaches 4 s 2.1 s into the second look (by default, past the 1-s floor, nothing
        drains: 0.5 s in)."""
        _, outs = run(ps.build_no_face_drain_then_lost().frames)
        f = events(outs, "FACE_LOST")
        self.assertAlmostEqual(f[0].t - 75.0, 3.5 + 0.8 + 0.4, delta=0.05)
        s = ps.build_no_face_drain_then_lost(ps.drain_cfg())
        _, outs = run(s.frames, s.cfg)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].t - 75.0, 3.5 + 0.8 + 2.0, delta=0.05)
        self.assertAlmostEqual(f[0].value, 4.0, delta=1e-6)

    def test_short_misses_of_a_present_driver_do_not_add_up(self):
        """Missed 0.3 s in every second for 40 s: by default each 0.7-s return drains the 0.3 s (0.5 x, under the 1-s
        floor) and nothing is logged or sounds; with no drain the misses add up to FACE_LOST on the 14th miss."""
        _, outs = run(ps.build_no_face_short_misses().frames)
        self.assertEqual(events(outs, "FACE_LOST"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))
        s = ps.build_no_face_short_misses(ps.no_drain_cfg())
        _, outs = run(s.frames, s.cfg)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t - 75.0, 13.0 + 0.1, delta=0.05)    # 13 misses of 0.3 s, then the 14th's first frame

    def test_the_drain_floor_bounds_the_delay_of_a_real_absence(self):
        """0.9 s out, 0.5 s back facing the road, then gone: the return drains 0.25 s (under the 1-s floor), so the
        alert comes 0.25 s later than with no drain, and never more than the floor later."""
        at = {}
        for name, cfg in (("default", None), ("none", ps.no_drain_cfg())):
            s = ps.build_no_face_miss_then_gone(cfg)
            _, outs = run(s.frames, s.cfg)
            f = events(outs, "FACE_LOST")
            self.assertEqual(len(f), 1)
            self.assertTrue(f[0].audible)
            at[name] = f[0].t
        self.assertAlmostEqual(at["none"] - 75.0, 0.9 + 0.5 + 3.0, delta=0.05)
        self.assertAlmostEqual(at["default"] - at["none"], 0.3, delta=0.05)    # 0.25 s, on the next 0.1-s frame
        self.assertLessEqual(at["default"] - at["none"], DmsConfig().quality.face_drain_below_s)

    def test_the_drain_needs_a_positive_or_zero_rate_and_floor(self):
        for key in ("face_drain_rate", "face_drain_below_s"):
            with self.subTest(key=key):
                cfg = DmsConfig()
                setattr(cfg.quality, key, -0.1)
                with self.assertRaises(ValueError):
                    cfg.validate()
                setattr(cfg.quality, key, 0.0)
                cfg.validate()

    def test_sunglasses_end_an_absence(self):
        """A driver in dark sunglasses (HEAD_ONLY throughout) facing the road ends an absence 1 s after the return,
        never calibrated (the usual pose from yaw_ema / pitch_ema) and calibrated."""
        for calibrated in (False, True):
            with self.subTest(calibrated=calibrated):
                s = ps.build_sunglasses_return(calibrated)
                _, outs = run(s.frames, s.cfg)
                self.assertTrue(all(o.quality in ("HEAD_ONLY", "LOST") for o in outs if o.t > (75.0 if calibrated else 10.0)))
                back = max(x.t for x in s.frames if not x.face) + 0.1
                f = events(outs, "FACE_LOST")
                self.assertEqual(len(f), 1)
                self.assertTrue(f[0].audible)
                self.assertAlmostEqual(self.stops(outs)[0] - back, 1.0, delta=0.15)

    def test_closed_eyes_on_return_hold_until_the_closure_rules_escalate(self):
        """The face back with the eyes closed after the alert: the no-face sound holds (not a return) until MICROSLEEP
        takes over; the absence was never ended (one FACE_LOST)."""
        _, outs = run(ps.build_return_eyes_closed_after_alert().frames)
        back = 75.0 + 8.0
        m = events(outs, "MICROSLEEP")
        self.assertTrue(m and m[0].audible)
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if back <= o.t < m[0].t))
        self.assertTrue(all(o.eyes_closed for o in outs if back + 0.05 <= o.t < m[0].t))
        self.assertEqual(next(o for o in outs if o.t >= m[0].t).sound, SOUND_CRITICAL)
        self.assertEqual(len(events(outs, "FACE_LOST")), 1)

    def test_open_eyes_looking_at_the_lap_end_the_absence(self):
        """The face back with open eyes looking at the lap: a return (the gaze rules take over); the sound stops 1 s
        after the return."""
        _, outs = run(ps.build_return_lap_open_eyes().frames)
        back = 75.0 + 8.0
        self.assertAlmostEqual(self.stops(outs)[0] - back, 1.0, delta=0.15)
        self.assertFalse(any(o.sound == SOUND_NO_FACE for o in outs if o.t >= back + 1.05))

    def test_a_run_after_a_stream_gap_counts_at_most_single_sample_s(self):
        """At 0.4 fps, an 8-s stream gap, then the face out of view: the first frame counts 0.5 s, the next 2.5 s each,
        so FACE_LOST on the third (0.5 + 2.5 + 2.5); the gap also restarts the "moving" hold (one value: 6 s), so
        that one is silent and an audible one follows."""
        s = ps.build_gap_then_lost(0.4)
        _, outs = run(s.frames)
        lost = [x.t for x in s.frames if not x.face]
        f = events(outs, "FACE_LOST")
        self.assertEqual([e.audible for e in f], [False, True])
        self.assertAlmostEqual(f[0].t, lost[2], delta=1e-9)
        self.assertAlmostEqual(f[0].value, 0.5 + 2.5 + 2.5, delta=1e-6)
        self.assertGreaterEqual(f[1].t - lost[0], 6.0)

    def test_d4_fires_on_an_off_road_frame_inside_a_flickering_absence(self):
        """A glance warning, then 60 % misses with off-road profile frames: D4 fires on the first in-view frame at its
        deadline, before the counted absence reaches 4 s."""
        _, outs = run(ps.build_d4_flicker().frames)
        lg, u = events(outs, "LONG_GLANCE"), events(outs, "UNRESPONSIVE")
        self.assertTrue(lg[0].audible)
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0].detail, "no_return")
        self.assertGreaterEqual(u[0].t, lg[0].t + 5.0 - 1e-9)
        at = next(o for o in outs if o.t >= lg[0].t + 5.0 and o.quality != "LOST")
        self.assertAlmostEqual(u[0].t, at.t, delta=1e-9)

    def test_d4_is_handed_over_in_a_full_absence(self):
        _, outs = run(ps.build_d4_full_absence().frames)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        f = events(outs, "FACE_LOST")
        self.assertTrue(f[0].audible)
        self.assertEqual(next(o for o in outs if o.t >= f[0].t).sound, SOUND_NO_FACE)


class TestNoFaceSlump(unittest.TestCase):
    """A slump out of view: the face lost within 0.6 s of a frame with the eyes closed for quality.slump_closure_s
    (0.3 s) or the head dropped and not turned aside; it escalates at quality.slump_escalate_s (9 s) while moving."""

    def test_bobbing_slumped_head_holds_and_escalates(self):
        """A slumped head bobbing into view for 0.7 s every 3 s, the eyes closed or unreadable: the bobs hold the clock,
        FACE_LOST at clock 4 s and UNRESPONSIVE no_return at clock 9 s."""
        for eyes in ("closed", "unreadable"):
            with self.subTest(eyes=eyes):
                s = ps.build_slump_bobbing(eyes, True)
                _, outs = run(s.frames)
                bobs = [o for o in outs if 75.4 < o.t < 98.5 and o.quality != "LOST"]
                self.assertTrue(bobs)
                if eyes == "closed":
                    self.assertTrue(all(o.eyes_closed for o in bobs[1:]))
                else:
                    self.assertTrue(all(o.quality == "HEAD_ONLY" for o in bobs))
                f, u = events(outs, "FACE_LOST"), events(outs, "UNRESPONSIVE")
                self.assertEqual(len(f), 1)
                self.assertAlmostEqual(f[0].t - 75.3, 3.0 + 1.6, delta=0.15)
                self.assertEqual(len(u), 1)
                self.assertEqual(u[0].detail, "no_return")
                self.assertAlmostEqual(u[0].value, 9.0, delta=0.15)
                self.assertAlmostEqual(u[0].t - 75.3, 9.0 + 2.0, delta=0.15)

    def test_bobbing_before_calibration_holds_but_needs_closed_eyes_to_be_a_slump(self):
        """Never calibrated: the bobbing head holds the clock (the usual pitch from pitch_ema), so the alert sounds from
        FACE_LOST to the final return without a break; with no head centre the dropped head is no slump signature, so
        nothing escalates (the closed-eyes half needs no calibration)."""
        for eyes in ("closed", "unreadable"):
            with self.subTest(eyes=eyes):
                s = ps.build_slump_bobbing(eyes, False)
                _, outs = run(s.frames, s.cfg)
                self.assertFalse(outs[-1].ready)
                f = events(outs, "FACE_LOST")
                self.assertEqual(len(f), 1)
                back = max(x.t for x in s.frames if not x.face) + 0.1 + 0.7      # the last bob, then the road
                self.assertEqual(TestNoFace.starts(outs), [f[0].t])
                self.assertAlmostEqual(TestNoFace.stops(outs)[0] - back, 1.0, delta=0.15)
                self.assertEqual(events(outs, "UNRESPONSIVE"), [])

    def test_a_blink_during_a_head_turn_is_not_a_slump(self):
        _, outs = run(ps.build_blink_turn_gone().frames)
        lost0 = next(o.t for o in outs if o.quality == "LOST")
        last = [o for o in outs if o.t < lost0][-1]
        self.assertTrue(last.eyes_closed)
        self.assertLess(last.closure_s, 0.3)
        self.assertTrue(events(outs, "FACE_LOST")[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertFalse(any(o.sound == SOUND_CRITICAL for o in outs))

    def test_a_closure_of_0_3_s_before_the_loss_is_a_slump(self):
        for build in (ps.build_slump_long_closure, ps.build_slump_sideways):
            with self.subTest(build=build.__name__):
                _, outs = run(build().frames)
                lost0 = next(o.t for o in outs if o.quality == "LOST")
                last = [o for o in outs if o.t < lost0][-1]
                self.assertTrue(last.eyes_closed)
                self.assertGreaterEqual(last.closure_s, 0.3)
                u = events(outs, "UNRESPONSIVE")
                self.assertEqual(len(u), 1)
                self.assertEqual(u[0].detail, "no_return")
                self.assertAlmostEqual(u[0].value, 9.0, delta=0.06)

    def test_the_escalation_has_its_own_key(self):
        """quality.slump_escalate_s moves the escalation, not quality.face_lost_s; it may not be below face_lost_s."""
        s = ps.build_slump_quick_drop()
        cfg = DmsConfig()
        cfg.quality.slump_escalate_s = 12.0
        _, outs = run(s.frames, cfg)
        self.assertAlmostEqual(events(outs, "UNRESPONSIVE")[0].value, 12.0, delta=0.15)
        cfg = DmsConfig()
        cfg.quality.face_lost_s = 6.0
        _, outs = run(s.frames, cfg)
        self.assertAlmostEqual(events(outs, "FACE_LOST")[0].value, 6.0, delta=0.15)
        self.assertAlmostEqual(events(outs, "UNRESPONSIVE")[0].value, 9.0, delta=0.15)
        cfg = DmsConfig()
        cfg.quality.slump_escalate_s = 3.0
        with self.assertRaises(ValueError):
            cfg.validate()


class TestNoFaceMoving(unittest.TestCase):
    """ "Moving" for the no-face rule starts once a known 10 km/h or more has held 3 s with three different readings,
    or 6 s whatever the readings; a GPS spike of one or two fixes while stopped never starts it; and its sound needs
    20 km/h (alert_ok)."""

    SPIKE_AT = 75.0 + 10.0 + 6.0          # the speed segments start here (6 s into the stopped absence)

    def test_spikes_of_one_or_two_fixes_stay_silent(self):
        for segs in ([(22.0, 1.0)], [(22.0, 2.9)], [(22.0, 1.0), (24.0, 1.7)]):
            with self.subTest(segs=segs):
                _, outs = run(ps.build_stopped_spike(segs).frames)
                f = events(outs, "FACE_LOST")
                self.assertEqual([e.audible for e in f], [False])
                self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_three_readings_over_3_s_or_one_held_6_s_start_it(self):
        for segs, after in (([(22.0, 1.0), (24.0, 1.0), (26.0, 1.5)], 3.0), ([(22.0, 7.0)], 6.0),
                            ([(10.0, 1.0), (12.0, 1.0), (15.0, 1.0), (18.0, 1.0), (21.0, 4.0)], 4.0)):
            with self.subTest(segs=segs):
                _, outs = run(ps.build_stopped_spike(segs).frames)
                f = events(outs, "FACE_LOST")
                self.assertEqual([e.audible for e in f], [False, True])
                self.assertAlmostEqual(f[1].t - self.SPIKE_AT, after, delta=1e-6)
                self.assertEqual(TestNoFace.starts(outs), [f[1].t])

    def test_moving_below_20_kmh_stays_silent(self):
        """Three readings over 3 s, or one held 7 s, at 12-16 km/h: moving, but below the warnings' gate."""
        for segs in ([(12.0, 1.0), (14.0, 1.0), (16.0, 1.5)], [(12.0, 7.0)]):
            with self.subTest(segs=segs):
                _, outs = run(ps.build_stopped_spike(segs).frames)
                self.assertEqual([e.audible for e in events(outs, "FACE_LOST")], [False])
                self.assertTrue(all(o.sound != SOUND_NO_FACE for o in outs))

    def test_jitter_around_10_kmh_never_starts_it(self):
        _, outs = run(ps.build_move_hold_flap().frames)
        self.assertEqual([e.audible for e in events(outs, "FACE_LOST")], [False])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_a_zero_hold_with_one_reading_starts_on_the_first_frame(self):
        """no_face_move_hold_s 0 and no_face_move_readings 1: the first known 20 km/h starts it."""
        cfg = DmsConfig()
        cfg.alerts.no_face_move_hold_s = 0.0
        cfg.alerts.no_face_move_readings = 1.0
        _, outs = run(ps.build_stopped_spike([(22.0, 1.0)]).frames, cfg)
        f = events(outs, "FACE_LOST")
        self.assertEqual([e.audible for e in f], [False, True])
        self.assertAlmostEqual(f[1].t, self.SPIKE_AT, delta=1e-9)

    def test_hold_keys_are_validated(self):
        for key, value in (("no_face_move_hold_s", -1.0), ("no_face_move_readings", 0.0), ("no_face_move_hold_max_s", 2.0)):
            with self.subTest(key=key):
                cfg = DmsConfig()
                setattr(cfg.alerts, key, value)
                with self.assertRaises(ValueError):
                    cfg.validate()


class TestNoFacePicture(unittest.TestCase):
    """A frame with no face found in a picture too dark or too bright (scene_luma below 20 or above 235) cannot be
    judged unless the loss showed the driver leaving (a turn, a fast turn, a dropped head, a 0.3-s closure), the face
    had been in view 2 s in a picture inside the limits (a covered or knocked camera), or a face was found and
    rejected: it holds the absence and never ends it."""

    def silent(self, outs):
        self.assertEqual(events(outs, "FACE_LOST"), [])
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_a_dark_or_saturated_picture_with_no_face_ever_is_silent(self):
        for luma in (10.0, 240.0):
            with self.subTest(luma=luma):
                _, outs = run(ps.build_no_face_dark_unseen(luma).frames)
                self.silent(outs)

    def test_a_fading_face_at_dusk_is_silent(self):
        _, outs = run(ps.build_no_face_dusk_fade().frames)
        self.silent(outs)

    def test_a_lens_covered_in_a_dark_cabin_is_silent(self):
        """The stated limit: the face facing the road in a picture at 15, then covered (at 2)."""
        _, outs = run(ps.build_no_face_cover(15.0, 2.0).frames)
        self.silent(outs)

    def test_a_turn_or_a_slump_in_a_dim_cabin_still_alerts(self):
        s = ps.build_no_face_dim_turn()
        _, outs = run(s.frames)
        lost0 = next(x.t for x in s.frames if not x.face)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t - lost0, 3.9, delta=0.05)
        _, outs = run(ps.build_no_face_dim_slump().frames)
        u = events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        self.assertAlmostEqual(u[0].value, 9.0, delta=0.06)

    def test_a_turn_in_a_dark_cabin_never_found_again_stops_after_the_dark_bound(self):
        """A shoulder check in a dim cabin, then the driver facing the road but not found again in the dark: the alert
        sounds at 4 s and the absence ends after quality.blind_turn_s (15 s) of dark frames with no face; then nothing
        sounds or is logged until the face is back."""
        s = ps.build_no_face_dim_turn_unfound()
        core = DmsCore()
        outs, clocks = [], []
        for x in s.frames:
            outs.append(core.step(x))
            clocks.append((x.t, core.face_gone_s))
        lost0 = next(x.t for x in s.frames if not x.face)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t - lost0, 3.9, delta=0.05)
        self.assertEqual(TestNoFace.starts(outs), [f[0].t])
        stop = TestNoFace.stops(outs)
        self.assertEqual(len(stop), 1)
        self.assertAlmostEqual(stop[0] - lost0, 15.0, delta=0.15)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        after = [g for t, g in clocks if t >= stop[0]]
        self.assertEqual(max(after), 0.0)                       # the absence ended and the dark frames hold it at 0

    def test_a_turn_seen_in_a_lit_frame_then_lost_in_the_dark_stops_after_the_dark_bound(self):
        """The face tracked in a picture inside the brightness limits (22, 25), a shoulder check, then no face found in
        a picture too dark (14, 18) for 60 s: the turn on the last view wins over a covered camera, so the alert stops
        15 s after the loss as when the face's own frames were dark."""
        for seen, dark in ((22.0, 14.0), (25.0, 18.0)):
            with self.subTest(seen=seen, dark=dark):
                s = ps.build_no_face_dim_turn_unfound(seen, dark)
                _, outs = run(s.frames)
                lost0 = next(x.t for x in s.frames if not x.face)
                f = events(outs, "FACE_LOST")
                self.assertEqual(len(f), 1)
                self.assertTrue(f[0].audible)
                self.assertAlmostEqual(f[0].t - lost0, 3.9, delta=0.05)
                stop = TestNoFace.stops(outs)
                self.assertEqual(len(stop), 1)
                self.assertAlmostEqual(stop[0] - lost0, 15.0, delta=0.15)
                self.assertFalse(any(o.sound for o in outs if o.t >= stop[0]))
                self.assertEqual(events(outs, "UNRESPONSIVE"), [])

    def test_a_slump_in_a_dark_cabin_is_not_bounded(self):
        """The dark bound is for a turn only: a slump out of view in a dim cabin for 40 s escalates at 9 s and its
        absence runs the whole 40 s."""
        s = ps.build_no_face_dim_slump(40.0)
        core = DmsCore()
        outs, clocks = [], []
        for x in s.frames:
            outs.append(core.step(x))
            clocks.append(core.face_gone_s)
        u = events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        self.assertAlmostEqual(u[0].value, 9.0, delta=0.06)
        self.assertAlmostEqual(max(clocks), 40.0, delta=0.2)

    def test_a_lens_covered_in_daylight_alerts_until_uncovered(self):
        s = ps.build_no_face_cover(120.0, 3.0)
        _, outs = run(s.frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t - 75.0, 3.9, delta=0.05)
        uncovered = 75.0 + 20.0
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < uncovered + 0.85))
        self.assertAlmostEqual(TestNoFace.stops(outs)[0] - uncovered, 1.0, delta=0.15)

    def test_a_slump_before_an_underpass_escalates(self):
        _, outs = run(ps.build_no_face_slump_then_dark().frames)
        u = events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        self.assertAlmostEqual(u[0].value, 9.0, delta=0.06)

    def test_streetlights_with_the_driver_gone(self):
        """2.5 s dark / 1.5 s lit, no face: an absence that began with a turn counts every frame (FACE_LOST at 4 s);
        one with no cause counts only the lit frames (the third lit stretch: 1.5 + 1.5 + 1.0 s)."""
        s = ps.build_no_face_streetlights(True)
        lost0 = next(x.t for x in s.frames if not x.face)
        _, outs = run(s.frames)
        self.assertAlmostEqual(events(outs, "FACE_LOST")[0].t - lost0, 3.9, delta=0.05)
        s = ps.build_no_face_streetlights(False)
        lost0 = next(x.t for x in s.frames if not x.face)
        _, outs = run(s.frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t - lost0, 2 * 4.0 + 2.5 + 0.9, delta=0.05)

    def test_streetlight_glimpses_of_a_present_driver_are_silent(self):
        _, outs = run(ps.build_no_face_streetlights_present().frames)
        self.silent(outs)

    def test_a_lit_road_onto_an_unlit_one_counts_as_a_cover(self):
        """The stated limit: the face tracked 2 s or more in a picture inside the limits and lost as it goes dark."""
        _, outs = run(ps.build_no_face_lit_to_unlit().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].t - 75.0, 3.9, delta=0.05)

    def test_a_sounding_alert_holds_through_a_dark_stretch(self):
        """No cause seen (the face last seen in the dark), counted in a lit picture: the alert sounds at 4 s; 10 s at
        8 hold it (the clock, the sound, no new FACE_LOST); lit again the clock goes on; it ends 1 s after the return."""
        s = ps.build_no_face_goes_dark()
        _, outs = run(s.frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        back = 75.0 + 8.0 + 10.0 + 5.0
        self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < back + 0.85))
        self.assertEqual(TestNoFace.starts(outs), [f[0].t])
        core = DmsCore()
        clocks = []
        for x in s.frames:
            core.step(x)
            clocks.append((x.t, core.face_gone_s, x.scene_luma))
        dark = [g for t, g, sl in clocks if sl == 8.0]
        self.assertEqual(min(dark), max(dark))                  # held through the dark frames
        self.assertAlmostEqual(dark[0], 8.0, delta=0.06)

    def test_a_flickering_dusk_picture_counts_only_the_judged_frames(self):
        s = ps.build_no_face_dusk_flicker()
        _, outs = run(s.frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].t - 75.0, 7.9, delta=0.05)

    def test_a_rejected_face_judges_a_dark_absence(self):
        s = ps.build_no_face_passenger_dark()
        _, outs = run(s.frames)
        other0 = next(o.t for o in outs if o.other_face)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].t - other0, 3.9, delta=0.05)

    def test_moving_off_in_the_dark_logs_the_audible_face_lost_with_the_sound(self):
        """A silent FACE_LOST in a lit picture while parked; then dark (held) and the car pulls away: the audible
        FACE_LOST is logged on the frame the sound starts, the clock held at 6 s."""
        _, outs = run(ps.build_no_face_dark_drive_off().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual([e.audible for e in f], [False, True])
        self.assertAlmostEqual(f[1].value, 6.0, delta=0.06)
        self.assertEqual(TestNoFace.starts(outs), [f[1].t])
        self.assertAlmostEqual(f[1].t - 16.0, 3.0, delta=1e-6)

    def test_an_unknown_scene_luma_never_holds(self):
        """NaN (the PC monitor, dataset replays): a dark stream with scene_luma unset counts as today."""
        s = ps.build_no_face_dark_unseen(10.0)
        for x in s.frames:
            x.scene_luma = math.nan
        _, outs = run(s.frames)
        self.assertEqual(len(events(outs, "FACE_LOST")), 1)

    def test_brightness_limits_are_validated(self):
        cfg = DmsConfig()
        cfg.quality.blind_luma_lo = 240.0
        with self.assertRaises(ValueError):
            cfg.validate()
        for key, value in (("blind_onset_s", 0.0), ("blind_cover_seen_s", -1.0), ("blind_turn_s", 3.9)):
            cfg = DmsConfig()
            setattr(cfg.quality, key, value)
            with self.assertRaises(ValueError):
                cfg.validate()


class TestVehicleContext(unittest.TestCase):
    """Speed context from the phone link (DashPal): known speed gates the distraction alerts with hysteresis,
    a known stop ends warnings and D4, the driver leaving stands a critical down, a parked start calibrates on
    the drive."""

    @staticmethod
    def ctx_run(speeds, dt=0.1):
        vc = VehicleContext(DmsConfig())
        out = []
        t = 0.0
        for v in speeds:
            s = vc.update(t, dt if t > 0 else 0.0, v, math.nan, math.nan)
            out.append((s.alert_ok, s.stopped))
            t += dt
        return out

    def test_alert_ok_hysteresis(self):
        nan = math.nan
        # rising from a stop: off until 20 km/h
        self.assertFalse(any(a for a, _ in self.ctx_run([0.0] * 10 + [17.0] * 50)))
        r = self.ctx_run([25.0] * 10 + [17.0] * 100)             # 15-20 km/h: stays on
        self.assertTrue(all(a for a, _ in r))
        r = self.ctx_run([25.0] * 10 + [12.0] * 30)              # below 15: off after 2 s (frame 29, +-1 for rounding)
        self.assertTrue(all(a for a, _ in r[:28]))
        self.assertFalse(any(a for a, _ in r[31:]))
        r = self.ctx_run([25.0] * 10 + [12.0] * 15 + [17.0] * 5 + [12.0] * 15)   # 1.5 s below, back above 15: reset
        self.assertTrue(all(a for a, _ in r))
        r = self.ctx_run([0.0] * 10 + [nan] * 10)                # no speed source: the assumed 50 km/h
        self.assertTrue(all(a for a, _ in r[10:]))

    def test_stopped_needs_a_known_speed(self):
        nan = math.nan
        r = self.ctx_run([60.0] * 10 + [5.0] * 40)
        self.assertFalse(any(s for _, s in r[:38]))              # 3 s below 10 km/h (frame 39, +-1 for rounding) ...
        self.assertTrue(all(s for _, s in r[41:]))
        cfg = DmsConfig()
        cfg.vehicle.assumed_speed_kmh = 0.0                      # even an assumed 0 is no known stop
        vc = VehicleContext(cfg)
        self.assertFalse(any(vc.update(0.1 * k, 0.1, nan, nan, nan).stopped for k in range(100)))

    def test_parked_look_at_known_0_sounds_only_the_criticals(self):
        """At a known stop a 10-s look at the phone is logged; the 7-s eye closure sounds from 3 s as SLEEP
        (critical alerts sound at any speed); camera only, everything sounds."""
        core, outs = run(ps.build_parked_look(0.0).frames)
        late = [e for e in events(outs) if e.t > 80.0]
        self.assertTrue(any(e.type.value == "LONG_GLANCE" for e in late))
        for e in late:
            if e.type.value in ("LONG_GLANCE", "VATS", "GLANCE", "MICROSLEEP", "FATIGUE_DROWSY"):
                self.assertFalse(e.audible, e)
        sleep = [e for e in late if e.type.value == "SLEEP"]
        unresp = [e for e in late if e.type.value == "UNRESPONSIVE" and e.detail == "eyes_closed"]
        self.assertEqual(len(sleep), 1)
        self.assertTrue(sleep[0].audible)
        self.assertEqual(len(unresp), 1)
        self.assertTrue(unresp[0].audible)
        self.assertLess(sleep[0].t, unresp[0].t)
        self.assertTrue(any(o.sound == SOUND_CRITICAL for o in outs))
        self.assertFalse(any(o.sound == SOUND_WARNING or o.chime for o in outs))
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t < sleep[0].t - 1e-6))
        core, outs = run(ps.build_parked_look(math.nan).frames)
        audible = {e.type.value for e in events(outs, audible=True)}
        self.assertTrue({"LONG_GLANCE", "UNRESPONSIVE", "MICROSLEEP"} <= audible)

    def test_link_drop_at_a_stop_holds_then_falls_back(self):
        """At a known stop a 4-s lap look is silent; the firmware holds the last speed 10 s after the link drops,
        then reports none: the camera-only policy (3.5-s budget) - the same look sounds."""
        core, outs = run(ps.build_stop_link_drop().frames)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertTrue(lg[0].audible)
        self.assertGreater(lg[0].t, 100.0)                         # the look after the fallback
        self.assertEqual([e for e in events(outs, audible=True) if e.t < 100.0], [])
        self.assertTrue(all(o.buffer_max_s == 3.5 for o in outs if o.t > 101.0))
        self.assertTrue(all(o.buffer_max_s == 6.0 for o in outs if 76.0 < o.t < 99.0))

    def test_stop_ends_a_warning_and_d4(self):
        """The car stops (known 0) during a distraction warning: 3 s later the warning stops and D4 never fires."""
        core, outs = run(ps.build_stop_during_warning().frames)
        lg = events(outs, "LONG_GLANCE")
        self.assertTrue(lg[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        stop_t = 75.0 + 4.0                                          # the speed is 0 from here
        self.assertTrue(any(o.sound == SOUND_WARNING for o in outs if stop_t < o.t < stop_t + 2.8))
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t > stop_t + 3.05))

    def test_hysteresis_in_a_drive(self):
        core, outs = run(ps.build_hysteresis().frames)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual([e.audible for e in lg], [True, False])   # 17 km/h after 60: on; after 12 km/h for 3 s: off

    def test_face_gone_at_known_0_stands_the_critical_down(self):
        """A microsleep at 60 km/h, then the car stops and the driver leaves: the critical stops (logged) after the
        face has been gone 30 s."""
        core, outs = run(ps.build_left_after_microsleep().frames)
        m, sd = events(outs, "MICROSLEEP"), events(outs, "CRITICAL_STAND_DOWN")
        self.assertTrue(m[0].audible)
        self.assertEqual(len(sd), 1)
        gone_t = m[0].t_start + 2.0                                  # the closure lasted 2 s
        self.assertAlmostEqual(sd[0].t - gone_t, 30.0, delta=0.15)
        self.assertEqual(sd[0].detail, "face_gone")
        self.assertAlmostEqual(sd[0].value, 30.0, delta=0.15)
        self.assertTrue(all(o.sound == SOUND_CRITICAL for o in outs if m[0].t <= o.t < sd[0].t))
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t >= sd[0].t))

    def test_face_gone_camera_only_is_silent(self):
        """Speed unknown (camera only): a silent FACE_LOST at 4 s, no escalation, nothing sounds."""
        core, outs = run(ps.build_face_gone(60.0, math.nan).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertFalse(f[0].audible)
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])
        self.assertEqual(events(outs, "CRITICAL_STAND_DOWN"), [])
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_face_gone_at_known_speed_sounds_the_no_face_alert(self):
        """Known 80 km/h: the no-face sound from 4 s until 1 s after the face is back - and silent 3 s after the
        speed becomes unknown 10 s in (the phone link dropped)."""
        for after in (None, math.nan):
            core, outs = run(ps.build_face_gone(60.0, 80.0, after=after).frames)
            f = events(outs, "FACE_LOST")
            self.assertEqual(len(f), 1, after)
            self.assertTrue(f[0].audible)
            self.assertEqual(events(outs, "UNRESPONSIVE"), [], after)
            self.assertEqual(events(outs, "CRITICAL_STAND_DOWN"), [], after)
            end = 75.0 + 60.0 + 1.0 if after is None else 75.0 + 10.0 + 3.0
            self.assertTrue(all(o.sound == SOUND_NO_FACE for o in outs if f[0].t <= o.t < end - 0.15), after)
            self.assertTrue(all(o.sound == SOUND_NONE for o in outs if o.t >= end + 0.15), after)

    def test_parked_start_calibrates_on_the_drive(self):
        """The face in view 90 s at a known 0 km/h: readiness waits for the drive (a Stage-1 pass on moving
        samples, not a head-only lock on the first moving frame)."""
        core, outs = run(ps.build_parked_start().frames)
        cal = events(outs, "CALIBRATED")
        self.assertEqual(len(cal), 1)
        self.assertNotEqual(cal[0].detail, "head")
        self.assertNotEqual(cal[0].detail, "tentative")
        self.assertGreaterEqual(cal[0].t - 90.0, 20.0)          # min_collect_s of moving samples


    def test_parked_start_closure_sounds_sleep(self):
        """Never driven, at a known 0 km/h: a 4-s eye closure is a silent MICROSLEEP, then an audible SLEEP (the
        baselines' first estimate is taken at any speed, and critical alerts sound at any speed)."""
        core, outs = run(ps.build_parked_start_closure().frames)
        m, s = events(outs, "MICROSLEEP"), events(outs, "SLEEP")
        self.assertEqual(len(m), 1)
        self.assertFalse(m[0].audible)
        self.assertEqual(len(s), 1)
        self.assertTrue(s[0].audible)
        self.assertFalse(outs[-1].ready)
        self.assertTrue(math.isfinite(core.calibration.state.ear_open))


class TestZoneLearning(unittest.TestCase):
    def test_mirror_cluster_recurring_within_the_trip(self):
        s = ps.build_mirror_learning()                  # driver-side mirror checks at (-40, -2) over 7 minutes
        core, outs = run(s.frames, s.cfg)
        evs = [e for o in outs for e in o.events if e.type.value == "ZONE_LEARNED"] + core.end_trip(s.end_t)
        self.assertTrue(any(e.detail == "DRIVER_MIRROR" for e in evs))
        z = core.zones.zones[core.zones.index_of("DRIVER_MIRROR")]
        self.assertEqual(z.shape, "ellipse")
        self.assertLess(math.hypot(z.yaw_c + 40.0, z.pitch_c + 2.0), 1.5)

    def test_zone_learning_ignores_fixations_at_a_stop(self):
        """10 driver-mirror glances after calibrating at 60 km/h: none is stored as a fixation at a known stop, all
        10 at 60 km/h or with no speed."""
        for speed, grown in ((0.0, 0), (60.0, 10), (math.nan, 10)):
            with self.subTest(speed=speed):
                s = ps.build_mirror_glances_at_speed(speed)
                core = DmsCore(s.cfg)
                n0 = None
                for x in s.frames:
                    if n0 is None and x.t >= 75.0 - 1e-9:
                        n0 = len(core.learner.fixations)
                    core.step(x)
                self.assertEqual(len(core.learner.fixations) - n0, grown)

    def test_nothing_carries_over_between_trips(self):
        core = DmsCore()
        run(ps.build_mirror_learning().frames, core=core)
        self.assertTrue(core.calibration.state.calibrated)
        core.reset()                                    # the next power-up
        cs = core.calibration.state
        self.assertEqual((cs.status, cs.has_centre), ("NONE", False))
        self.assertEqual(core.learner.fixations, [])
        self.assertTrue(all(z.shape != "ellipse" or z.name not in ("DRIVER_MIRROR",) for z in core.zones.zones))


class TestConfig(unittest.TestCase):
    def test_json_roundtrip_and_overrides(self):
        cfg = DmsConfig()
        cfg2 = DmsConfig.from_dict({"vehicle": {"driver_side": "RHD", "sensitivity": "high"},
                                    "distraction.buffer_highway_s": 3.5})
        self.assertEqual(cfg2.vehicle.driver_side, "RHD")
        self.assertEqual(cfg2.distraction.buffer_highway_s, 3.5)
        import json
        back = DmsConfig.from_dict(json.loads(cfg.to_json()))
        for (k1, v1), (k2, v2) in zip(back.numeric_items(), cfg.numeric_items()):
            self.assertEqual(k1, k2)
            self.assertTrue(v1 == v2 or (math.isnan(v1) and math.isnan(v2)), k1)
        with self.assertRaises(KeyError):
            DmsConfig.from_dict({"distraction.nope": 1})

    def test_rhd_mirrors_the_zones(self):
        s = ps.build_rhd()           # a passenger-side centre stack glance in RHD terms
        core, outs = run(s.frames, s.cfg)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertEqual(lg[0].detail, "CENTRE_STACK")


if __name__ == "__main__":
    unittest.main()
