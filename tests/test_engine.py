"""Rule-edge tests of dms-core (spec "Validation plan" stage 1: "Unit-test every rule edge: a
2.99 s vs 3.01 s glance, a 1.0 s mirror grace, blink hold-through, the looking-down gate")."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parity_streams as ps  # noqa: E402
from scenarios import Driver, events, run  # noqa: E402

from dms.alerts import SOUND_CHIME, SOUND_CRITICAL, SOUND_NONE, SOUND_WARNING  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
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


class TestDistraction(unittest.TestCase):
    def _glance(self, yaw, pitch, seconds, speed=60.0, head_share=0.5, cfg=None, **kw):
        s = ps.build_glance(yaw, pitch, seconds, speed=speed, head_share=head_share, cfg=cfg, **kw)
        core, outs = run(s.frames, s.cfg)
        return [e for e in events(outs, "LONG_GLANCE")], outs

    def test_3_s_budget_edges(self):
        self.assertEqual(self._glance(30, -25, 2.99)[0], [])
        hit = self._glance(30, -25, 3.01)[0]
        self.assertEqual(len(hit), 1)
        self.assertTrue(hit[0].audible)
        self.assertEqual(hit[0].detail, "CENTRE_STACK")

    def test_mirror_grace(self):
        self.assertEqual(self._glance(-45, 0, 3.99)[0], [])
        self.assertEqual(len(self._glance(-45, 0, 4.01)[0]), 1)

    def test_lap_drains_faster(self):
        self.assertEqual(self._glance(0, -40, 2.39)[0], [])
        self.assertEqual(len(self._glance(0, -40, 2.41)[0]), 1)

    def test_far_lateral_and_shoulder_check(self):
        cfg = ps.shoulder_cfg()      # an instantaneous synthetic turn is not a shoulder check here
        self.assertEqual(self._glance(-75, 0, 1.99, head_share=0.8, cfg=cfg)[0], [])
        self.assertEqual(len(self._glance(-75, 0, 2.01, head_share=0.8, cfg=cfg)[0]), 1)
        # a fast head turn into the far zone is a shoulder check: 1 s of grace first
        core, outs = run(ps.build_shoulder_check().frames)     # 0.1 s head swing at > 100 deg/s
        self.assertEqual(events(outs, "LONG_GLANCE"), [])

    def test_city_budget(self):
        self.assertEqual(self._glance(30, -25, 5.99, speed=35.0)[0], [])
        self.assertEqual(len(self._glance(30, -25, 6.01, speed=35.0)[0]), 1)

    def test_logging_only_below_20_kmh(self):
        hit, _ = self._glance(30, -25, 7.0, speed=15.0)
        self.assertEqual(len(hit), 1)
        self.assertFalse(hit[0].audible)

    def test_sensitivity_low_is_capped_at_addw(self):
        cfg = ps.low_sensitivity_cfg()
        self.assertEqual(self._glance(30, -25, 3.40, cfg=cfg)[0], [])
        self.assertEqual(len(self._glance(30, -25, 3.51, cfg=cfg)[0]), 1)      # 3 x 1.15 = 3.45 < ADDW 3.5

    def test_blink_hold_through(self):
        # a 0.3-s blink inside a glance does not end it; a blink on the road does not start one
        core, outs = run(ps.build_blink_hold_through().frames)
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)       # 1.8 + 0.3 + 1.0 = 3.1 s
        self.assertEqual(len(events(outs, "GLANCE")), 1)

    def test_short_return_does_not_end_the_glance(self):
        core, outs = run(ps.build_short_return().frames)      # 50 ms on the road: an artefact
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)

    def test_rearm_after_half_refill(self):
        core, outs = run(ps.build_rearm().frames)
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 2)

    def test_vats(self):
        core, outs = run(ps.build_vats().frames)
        v = events(outs, "VATS")
        self.assertEqual(len(v), 1)
        self.assertTrue(v[0].audible)
        self.assertEqual(events(outs, "LONG_GLANCE"), [])

    def test_mirrors_never_count_for_vats(self):
        core, outs = run(ps.build_mirrors_vats().frames)
        self.assertEqual(events(outs, "VATS"), [])

    def test_phone_pattern(self):
        core, outs = run(ps.build_phone_pattern().frames)
        p = events(outs, "PHONE_PATTERN")
        self.assertEqual(len(p), 1)
        self.assertTrue(p[0].audible)

    def test_d4_unresponsive_after_warning(self):
        core, outs = run(ps.build_glance_then_road(7.0, 3).frames)
        u = events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0].detail, "no_return")
        lg = events(outs, "LONG_GLANCE")[0]
        self.assertAlmostEqual(u[0].t - lg.t, 3.0, delta=0.05)

    def test_warning_stops_on_return(self):
        core, outs = run(ps.build_glance_then_road(3.5, 2).frames)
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
        core, outs = run(ps.build_look_back().frames)
        self.assertEqual(len(events(outs, "LOOK_BACK")), 1)
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)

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
        self.assertIn(u[0].detail, ("eyes_closed", "no_return"))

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
        s = ps.build_glance_then_road(3.5, 2, ps.shadow_cfg())
        core, outs = run(s.frames, s.cfg)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertTrue(lg[0].audible)
        self.assertTrue(all(o.sound == SOUND_NONE for o in outs))

    def test_repeated_distraction_advisory(self):
        core, outs = run(ps.build_repeated_distraction().frames)
        r = events(outs, "REPEATED_DISTRACTION")
        self.assertEqual(len(r), 1)
        self.assertTrue(any(o.chime for o in outs))

    def test_monitoring_limited_after_10_s(self):
        core, outs = run(ps.build_monitoring_limited().frames)
        m = events(outs, "MONITORING_LIMITED")
        self.assertEqual(len(m), 1)
        self.assertAlmostEqual(m[0].t - 75.0, 10.0, delta=0.1)
        self.assertEqual(len(events(outs, "MONITORING_RESTORED")), 1)

    def test_face_lost_edges(self):
        """A tracked face gone 3 s is a distraction warning (2.9 s is not)."""
        _, outs = run(ps.build_face_lost(2.9).frames)
        self.assertEqual(events(outs, "FACE_LOST"), [])
        _, outs = run(ps.build_face_lost(3.1).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].audible)
        self.assertAlmostEqual(f[0].t - 75.0, 3.0, delta=0.05)
        at = next(o for o in outs if any(e.type.value == "FACE_LOST" for e in o.events))
        self.assertEqual(at.sound, SOUND_WARNING)
        self.assertEqual(outs[-1].sound, SOUND_NONE)     # stops once the gaze is back on the road
        self.assertEqual(events(outs, "UNRESPONSIVE"), [])

    def test_face_lost_escalates_when_the_driver_stays_away(self):
        _, outs = run(ps.build_face_lost(10.0).frames)
        self.assertEqual(len(events(outs, "FACE_LOST")), 1)
        u = events(outs, "UNRESPONSIVE")
        self.assertEqual(len(u), 1)                      # D4: no road gaze 3 s after the warning
        self.assertEqual(u[0].detail, "no_return")
        self.assertAlmostEqual(u[0].t - 75.0, 6.0, delta=0.05)
        self.assertTrue(any(o.sound == SOUND_CRITICAL for o in outs))
        self.assertEqual(outs[-1].sound, SOUND_NONE)

    def test_face_lost_rearms_after_the_face_is_back(self):
        _, outs = run(ps.build_face_lost_rearm().frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 2)                      # the second loss came 2 s after the face's return
        self.assertAlmostEqual(f[1].t - f[0].t, 4 + 2 + 4 + 6 + 3.0 - 3.0, delta=0.1)

    def test_face_lost_needs_a_face_seen_for_a_while(self):
        _, outs = run(ps.build_face_lost_unarmed().frames)
        self.assertEqual(events(outs, "FACE_LOST"), [])

    def test_face_lost_at_low_frame_rates(self):
        """One missing frame proves at most timing.single_sample_s: at 1 fps the 4th missing frame
        fires (0.5 + 1 + 1 + 1 s), at 0.2 fps the 2nd (0.5 + 5 s)."""
        _, outs = run(ps.build_face_lost(8.0, fps=1.0).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].t - 75.0, 3.0, delta=0.01)
        _, outs = run(ps.build_face_lost(20.0, fps=0.2).frames)
        f = events(outs, "FACE_LOST")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].t - 75.0, 5.0, delta=0.01)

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


class TestZoneLearning(unittest.TestCase):
    def test_mirror_cluster_recurring_within_the_trip(self):
        s = ps.build_mirror_learning()                  # driver-side mirror checks at (-40, -2) over 7 minutes
        core, outs = run(s.frames, s.cfg)
        evs = [e for o in outs for e in o.events if e.type.value == "ZONE_LEARNED"] + core.end_trip(s.end_t)
        self.assertTrue(any(e.detail == "DRIVER_MIRROR" for e in evs))
        z = core.zones.zones[core.zones.index_of("DRIVER_MIRROR")]
        self.assertEqual(z.shape, "ellipse")
        self.assertLess(math.hypot(z.yaw_c + 40.0, z.pitch_c + 2.0), 1.5)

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
