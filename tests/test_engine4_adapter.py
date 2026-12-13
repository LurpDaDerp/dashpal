"""dms output adapter and system rules: BLE event ids / tiers / detail codes / audible, sounds and critical escalation, the
unresponsive escalations, start-up, camera stall, mount shift, a face out of view (no alert, with or without a live phone),
the critical stand-down, eyes_closed per frame, the aim watch (its 'no_face' part included) and STATUS."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine4_synth import Driver, Seg, calibrated_driver, events, run  # noqa: E402

from dms import config as C  # noqa: E402
from dms import events as E  # noqa: E402
from dms import geometry as G  # noqa: E402
from dms.decision import DecisionLayer  # noqa: E402
from dms.engine import Engine  # noqa: E402
from dms.frame import Context, Frame  # noqa: E402


def types(evs):
    return [e.type for e in evs]


class EventVocabulary(unittest.TestCase):
    def test_frozen_ids(self):
        self.assertEqual(len(E.EVENT_NAMES), 33)
        for name, i in (("MICROSLEEP", 0), ("SLEEP", 1), ("UNRESPONSIVE", 2), ("LONG_GLANCE", 3), ("VATS", 4), ("FACE_LOST", 5),
                        ("FATIGUE_DROWSY", 6), ("MONITORING_LIMITED", 11), ("GLANCE", 12), ("YAWN", 14), ("CALIBRATED", 20),
                        ("CAMERA_BUMP", 23), ("RECENTRED", 25), ("MONITORING_RESTORED", 29), ("CRITICAL_STAND_DOWN", 31), ("CAMERA_AIM", 32)):
            self.assertEqual(E.EV[name], i)

    def test_ble_record(self):
        e = E.Event("UNRESPONSIVE", 12.3456, 10.0, value=2.34, detail="no_return", audible=True)
        r = e.ble_record()
        self.assertEqual(r, dict(ev=2, tier_aud=3 | 0x80, detail=1, t_ms=12346, dur_ds=23, value_x10=23))
        self.assertEqual(E.Event("CRITICAL_STAND_DOWN", 1, 0, detail="face_gone").ble_record()["detail"], 5)
        self.assertEqual(E.Event("UNRESPONSIVE", 1, 0, detail="eyes_closed").detail_code, 2)
        self.assertEqual(E.Event("UNRESPONSIVE", 1, 0, detail="no_return_critical").detail_code, 3)
        self.assertEqual(E.Event("LONG_GLANCE", 1, 0, detail="left").detail_code, 0)
        self.assertEqual(E.Event("CAMERA_AIM", 1, 0).tier, 1)
        self.assertEqual(E.Event("FATIGUE_DROWSY", 1, 0).tier, 1)
        self.assertEqual(E.Event("GLANCE", 1, 0).tier, 0)


class DistractionAndUnresponsive(unittest.TestCase):
    def test_long_glance_warning_sound_stops_on_return(self):
        # yaw 40 model deg = 57.8 true deg: the glance limit is 2.08 s, the no-return escalation 2.78 s after the warning
        d = calibrated_driver(segs=[Seg(5), Seg(4.0, yaw=40), Seg(3)])
        outs = run(Engine(), d.frames())
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertTrue(lg[0].audible)
        self.assertEqual(lg[0].tier, 2)
        i0 = next(i for i, o in enumerate(outs) if lg[0] in o.events)
        self.assertEqual(outs[i0].sound, E.SOUND_WARNING)
        self.assertEqual(outs[-1].sound, E.SOUND_NONE)
        self.assertEqual(types([e for e in events(outs) if e.type == "UNRESPONSIVE"]), [])

    def test_no_return_after_warning_escalates(self):
        # the no-return timer runs at 1.5 / T: clamp(2.0 x T / 1.5, 2, 3) = 2.78 s after the warning for T = 2.08 s (57.8 true deg)
        d = calibrated_driver(segs=[Seg(5), Seg(8.0, yaw=40), Seg(3)])
        outs = run(Engine(), d.frames())
        lg = events(outs, "LONG_GLANCE")[0]
        un = events(outs, "UNRESPONSIVE")
        self.assertEqual(len(un), 1)
        self.assertEqual(un[0].detail_code, 1)
        self.assertTrue(un[0].audible)
        T = DecisionLayer(C.load()["decision"]).channel_limit_s(40.0 / 13.84, 40.0 / 13.84, 0.0, (20.0, 20.0, 15.0, 15.0))
        self.assertAlmostEqual(un[0].t - lg.t, 2.0 * T / 1.5, delta=0.07)
        i0 = next(i for i, o in enumerate(outs) if un[0] in o.events)
        self.assertEqual(outs[i0].sound, E.SOUND_CRITICAL)

    def test_no_return_critical_level_steps_every_1_5s(self):
        d = calibrated_driver(segs=[Seg(5), Seg(20.0, yaw=40)])
        outs = run(Engine(), d.frames())
        un = events(outs, "UNRESPONSIVE")[0]
        lv = {round(o.t - un.t, 2): o.critical_level for o in outs if o.t >= un.t and o.sound == E.SOUND_CRITICAL}
        get = lambda dt: lv[min(lv, key=lambda k: abs(k - dt))]  # noqa: E731
        self.assertEqual([get(0.5), get(1.8), get(3.3), get(4.8), get(9.0)], [0, 1, 2, 3, 3])

    def test_speed_gate_makes_warning_silent_free(self):
        # calibrated at 60 km/h (the calibration learns only at 20 km/h or more), then 10 km/h
        d = calibrated_driver(segs=[Seg(5, speed_kmh=10), Seg(6.0, yaw=40, speed_kmh=10), Seg(3, speed_kmh=10)], speed_kmh=60)
        outs = run(Engine(), d.frames())
        self.assertEqual(events(outs, "LONG_GLANCE"), [])
        self.assertEqual(len(events(outs, "GLANCE")), 1)

    def test_glance_tier_at_30kmh_is_3_5s(self):
        d = calibrated_driver(segs=[Seg(5, speed_kmh=30), Seg(3.2, yaw=40, speed_kmh=30), Seg(3, speed_kmh=30)], speed_kmh=30)
        self.assertEqual(events(run(Engine(), d.frames()), "LONG_GLANCE"), [])
        d = calibrated_driver(segs=[Seg(5, speed_kmh=60), Seg(3.2, yaw=40, speed_kmh=60), Seg(3, speed_kmh=60)], speed_kmh=60)
        self.assertEqual(len(events(run(Engine(), d.frames()), "LONG_GLANCE")), 1)

    def test_muted_keeps_audible(self):
        d = calibrated_driver(segs=[Seg(5), Seg(5.0, yaw=40), Seg(3)])
        eng = Engine()
        outs = [eng.step(fr, Context(muted=True)) for fr, _ in d.frames()]
        lg = events(outs, "LONG_GLANCE")
        self.assertTrue(lg[0].audible)
        self.assertTrue(all(o.sound == E.SOUND_NONE for o in outs))


class ClosureCriticals(unittest.TestCase):
    def test_microsleep_critical_and_clear(self):
        d = calibrated_driver(segs=[Seg(5), Seg(2.0, closed=True), Seg(4)])
        outs = run(Engine(), d.frames())
        ms = events(outs, "MICROSLEEP")
        self.assertEqual(len(ms), 1)
        self.assertTrue(ms[0].audible)
        self.assertEqual(outs[-1].sound, E.SOUND_NONE)
        self.assertTrue(any(o.sound == E.SOUND_CRITICAL for o in outs))

    def test_eyes_closed_6s_unresponsive_detail_2(self):
        d = calibrated_driver(segs=[Seg(5), Seg(7.0, closed=True), Seg(3)])
        un = events(run(Engine(), d.frames()), "UNRESPONSIVE")
        self.assertEqual([e.detail_code for e in un], [2])

    def test_no_return_after_critical_detail_3(self):
        # a microsleep, then eyes open but the gaze stays off the road for 4 s
        d = calibrated_driver(segs=[Seg(5), Seg(2.0, closed=True), Seg(4.0, yaw=45, blinks=False), Seg(3)])
        un = events(run(Engine(), d.frames()), "UNRESPONSIVE")
        self.assertIn(3, [e.detail_code for e in un])

    def test_microsleep_audible_follows_today_speed_gate(self):
        d = calibrated_driver(segs=[Seg(5, speed_kmh=5), Seg(2.0, closed=True, speed_kmh=5), Seg(3, speed_kmh=5)], speed_kmh=5)
        ms = events(run(Engine(), d.frames()), "MICROSLEEP")
        self.assertEqual(len(ms), 1)
        self.assertFalse(ms[0].audible)
        d = calibrated_driver(segs=[Seg(5, speed_kmh=5), Seg(3.5, closed=True, speed_kmh=5), Seg(3, speed_kmh=5)], speed_kmh=5)
        sl = events(run(Engine(), d.frames()), "SLEEP")
        self.assertTrue(sl[0].audible)                 # SLEEP sounds at any speed

    def test_eyes_closed_per_frame(self):
        d = calibrated_driver(segs=[Seg(2), Seg(1.0, closed=True), Seg(1.0, face=False)], warm_s=5)
        outs = run(Engine(), d.frames())
        self.assertEqual(outs[-1].eyes_closed, -1)
        self.assertIn(1, [o.eyes_closed for o in outs])
        self.assertEqual(outs[60].eyes_closed, 0)


class Startup(unittest.TestCase):
    def test_no_distraction_before_provisional_centre(self):
        d = Driver(segs=[Seg(10), Seg(6.0, yaw=40), Seg(10)])
        outs = run(Engine(), d.frames())
        self.assertEqual(events(outs, "LONG_GLANCE"), [])
        self.assertTrue(all(o.status == E.ST_CALIBRATING for o in outs if o.quality != "lost"))

    def test_microsleep_waits_for_arming_before_ready(self):
        # closure alerts are armed only once the open-eye level rests on 30 s of samples: a closure 15 s into the trip is
        # tracked (eyes_closed) but raises nothing
        d = Driver(segs=[Seg(15), Seg(2.0, closed=True), Seg(3)])
        outs = run(Engine(), d.frames())
        self.assertEqual(events(outs, "MICROSLEEP"), [])
        self.assertIn(1, [o.eyes_closed for o in outs])
        self.assertFalse(outs[-1].calibrated)

    def test_microsleep_audible_before_ready_when_armed(self):
        # the pre-ready audibility rule itself is unchanged: with arming off a microsleep before calibration sounds
        cfg = C.load()
        cfg["drowsy"]["arm_level_s"] = None
        d = Driver(segs=[Seg(15), Seg(2.0, closed=True), Seg(3)])
        outs = run(Engine(cfg), d.frames())
        ms = events(outs, "MICROSLEEP")
        self.assertEqual(len(ms), 1)
        self.assertTrue(ms[0].audible)
        self.assertFalse(outs[-1].calibrated)

    def test_calibrated_after_30s_face_time(self):
        d = Driver(segs=[Seg(10), Seg(5.0, face=False), Seg(25)])
        outs = run(Engine(), d.frames())
        cal = events(outs, "CALIBRATED")
        self.assertEqual(len(cal), 1)
        self.assertGreaterEqual(cal[0].t, 35.0)
        self.assertEqual(outs[-1].status, E.ST_MONITORING)

    def test_face_out_of_view_before_ready_raises_nothing(self):
        d = Driver(segs=[Seg(10, speed_kmh=40, phone_live=1), Seg(6.0, face=False, speed_kmh=41, phone_live=1)])
        outs = run(Engine(), d.frames())
        self.assertEqual(events(outs, "FACE_LOST"), [])
        self.assertTrue(all(o.sound == E.SOUND_NONE for o in outs))


def moving(n_s, fps=15, base=40.0):
    """Varying phone speeds (different readings), so the no-face 'moving' rule can start."""
    return [base + (k % 7) * 0.3 for k in range(int(n_s * fps))]


class FaceOutOfView(unittest.TestCase):
    """A face out of view raises no alert: no FACE_LOST (id 5 reserved) and no no-face sound (SOUND_NO_FACE 4 reserved), with
    or without a live phone reporting the car moving. STATUS says no face."""

    def _stream(self, phone_live, segs=None):
        d = calibrated_driver(segs=segs or [Seg(10), Seg(8.0, face=False)])
        fr = d.frames()
        sp = moving(len(fr) / 15)
        return [(f, Context(speed_kmh=sp[i], phone_live=phone_live)) for i, (f, _) in enumerate(fr)]

    def _no_alert(self, outs):
        self.assertEqual([e for e in events(outs) if e.id == E.EV["FACE_LOST"]], [])
        self.assertTrue(all(o.sound != E.SOUND_NO_FACE for o in outs))

    def test_no_alert_with_live_phone_moving(self):
        outs = run(Engine(), self._stream(1.0))
        self._no_alert(outs)
        self.assertEqual(outs[-1].sound, E.SOUND_NONE)
        self.assertEqual(outs[-1].status, E.ST_NO_FACE)

    def test_no_alert_without_phone(self):
        outs = run(Engine(), self._stream(0.0))
        self._no_alert(outs)
        self.assertEqual(outs[-1].status, E.ST_NO_FACE)

    def test_face_leaving_during_a_glance_warning(self):
        # the warning keeps its own rules out of view: no gaze return within 3 s escalates to UNRESPONSIVE no_return
        outs = run(Engine(), self._stream(1.0, segs=[Seg(5), Seg(6.0, yaw=40), Seg(12.0, face=False)]))
        self._no_alert(outs)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertTrue(lg[0].audible)
        t_lost = next(o.t for o in outs if o.status == E.ST_NO_FACE)
        self.assertTrue(any(o.sound == E.SOUND_WARNING and o.t > t_lost for o in outs))
        un = events(outs, "UNRESPONSIVE")
        self.assertEqual([e.detail for e in un], ["no_return"])
        self.assertEqual(outs[-1].sound, E.SOUND_CRITICAL)

    def test_critical_stand_down_after_30s_face_gone(self):
        d = calibrated_driver(segs=[Seg(5), Seg(2.0, closed=True), Seg(35.0, face=False)])
        outs = run(Engine(), d.frames())
        sd = events(outs, "CRITICAL_STAND_DOWN")
        self.assertEqual(len(sd), 1)
        self.assertEqual(sd[0].detail_code, 5)
        self.assertEqual(sd[0].tier, 0)
        self.assertEqual(outs[-1].sound, E.SOUND_NONE)


class CameraStall(unittest.TestCase):
    def test_stall_reports_camera_error_and_resumes_cleanly(self):
        d = calibrated_driver(segs=[Seg(5), Seg(4.0, yaw=40)])
        eng = Engine()
        outs = run(eng, d.frames())
        self.assertEqual(outs[-1].sound, E.SOUND_WARNING)
        t = outs[-1].t
        o1 = eng.tick(t + 0.5)
        self.assertEqual(o1.status, E.ST_MONITORING)
        o2 = eng.tick(t + 1.0)
        self.assertEqual(o2.status, E.ST_CAMERA_ERROR)
        self.assertFalse(o2.camera_ok)
        self.assertEqual(o2.sound, E.SOUND_NONE)
        # frames come back, the driver looks at the road: the gap ended the glance, no new warning
        d2 = Driver(segs=[Seg(3)])
        outs2 = [eng.step(Frame(**{**f.__dict__, "t": f.t + t + 3.0}), c) for f, c in d2.frames()]
        self.assertEqual(events(outs2, "LONG_GLANCE"), [])
        self.assertEqual(outs2[-1].status, E.ST_MONITORING)

    def test_booting_and_paused(self):
        eng = Engine()
        fr, _ = Driver(segs=[Seg(0.2)]).frames()[0]
        self.assertEqual(eng.step(fr, Context(link_up=False)).status, E.ST_BOOTING)
        fr2, _ = Driver(segs=[Seg(0.4)]).frames()[-1]
        self.assertEqual(eng.step(fr2, Context(paused=True)).status, E.ST_PAUSED)


class MountShift(unittest.TestCase):
    def test_camera_bump_recentres(self):
        d = calibrated_driver(segs=[Seg(60), Seg(60)], warm_s=40)
        d.bump = G.rot_y(9.0)
        d.bump_at_s = 70.0
        outs = run(Engine(), d.frames())
        bump = events(outs, "CAMERA_BUMP")
        self.assertEqual(len(bump), 1)
        self.assertGreater(bump[0].t, 70.0)
        self.assertLess(bump[0].t, 100.0)
        self.assertIn("RECENTRED", types(events(outs)))
        self.assertEqual(events(outs, "LONG_GLANCE"), [])

    def test_stare_without_mount_evidence_is_not_a_bump(self):
        d = calibrated_driver(segs=[Seg(160), Seg(30.0, yaw=12)], warm_s=40)
        self.assertEqual(events(run(Engine(), d.frames()), "CAMERA_BUMP"), [])


class AimWatch(unittest.TestCase):
    def test_bad_placement_raises_camera_aim_and_limited(self):
        d = calibrated_driver(segs=[Seg(130)], warm_s=5)
        eng = Engine()
        outs = []
        for f, c in d.frames():
            f.iod_px = 30.0                # 0.047 frame widths: below the size ramp's bad end
            outs.append(eng.step(f, c))
        aim = events(outs, "CAMERA_AIM")
        self.assertEqual(len(aim), 1)
        self.assertEqual(aim[0].detail, "size")
        self.assertTrue(aim[0].audible)
        self.assertEqual(outs[-1].aim_state, 2)
        self.assertEqual(outs[-1].status, E.ST_LIMITED)

    def test_good_placement_sets_state_1(self):
        outs = run(Engine(), calibrated_driver(segs=[Seg(130)], warm_s=5).frames())
        self.assertEqual(outs[-1].aim_state, 1)
        self.assertEqual(events(outs, "CAMERA_AIM"), [])

    def test_face_out_of_view_at_speed_raises_camera_aim_no_face(self):
        # the runtime's face-lost condition while a live phone reports the car moving counts as bad placement
        d = calibrated_driver(segs=[Seg(130, face=False, speed_kmh=40.0, phone_live=1.0)], speed_kmh=40.0, phone_live=1.0, fps=10.0)
        outs = run(Engine(), d.frames())
        aim = events(outs, "CAMERA_AIM")
        self.assertEqual(len(aim), 1)
        self.assertEqual(aim[0].detail, "no_face")
        self.assertTrue(aim[0].audible)
        self.assertEqual(outs[-1].aim_state, 2)
        self.assertEqual(events(outs, "FACE_LOST"), [])
        self.assertTrue(all(o.sound == E.SOUND_NONE for o in outs))
        self.assertEqual(outs[-1].status, E.ST_NO_FACE)

    def test_face_out_of_view_counts_only_moving_ready_and_gated(self):
        cases = {
            "no live phone": calibrated_driver(segs=[Seg(130, face=False, speed_kmh=40.0, phone_live=0.0)], speed_kmh=40.0,
                                               phone_live=0.0, fps=10.0),
            "stopped": calibrated_driver(segs=[Seg(130, face=False, speed_kmh=5.0, phone_live=1.0)], speed_kmh=5.0, phone_live=1.0,
                                         fps=10.0),
            "moving, speed gate closed": calibrated_driver(segs=[Seg(130, face=False, speed_kmh=12.0, phone_live=1.0)],
                                                           speed_kmh=12.0, phone_live=1.0, fps=10.0),
            "not calibrated": Driver(fps=10.0, segs=[Seg(5, speed_kmh=40.0, phone_live=1.0),
                                                     Seg(130, face=False, speed_kmh=40.0, phone_live=1.0)]),
        }
        for name, d in cases.items():
            with self.subTest(name):
                outs = run(Engine(), d.frames())
                self.assertEqual(events(outs, "CAMERA_AIM"), [])
                self.assertNotEqual(outs[-1].aim_state, 2)


class HeadOnly(unittest.TestCase):
    def test_limited_and_restored(self):
        d = calibrated_driver(segs=[Seg(5), Seg(4.0, eyes_ok=(False, False)), Seg(4)])
        outs = run(Engine(), d.frames())
        self.assertEqual(types([e for e in events(outs) if e.type.startswith("MONITORING")]), ["MONITORING_LIMITED", "MONITORING_RESTORED"])
        self.assertFalse(events(outs, "MONITORING_LIMITED")[0].audible)
        self.assertTrue(all(o.status == E.ST_MONITORING for o in outs[-60:]))


class ConfigFile(unittest.TestCase):
    def test_units_in_key_names_and_sources(self):
        cfg = C.load()
        unitless = {"version", "ladder", "one_eye_policy", "face_lost_rule", "lost_motion_mode", "extrap_to", "lost_continue", "fusion",
                    "lid_closed_frac", "lid_q", "lid_min_samples", "roll_comp", "estimator", "sample_weight", "gate", "refine", "shift",
                    "ray_frac", "gap_check", "still_gate", "prior", "boundary", "gain", "noise_z", "hyst_frac", "drive_side",
                    "up_driver_side_cabin", "single", "single_glance_by_speed", "vats", "vats_include_mirror", "speed_gate", "source", "q",
                    "min_samples", "close_on", "close_off", "perclos_z", "min_usable_frac", "suspend_look_down", "suspend_head_down",
                    "suspend_non_frontal", "perclos_advisory", "perclos_advisory_limit", "perclos_advisory_limit_yawn", "yawn_support_count",
                    "yawn_mar", "perclos_alert", "perclos_limit", "critical_levels", "no_face_move_readings", "shadow_mode",
                    "watch_bad_score", "watch_ok_score", "limited_aim_state", "resid_max", "unresponsive_suspended", "perclos_skip_suspended",
                    "head_fallback", "relearn_on_recalibration", "median_frames", "head_fallback_handover_recent",
                    "head_fallback_handover_agree", "closure_holds_offroad", "head_down_onset_only", "look_down_unreadable",
                    "sample_grid", "head_drop_min_samples", "look_down_open_z", "clip_shrink_ratio", "clip_worsen_frames", "level_share", "level_margin",
                    "glance_curve", "vats_min_r", "down_fused", "down_lid_z0", "down_lid_zcap", "away_latch", "away_leak", "lost_ray_frac",
                    "pitch_comp_slope", "pitch_comp_kmin", "degraded_reset_on_lost", "no_return_restart"}
        suffixes = ("_s", "_deg", "_dps", "_kmh", "_px", "_iod", "_frac", "_box")
        covered, prefixes = set(), set()
        for sk in cfg["sources"]:
            if "." not in sk:
                continue
            sec, rest = sk.split(".", 1)
            for k in rest.split(","):
                k = k.strip()
                (prefixes.add((sec, k[:-1])) if k.endswith("*") else covered.add((sec, k)))
        for sec in C.SECTIONS:
            for k in cfg[sec]:
                self.assertTrue(k.endswith(suffixes) or k in unitless, f"{sec}.{k}: no unit suffix and not listed as dimensionless")
                ok = (sec, k) in covered or any(sec == ps and k.startswith(pp) for ps, pp in prefixes)
                self.assertTrue(ok, f"{sec}.{k}: no entry in the sources block")

    def test_reference_mode_switches(self):
        r = C.reference_mode()
        self.assertEqual(r["calibration"]["refine"], "centroid")
        self.assertFalse(r["decision"]["single_glance_by_speed"])
        self.assertEqual(r["drowsy"]["microsleep_s"], 1.0)
        self.assertFalse(r["drowsy"]["suspend_head_down"])


if __name__ == "__main__":
    unittest.main()
