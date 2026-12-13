"""dms robustness rules: tick() between frames (no repeated events), pause is not a camera stall, the engine-boundary time
rule (non-increasing or non-finite times are dropped without touching state), gaze model on every second frame (FRAME bit
10), FRAME range checks, the speed context of this frame for `audible`, the alert machine's return timing, gated glance
timing, the calibrator's face time under the still gate, and the BLE event record against the frozen C encoder."""
from __future__ import annotations

import ctypes
import dataclasses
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
from dms.alerts import AlertMachine  # noqa: E402
from dms.calibration import Calibrator  # noqa: E402
from dms.decision import DecisionLayer, FrameIn  # noqa: E402
from dms.engine import Engine  # noqa: E402
from dms.frame import F_GAZE, F_GAZE_RAN, F_LID, F_R_DROWSY, Context, Frame  # noqa: E402


def shifted(fr, dt):
    return dataclasses.replace(fr, t=fr.t + dt)


class TickBetweenFrames(unittest.TestCase):
    def test_tick_before_stall_sends_nothing_twice(self):
        eng = Engine()
        stream = Driver(segs=[Seg(31)]).frames()
        cal_out = None
        for fr, ctx in stream:
            o = eng.step(fr, ctx)
            if [e for e in o.events if e.type == "CALIBRATED"]:
                cal_out = o
                break
        self.assertIsNotNone(cal_out)
        o2 = eng.tick(cal_out.t + 0.4)
        self.assertIsNot(o2, cal_out)
        self.assertEqual(o2.events, [])
        self.assertFalse(o2.chime)
        self.assertAlmostEqual(o2.t, cal_out.t + 0.4)
        self.assertEqual(o2.status, E.ST_MONITORING)
        self.assertTrue(o2.camera_ok)
        self.assertEqual(cal_out.events[0].type, "CALIBRATED")        # the step's own output is untouched

    def test_tick_keeps_critical_level_clock(self):
        d = calibrated_driver(segs=[Seg(5), Seg(1.8, closed=True)])
        eng = Engine()
        outs = run(eng, d.frames())
        self.assertEqual(outs[-1].sound, E.SOUND_CRITICAL)
        t = outs[-1].t
        o = eng.tick(t + 0.5)
        self.assertEqual(o.events, [])
        self.assertEqual(o.critical_level, eng.adapter.critical_level_at(t + 0.5))


class Pause(unittest.TestCase):
    def test_pause_is_not_a_camera_stall(self):
        eng = Engine()
        outs = run(eng, calibrated_driver(segs=[Seg(2)]).frames())
        t = outs[-1].t
        for dt in (0.5, 1.0, 3.0, 10.0):
            o = eng.tick(t + dt, Context(paused=True))
            self.assertEqual(o.status, E.ST_PAUSED, dt)
            self.assertTrue(o.camera_ok, dt)
        # the pause ends at t + 10: the stall clock restarts there
        o = eng.tick(t + 10.5)
        self.assertNotEqual(o.status, E.ST_CAMERA_ERROR)
        self.assertTrue(o.camera_ok)
        o = eng.tick(t + 11.0)
        self.assertEqual(o.status, E.ST_CAMERA_ERROR)
        self.assertFalse(o.camera_ok)

    def test_pause_stops_the_warning(self):
        eng = Engine()
        outs = run(eng, calibrated_driver(segs=[Seg(5), Seg(4.0, yaw=40)]).frames())
        self.assertEqual(outs[-1].sound, E.SOUND_WARNING)
        o = eng.tick(outs[-1].t + 0.2, Context(paused=True))
        self.assertEqual(o.status, E.ST_PAUSED)
        self.assertEqual(o.sound, E.SOUND_NONE)

    def test_no_stall_right_after_start(self):
        eng = Engine()
        self.assertEqual(eng.tick(100.0).status, E.ST_NO_FACE)
        self.assertEqual(eng.tick(100.5).status, E.ST_NO_FACE)
        self.assertEqual(eng.tick(101.0).status, E.ST_CAMERA_ERROR)


class TimeRule(unittest.TestCase):
    def _clean(self):
        return calibrated_driver(segs=[Seg(5), Seg(4.0, yaw=40), Seg(5), Seg(2.0, closed=True), Seg(3)]).frames()

    def _summary(self, outs):
        return [(e.type, round(e.t, 6), round(e.t_start, 6), e.detail) for o in outs for e in o.events]

    def test_bad_times_are_dropped_without_touching_state(self):
        clean = self._clean()
        ref = self._summary(run(Engine(), clean))
        for name, bad_t in (("equal", 0.0), ("2 ms back", -0.002), ("50 ms back", -0.05), ("2 s back", -2.0), ("NaN", math.nan),
                            ("inf", math.inf)):
            with self.subTest(name):
                eng = Engine()
                outs = []
                for k, (fr, ctx) in enumerate(clean):
                    outs.append(eng.step(fr, ctx))
                    if k in (300, 700, 760):        # during calibration, the glance, the closure
                        t_bad = bad_t if not math.isfinite(bad_t) else fr.t + bad_t
                        o = eng.step(dataclasses.replace(fr, t=t_bad), ctx)
                        self.assertTrue(o.dropped)
                        self.assertEqual(o.events, [])
                self.assertEqual(self._summary(outs), ref)
                self.assertEqual(eng.n_dropped, 3)

    def test_after_a_wE2_reset_backward_times_are_dropped_then_frames_resume(self):
        eng = Engine()
        outs = run(eng, calibrated_driver(segs=[Seg(2)]).frames())
        t = outs[-1].t
        # 10 s of frames mapped about 40 s into the past (the clock filter still holds the old offset): all dropped
        fr0 = outs and Driver(segs=[Seg(10)]).frames()
        for fr, ctx in fr0:
            self.assertTrue(eng.step(dataclasses.replace(fr, t=fr.t + t - 40.0), ctx).dropped)
        # the glue keeps ticking: a camera stall is reported
        self.assertEqual(eng.tick(t + 1.5).status, E.ST_CAMERA_ERROR)
        # mapped time increases again: frames are accepted, monitoring resumes, the centre is kept
        outs2 = [eng.step(dataclasses.replace(fr, t=fr.t + t + 12.0), ctx) for fr, ctx in Driver(segs=[Seg(3)]).frames()]
        self.assertFalse(any(o.dropped for o in outs2))
        self.assertTrue(outs2[-1].calibrated)
        self.assertEqual(outs2[-1].status, E.ST_MONITORING)

    def test_no_data_obeys_the_same_rule(self):
        eng = Engine()
        eng.no_data(1.0)
        self.assertTrue(eng.no_data(1.0).dropped)
        self.assertTrue(eng.no_data(math.nan).dropped)
        self.assertFalse(eng.no_data(1.1).dropped)


class GazeEverySecondFrame(unittest.TestCase):
    def _glance_driver(self):
        return calibrated_driver(warm_s=80.0, segs=[Seg(5), Seg(5.0, yaw=40, blinks=False), Seg(5)])

    def _skip_odd(self, stream, mode):
        out = []
        for k, (fr, ctx) in enumerate(stream):
            if fr.face and k % 2 == 1:
                if mode == "skipped":           # model did not run, no gaze carried over
                    fr = dataclasses.replace(fr, flags=(fr.flags & ~F_GAZE) & ~F_GAZE_RAN, gaze=(math.nan,) * 3)
                elif mode == "invalid":         # model ran but the gaze is invalid
                    fr = dataclasses.replace(fr, flags=(fr.flags & ~F_GAZE) | F_GAZE_RAN, gaze=(math.nan,) * 3)
            elif fr.face:
                fr = dataclasses.replace(fr, flags=fr.flags | F_GAZE_RAN)
            out.append((fr, ctx))
        return out

    def test_eyes_only_glance_found_with_gaze_at_half_rate(self):
        full = run(Engine(), self._glance_driver().frames())
        half = run(Engine(), self._skip_odd(self._glance_driver().frames(), "skipped"))
        lg_full, lg_half = events(full, "LONG_GLANCE"), events(half, "LONG_GLANCE")
        self.assertEqual(len(lg_full), 1)
        self.assertEqual(len(lg_half), 1)
        self.assertLess(abs(lg_full[0].t - lg_half[0].t), 0.2)
        self.assertEqual(events(half, "MONITORING_LIMITED"), [])
        # head-only frames only where the full-rate run has them too (blinks)
        n_full = sum(o.level == "head" for o in full[1300:])
        n_half = sum(o.level == "head" for o in half[1300:])
        self.assertLessEqual(n_half, n_full + 2)

    def test_model_ran_without_gaze_is_not_held(self):
        full = run(Engine(), self._glance_driver().frames())
        half = run(Engine(), self._skip_odd(self._glance_driver().frames(), "invalid"))
        self.assertGreater(sum(o.level == "head" for o in half[1300:]), sum(o.level == "head" for o in full[1300:]) + 50)

    def test_hold_expires(self):
        # the gaze model stops running (bit 10 clear on every face frame): after gaze_hold_max_s the frames are head-only
        eng = Engine()
        run(eng, calibrated_driver(segs=[Seg(2)]).frames())
        stream = Driver(segs=[Seg(1.0)]).frames()
        t0 = eng.t_last_in
        levels = []
        for fr, ctx in stream:
            fr = dataclasses.replace(fr, t=fr.t + t0, flags=(fr.flags & ~F_GAZE) & ~F_GAZE_RAN, gaze=(math.nan,) * 3)
            levels.append((round(fr.t - t0, 3), eng.step(fr, ctx).level))
        self.assertTrue(all(lv in ("both", "one") for dt, lv in levels if dt <= 0.25))
        self.assertTrue(all(lv == "head" for dt, lv in levels if dt > 0.3))


class FrameRanges(unittest.TestCase):
    def test_nonpositive_r_drowsy_is_missing(self):
        d = calibrated_driver(segs=[Seg(8)])
        stream = [(dataclasses.replace(fr, r_drowsy=-1.0, lid=(-1.0, -1.0)) if fr.t > 41.0 else fr, ctx) for fr, ctx in d.frames()]
        outs = run(Engine(), stream)
        self.assertEqual([e for e in events(outs) if e.tier == 3], [])
        self.assertEqual(outs[-1].eyes_closed, -1)

    def test_head_r_must_be_a_rotation(self):
        self.assertIsNone(Frame(t=1.0, flags=0xFFFF, head_R=(0.0,) * 9).head_mat())
        self.assertIsNone(Frame(t=1.0, flags=0xFFFF, head_R=(2, 0, 0, 0, 2, 0, 0, 0, 2)).head_mat())
        self.assertIsNone(Frame(t=1.0, flags=0xFFFF, head_R=(-1, 0, 0, 0, 1, 0, 0, 0, 1)).head_mat())   # a reflection
        self.assertIsNotNone(Frame(t=1.0, flags=0xFFFF, head_R=(1, 0, 0, 0, 1, 0, 0, 0, 1)).head_mat())
        d = calibrated_driver(segs=[Seg(8)])
        stream = [(dataclasses.replace(fr, head_R=(0.0,) * 9) if fr.t > 41.0 else fr, ctx) for fr, ctx in d.frames()]
        outs = run(Engine(), stream)
        self.assertEqual([e for e in events(outs) if e.type in ("LONG_GLANCE", "UNRESPONSIVE")], [])

    def test_gaze_must_be_unit_length(self):
        self.assertIsNone(Frame(t=1.0, flags=F_GAZE, gaze=(0.0, 0.0, 0.0)).gaze_vec())
        self.assertIsNone(Frame(t=1.0, flags=F_GAZE, gaze=(0.0, 0.0, 3.0)).gaze_vec())
        self.assertIsNotNone(Frame(t=1.0, flags=F_GAZE, gaze=(0.0, 0.0, 1.0)).gaze_vec())

    def test_all_flags_with_nan_fields_reads_as_unknown(self):
        eng = Engine()
        o = eng.step(Frame(t=1.0, flags=0xFFFF), Context())
        self.assertEqual(o.eyes_closed, -1)
        self.assertEqual(o.events, [])

    def test_lid_flag_without_values_is_unknown(self):
        self.assertIsNone(Frame(t=1.0, flags=F_LID, lid=(math.nan, math.nan)).lid_pair())
        self.assertIsNone(Frame(t=1.0, flags=F_R_DROWSY, r_drowsy=0.0).r_drowsy_val())


class SpeedContextThisFrame(unittest.TestCase):
    def test_microsleep_audible_uses_this_frames_speed(self):
        segs = [Seg(5, speed_kmh=10), Seg(2.0, closed=True, speed_kmh=10), Seg(3, speed_kmh=10)]
        d = calibrated_driver(segs=segs, speed_kmh=10)
        stream = d.frames()
        outs = run(Engine(), stream)
        k = next(i for i, o in enumerate(outs) if [e for e in o.events if e.type == "MICROSLEEP"])
        self.assertFalse(events(outs, "MICROSLEEP")[0].audible)
        # the speed reaches 30 km/h exactly on the frame where the microsleep fires
        stream2 = [(fr, dataclasses.replace(ctx, speed_kmh=30.0) if i >= k else ctx) for i, (fr, ctx) in enumerate(stream)]
        ms = events(run(Engine(), stream2), "MICROSLEEP")
        self.assertEqual(len(ms), 1)
        self.assertTrue(ms[0].audible)


class AlertReturnTiming(unittest.TestCase):
    def test_return_is_timed_inside_the_new_distraction(self):
        m = AlertMachine(C.load()["alerts"])
        m.step(0.0, True, ("vats",), True)
        m.step(1.0, True, ("vats",), False)         # on the road from 1.0 (on_since)
        m.step(1.1, True, (), False)                # the distraction ends
        m.step(5.0, True, ("vats",), False)         # a new one starts on an on-road frame
        self.assertFalse(m.returned)
        m.step(5.2, True, ("vats",), False)
        self.assertFalse(m.returned)
        m.step(5.3, True, ("vats",), False)
        self.assertTrue(m.returned)


class GatedGlance(unittest.TestCase):
    def test_long_glance_onset_starts_when_the_gate_opens(self):
        dl = DecisionLayer(C.load()["decision"])
        ev = []
        t = 0.0
        while t < 12.0 - 1e-9:
            t = round(t + 0.1, 6)
            y = 40.0 if 1.0 <= t < 9.0 else 0.0
            sp = 10.0 if t < 3.0 else 60.0
            ev += dl.step(FrameIn(t, "face", True, "both", y, 0.0, 0.0, 0.0, False, sp)).events
        lg = [e for e in ev if e.kind == "distraction_start"]
        self.assertEqual(len(lg), 1)
        self.assertAlmostEqual(lg[0].t_onset, 2.9, places=6)      # the last gated frame
        # 40 model deg left = 57.8 true deg: limit 2.082 s, reached on the frame at 5.0 (2.1 s after the onset)
        self.assertAlmostEqual(lg[0].detail, 2.1, places=6)
        self.assertAlmostEqual(lg[0].t, 5.0, places=6)
        gl = [e for e in ev if e.kind == "glance"]
        self.assertEqual(len(gl), 1)
        self.assertAlmostEqual(gl[0].t_onset, 0.95, places=6)     # the GLANCE log keeps the real start


class CalibratorFaceTime(unittest.TestCase):
    def test_still_gate_does_not_stop_face_time(self):
        cal = Calibrator(C.load()["calibration"])
        g = np.array([0.0, 0.0, -1.0])
        for k in range(1, 151):                      # 10 s at 15 fps, the head turning at 60 deg/s throughout
            t = k / 15.0
            a = math.radians(60.0 * t)
            h = np.array([math.sin(a), 0.0, -math.cos(a)])
            cal.step(t, gaze=g, head=h)
        self.assertGreater(cal.n_still_rejected, 30)
        self.assertGreater(cal.face_s, 9.0)


def c_event_lib():
    try:
        import test_ble_link as TBL
        return TBL.lib()
    except unittest.SkipTest:
        return None
    except Exception:
        return None


class BleRecordMatchesC(unittest.TestCase):
    CASES = [("GLANCE", 2.0005, 1.95, 0.25, ""), ("UNRESPONSIVE", 12.3456, 10.0, 2.34, "no_return"), ("MICROSLEEP", math.nan, 1.0, math.nan, ""),
             ("SLEEP", -1.0, -3.0, math.inf, ""), ("VATS", 5000.0, 10.0, -math.inf, ""), ("LONG_GLANCE", 1.0, math.nan, 3333.35, "left"),
             ("YAWN", 4294967.2965, 4294960.0, -0.05, ""), ("CAMERA_AIM", 7.25, 7.3, -0.15, ""), ("FATIGUE_DROWSY", 0.0005, 0.0, 0.05, ""),
             ("CRITICAL_STAND_DOWN", 760.0, 730.0, 30.0, "face_gone")]

    def test_hand_checked_values(self):
        r = E.Event("GLANCE", 2.0005, 1.95, value=0.25).ble_record()
        self.assertEqual((r["t_ms"], r["dur_ds"], r["value_x10"]), (2001, 1, 3))
        r = E.Event("MICROSLEEP", math.nan, 1.0, value=math.nan).ble_record()
        self.assertEqual((r["t_ms"], r["dur_ds"], r["value_x10"]), (0, 0, 0))
        r = E.Event("SLEEP", -1.0, -3.0, value=math.inf).ble_record()
        self.assertEqual((r["t_ms"], r["value_x10"]), (0, 0))

    def test_against_the_frozen_c_encoder(self):
        L = c_event_lib()
        if L is None:
            self.skipTest("host C build of ble_link not available")
        for typ, t, t0, v, det in self.CASES:
            for aud in (False, True):
                e = E.Event(typ, t, t0, value=v, detail=det, audible=aud)
                py = e.ble_record()
                c = L.ble_link_make_event(e.id, e.tier, int(aud), det.encode() if det else None, ctypes.c_double(t), ctypes.c_double(t0),
                                          ctypes.c_double(v))
                cd = {k: int(getattr(c, k)) for k in py}
                with self.subTest(typ=typ, t=t, v=v, aud=aud):
                    self.assertEqual(py, cd)


if __name__ == "__main__":
    unittest.main()
