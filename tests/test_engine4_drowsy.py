"""dms drowsiness: microsleep 1.5 s / sleep 3 s / unresponsive 6 s boundaries, the look-down and non-frontal suspension of
the closure timers, the arming of the closure alerts (30 s of open-level samples) and its re-learning after a face absence
or a recalibration, the PERCLOS advisory, yawn logging."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine4_synth import Seg, calibrated_driver, events, run  # noqa: E402

from dms import config as C  # noqa: E402
from dms import events as E  # noqa: E402
from dms.advisory import YawnDetector  # noqa: E402
from dms.drowsy import DrowsyMonitor  # noqa: E402
from dms.engine import Engine  # noqa: E402

OPEN, SHUT = 0.30, 0.08


def monitor(**over):
    c = C.load()["drowsy"]
    c.update(over)
    return DrowsyMonitor(c)


def closure(m, closed_s, step=0.1, warm_s=32.0, after_s=1.0, **cues):
    """Open eyes for warm_s (frames every step), closed frames spanning closed_s (onset and end half-way between frames),
    then open again. Returns the events. The default warm-up arms the closure alerts (30 s of level samples)."""
    ev = []
    t = 0.0
    n_warm = int(round(warm_s / step))
    for _ in range(n_warm):
        t = round(t + step, 6)
        ev += m.step(t, OPEN).events
    n_closed = int(round(closed_s / step))
    for _ in range(n_closed):
        t = round(t + step, 6)
        ev += m.step(t, SHUT, **cues).events
    for _ in range(int(round(after_s / step))):
        t = round(t + step, 6)
        ev += m.step(t, OPEN).events
    return ev


def kinds(ev):
    return [e.kind for e in ev]


class Timers(unittest.TestCase):
    def test_1_4s_is_not_a_microsleep(self):
        ev = closure(monitor(), 1.4)
        self.assertNotIn("microsleep", kinds(ev))
        self.assertIn("closure_end", kinds(ev))

    def test_exactly_1_5s_is_a_microsleep(self):
        ev = closure(monitor(), 1.5)
        ms = [e for e in ev if e.kind == "microsleep"]
        self.assertEqual(len(ms), 1)
        self.assertAlmostEqual(ms[0].duration, 1.5, places=6)

    def test_sleep_at_3s_and_unresponsive_at_6s(self):
        ev = closure(monitor(), 6.5)
        k = kinds(ev)
        self.assertEqual([x for x in k if x in ("microsleep", "sleep", "unresponsive")], ["microsleep", "sleep", "unresponsive"])
        sl = [e for e in ev if e.kind == "sleep"][0]
        un = [e for e in ev if e.kind == "unresponsive"][0]
        # timers fire on the first frame at or past the threshold (onset is half-way before the first closed frame)
        self.assertTrue(3.0 - 1e-9 <= sl.duration < 3.1)
        self.assertTrue(6.0 - 1e-9 <= un.duration < 6.1)

    def test_2_9s_is_no_sleep(self):
        self.assertNotIn("sleep", kinds(closure(monitor(), 2.9)))

    def test_reference_microsleep_at_1s(self):
        ev = closure(DrowsyMonitor(C.reference_mode()["drowsy"]), 1.1)
        self.assertIn("microsleep", kinds(ev))


class Suspension(unittest.TestCase):
    def test_head_down_suspends(self):
        self.assertNotIn("microsleep", kinds(closure(monitor(), 4.0, head_down=True)))
        self.assertIn("sleep", kinds(closure(monitor(suspend_head_down=False), 4.0, head_down=True)))

    def test_look_down_before_closure_suspends_whole_episode(self):
        self.assertNotIn("microsleep", kinds(closure(monitor(), 4.0, look_down_at_onset=True)))

    def test_non_frontal_suspends(self):
        self.assertNotIn("microsleep", kinds(closure(monitor(), 4.0, non_frontal=True)))

    def test_partial_suspension_counts_only_unsuspended_time(self):
        m = monitor()
        t, ev = 0.0, []
        for _ in range(320):                   # 32 s open: the closure alerts are armed
            t = round(t + 0.1, 6)
            ev += m.step(t, OPEN).events
        for k in range(30):                    # 3 s closed, the first 2 s with the head down
            t = round(t + 0.1, 6)
            ev += m.step(t, SHUT, head_down=k < 20).events
        self.assertNotIn("microsleep", kinds(ev))    # about 1.05 s counted
        for k in range(10):
            t = round(t + 0.1, 6)
            ev += m.step(t, SHUT).events
        self.assertIn("microsleep", kinds(ev))       # about 2.05 s counted

    def test_engine_head_down_closure_gives_no_alert(self):
        d = calibrated_driver(segs=[Seg(5), Seg(1.0, pitch=-30, head_pitch=-35), Seg(4.0, pitch=-30, head_pitch=-35, closed=True), Seg(5)])
        outs = run(Engine(), d.frames())
        self.assertEqual([e for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP")], [])
        # 5 s looking down is a downward glance (1.5 s limit, no-return 2 s later): only that escalation, no closure one
        self.assertEqual([e.detail for e in events(outs) if e.type == "UNRESPONSIVE"], ["no_return"])

    def test_engine_forward_closure_alerts(self):
        d = calibrated_driver(segs=[Seg(5), Seg(5.0, closed=True), Seg(5)])
        outs = run(Engine(), d.frames())
        got = [e.type for e in events(outs) if e.tier == 3]
        self.assertEqual(got[:2], ["MICROSLEEP", "SLEEP"])

    def test_engine_gaze_down_then_close_is_suspended(self):
        # eyes look down past the down boundary (head forward), then close: the last readable gaze was down
        d = calibrated_driver(segs=[Seg(5), Seg(1.0, pitch=-30), Seg(4.0, pitch=-30, closed=True), Seg(5)])
        outs = run(Engine(), d.frames())
        self.assertEqual([e for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP")], [])

    def test_engine_one_eye_unreadable_does_not_suspend(self):
        # the eye-readable flags also drop when the lids cross in a real closure: they are not a non-frontal cue
        d = calibrated_driver(segs=[Seg(5), Seg(4.0, closed=True, eyes_ok=(True, False)), Seg(5)])
        outs = run(Engine(), d.frames())
        self.assertEqual([e.type for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP")], ["MICROSLEEP", "SLEEP"])

    def test_engine_head_turned_past_45deg_suspends(self):
        # head yaw against the camera over non_frontal_yaw_deg: the far eye's EAR is not a lid reading
        d = calibrated_driver(segs=[Seg(5), Seg(1.0, yaw=50, head_yaw=50), Seg(4.0, yaw=50, head_yaw=50, closed=True), Seg(5)])
        outs = run(Engine(), d.frames())
        self.assertEqual([e for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP")], [])

    def test_unresponsive_6s_is_never_suspended(self):
        for cue in (dict(look_down_at_onset=True), dict(head_down=True), dict(non_frontal=True)):
            with self.subTest(**cue):
                ev = closure(monitor(), 6.5, **cue)
                k = [x for x in kinds(ev) if x in ("microsleep", "sleep", "unresponsive")]
                self.assertEqual(k, ["unresponsive"])
                un = [e for e in ev if e.kind == "unresponsive"][0]
                self.assertTrue(6.0 - 1e-9 <= un.duration < 6.1)

    def test_suspended_unresponsive_in_reference_semantics(self):
        # unresponsive_suspended true restores the previous rule (suspension holds every timer)
        self.assertEqual([x for x in kinds(closure(monitor(unresponsive_suspended=True), 6.5, head_down=True))
                          if x in ("microsleep", "sleep", "unresponsive")], [])

    def test_engine_head_down_long_closure_escalates_at_6s(self):
        # a slumped head with closed eyes: no microsleep / sleep (suspended) but UNRESPONSIVE eyes_closed at 6 s
        d = calibrated_driver(segs=[Seg(5), Seg(1.0, pitch=-30, head_pitch=-35), Seg(8.0, pitch=-30, head_pitch=-35, closed=True), Seg(3)])
        outs = run(Engine(), d.frames())
        un = [e for e in events(outs, "UNRESPONSIVE") if e.detail == "eyes_closed"]
        self.assertEqual(len(un), 1)
        self.assertTrue(6.0 - 1e-9 <= un[0].value < 6.1)
        self.assertEqual(un[0].detail_code, 2)
        self.assertEqual([e for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP")], [])

    def test_engine_gaze_down_then_long_closure_alerts(self):
        # review case: gaze down (head forward) 1 s, then eyes closed 20 s at 80 km/h with a live phone. The closure is
        # treated as an off-road 'down' glance (LONG_GLANCE at the 3.0 s tier), and the 6 s eyes-closed UNRESPONSIVE fires.
        d = calibrated_driver(speed_kmh=80.0, phone_live=1.0,
                              segs=[Seg(5, speed_kmh=80.0, phone_live=1.0), Seg(1.0, pitch=-30, speed_kmh=80.0, phone_live=1.0),
                                    Seg(20.0, pitch=-30, closed=True, speed_kmh=80.0, phone_live=1.0), Seg(3, speed_kmh=80.0, phone_live=1.0)])
        outs = run(Engine(), d.frames())
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual(len(lg), 1)
        self.assertEqual(lg[0].detail, "down")
        self.assertTrue(lg[0].audible)
        un = events(outs, "UNRESPONSIVE")
        self.assertIn("eyes_closed", [e.detail for e in un])
        self.assertEqual(max(o.critical_level for o in outs), 3)
        self.assertIn(E.SOUND_CRITICAL, [o.sound for o in outs])
        self.assertEqual([e for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP")], [])

    def test_engine_gaze_down_short_closure_is_a_glance_not_a_microsleep(self):
        # 2.5 s of dropped lids after a downward look: no closure alert, and the off-road time is logged as a GLANCE (down)
        d = calibrated_driver(segs=[Seg(5), Seg(0.6, pitch=-30), Seg(2.5, pitch=-30, closed=True), Seg(5)])
        outs = run(Engine(), d.frames())
        self.assertEqual([e for e in events(outs) if e.tier == 3], [])
        self.assertEqual([e.detail for e in events(outs, "GLANCE")], ["down"])


class Arming(unittest.TestCase):
    """Closure alerts (MICROSLEEP, SLEEP, UNRESPONSIVE eyes_closed) wait until the open level rests on 30 s of samples."""

    def _feed(self, m, t, n, r, step=0.2, **kw):
        ev, st = [], None
        for _ in range(n):
            t = round(t + step, 6)
            st = m.step(t, r, **kw)
            ev += st.events
        return t, ev, st

    def test_unarmed_closure_emits_nothing(self):
        ev = closure(monitor(), 6.5, warm_s=5.0)
        self.assertEqual([x for x in kinds(ev) if x in TIMER_KINDS], [])
        self.assertIn("closure_end", kinds(ev))           # the episode itself is still tracked

    def test_reference_mode_is_armed_from_the_start(self):
        ev = closure(DrowsyMonitor(C.reference_mode()["drowsy"]), 1.1, warm_s=5.0)
        self.assertIn("microsleep", kinds(ev))

    def test_armed_at_exactly_151_samples(self):
        # samples spanning arm_level_s (30 s): 150 intervals of 0.2 s, 151 samples
        m = monitor()
        self.assertEqual(m.arm_n, 151)
        t, _, st = self._feed(m, 0.0, 150, OPEN)
        self.assertFalse(st.armed)
        t, _, st = self._feed(m, t, 1, OPEN)
        self.assertTrue(st.armed)

    def test_closure_open_at_arming_alerts_on_the_arming_frame(self):
        m = monitor()
        t, _, _ = self._feed(m, 0.0, 140, OPEN)             # 140 samples
        t, ev, _ = self._feed(m, t, 12, SHUT)                # closed samples count too: armed at the 11th closed frame
        ms = [e for e in ev if e.kind == "microsleep"]
        self.assertEqual(len(ms), 1)
        self.assertAlmostEqual(ms[0].t, round(140 * 0.2 + 11 * 0.2, 6))
        self.assertAlmostEqual(ms[0].duration, 2.1, places=6)    # onset half-way before the first closed frame

    def test_window_ageing_disarms(self):
        # the level's window keeps 120 s: after 100 s without eye data only 20 s of samples are left
        m = monitor()
        t, _, st = self._feed(m, 0.0, 200, OPEN)
        self.assertTrue(st.armed)
        t, _, st = self._feed(m, t, 500, None)               # 100 s with the face but no usable EAR
        self.assertFalse(st.armed)

    def test_face_absence_relearns_the_level(self):
        m = monitor()
        t, _, st = self._feed(m, 0.0, 200, OPEN)
        t, _, st = self._feed(m, t, 50, None, face=False)     # 10 s without a face
        t, ev, st = self._feed(m, t, 1, OPEN)
        self.assertFalse(st.armed)
        self.assertTrue(math.isnan(st.level))
        t, ev, _ = self._feed(m, t, 20, SHUT)                # a 4 s closure right after: unarmed, no alert
        self.assertEqual([x for x in kinds(ev) if x in TIMER_KINDS], [])
        t, _, st = self._feed(m, t, 150, OPEN)
        self.assertTrue(st.armed)
        t, ev, _ = self._feed(m, t, 10, SHUT)
        self.assertIn("microsleep", kinds(ev))

    def test_short_face_absence_keeps_the_level(self):
        m = monitor()
        t, _, _ = self._feed(m, 0.0, 200, OPEN)
        t, _, _ = self._feed(m, t, 45, None, face=False)      # 9 s
        t, _, st = self._feed(m, t, 1, OPEN)
        self.assertTrue(st.armed)

    def test_absence_during_a_closure_resets_the_episode(self):
        m = monitor()
        t, _, _ = self._feed(m, 0.0, 200, OPEN)
        t, ev, _ = self._feed(m, t, 3, SHUT)
        ev += m.step(t + 15.0, OPEN).events                  # no frames at all for 15 s (stall), then a face
        self.assertIn("closure_reset", kinds(ev))
        self.assertFalse(m.closed)

    def test_engine_closure_in_the_first_30s_gives_no_alert(self):
        d = calibrated_driver(warm_s=10.0, segs=[Seg(5.0, closed=True), Seg(5)])
        outs = run(Engine(), d.frames())
        self.assertEqual([e for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP", "UNRESPONSIVE")], [])
        self.assertFalse(any(o.drowsy_armed for o in outs))
        self.assertIn(1, [o.eyes_closed for o in outs])     # the LIVE bit input still reports the closed eyes
        self.assertEqual([o.alert for o in outs if o.alert in ("microsleep", "sleep", "unresponsive")], [])
        self.assertEqual(max(o.critical_level for o in outs), 0)

    def test_engine_arms_after_30s_of_eye_data(self):
        # pinned at 12 fps, the board's expected tracked rate: 151 samples on the 0.2 s grid = the first frame (1/12 s) + 30 s,
        # within one frame
        d = calibrated_driver(warm_s=10.0, fps=12.0, segs=[Seg(30.0), Seg(5.0, closed=True), Seg(3)])
        outs = run(Engine(), d.frames())
        first = next(o.t for o in outs if o.drowsy_armed)
        self.assertTrue(1 / 12 + 30.0 - 1e-6 <= first <= 1 / 12 + 30.0 + 1 / 12 + 1e-6, first)
        self.assertEqual([e.type for e in events(outs) if e.tier == 3][:2], ["MICROSLEEP", "SLEEP"])

    def test_engine_driver_change_rearms(self):
        # armed, then 20 s with no face (driver change), then a closure 10 s after the new face appears: no alert
        d = calibrated_driver(segs=[Seg(5), Seg(20.0, face=False), Seg(10.0), Seg(5.0, closed=True), Seg(3)])
        outs = run(Engine(), d.frames())
        self.assertEqual([e for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP", "UNRESPONSIVE")], [])
        back = next(i for i, o in enumerate(outs) if o.t > 60.0 and o.eyes_closed != -1)    # the new face
        self.assertTrue(outs[back - 1].drowsy_armed)          # the old level was still in its window
        self.assertFalse(outs[back].drowsy_armed)

    def test_engine_recalibration_rearms(self):
        eng = Engine()
        d = calibrated_driver(segs=[Seg(5)])
        outs = run(eng, d.frames())
        self.assertTrue(outs[-1].drowsy_armed)
        eng.force_recalibration(outs[-1].t + 0.01)
        nxt = calibrated_driver(warm_s=5.0, segs=[Seg(4.0, closed=True), Seg(2)]).frames(t0=outs[-1].t)
        outs2 = run(eng, nxt)
        self.assertFalse(any(o.drowsy_armed for o in outs2))
        self.assertEqual([e for e in events(outs2) if e.type in ("MICROSLEEP", "SLEEP")], [])


TIMER_KINDS = ("microsleep", "sleep", "unresponsive")


class Perclos(unittest.TestCase):
    def _blinky(self, closed_s, every_s, minutes=2.0):
        segs = []
        n = int(minutes * 60 / every_s)
        for _ in range(n):
            segs += [Seg(every_s - closed_s, blinks=False), Seg(closed_s, closed=True, blinks=False)]
        return calibrated_driver(segs=segs)

    def test_advisory_at_15_percent(self):
        outs = run(Engine(), self._blinky(0.6, 3.0).frames())        # 20 % of the time closed, each closure a long blink
        adv = events(outs, "FATIGUE_DROWSY")
        self.assertEqual(len(adv), 1)
        self.assertEqual(adv[0].tier, 1)
        self.assertGreaterEqual(adv[0].value, 15.0 - 1e-6)
        self.assertTrue(adv[0].audible)
        self.assertTrue(any(o.chime for o in outs))
        self.assertFalse(any(o.sound == E.SOUND_CRITICAL for o in outs))
        self.assertEqual(events(outs, "MICROSLEEP"), [])

    def test_no_advisory_below_15_percent(self):
        outs = run(Engine(), self._blinky(0.3, 3.0).frames())        # 10 %
        self.assertEqual(events(outs, "FATIGUE_DROWSY"), [])

    def _lap_looks(self):
        # an alert driver glancing at the lap: 0.6 s gaze down, then 2.5 s with the lids dropped (EAR closure), every 10 s
        segs = []
        for _ in range(12):
            segs += [Seg(6.9, blinks=False), Seg(0.6, pitch=-30, blinks=False), Seg(2.5, pitch=-30, closed=True, blinks=False)]
        return calibrated_driver(segs=segs)

    def test_look_down_closures_are_left_out_of_perclos(self):
        outs = run(Engine(), self._lap_looks().frames())
        self.assertEqual(events(outs, "FATIGUE_DROWSY"), [])
        self.assertEqual([e for e in events(outs) if e.tier == 3], [])

    def test_look_down_closures_would_raise_the_advisory_without_the_skip(self):
        cfg = C.load()
        cfg["drowsy"]["perclos_skip_suspended"] = False
        outs = run(Engine(cfg), self._lap_looks().frames())
        self.assertGreaterEqual(len(events(outs, "FATIGUE_DROWSY")), 1)


class Yawn(unittest.TestCase):
    def test_yawn_3s_logged(self):
        y = YawnDetector(C.load()["advisory"])
        out = []
        for k in range(1, 100):
            t = k / 15
            mar = 0.7 if 1.0 <= t < 4.6 else 0.2
            r = y.step(t, mar)
            if r:
                out.append(r)
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(out[0][3], 3.0)

    def test_short_mouth_opening_not_a_yawn(self):
        y = YawnDetector(C.load()["advisory"])
        out = [y.step(k / 15, 0.7 if 1.0 <= k / 15 < 3.5 else 0.2) for k in range(1, 100)]
        self.assertEqual([r for r in out if r], [])

    def test_yawn_length_is_half_interval_timed(self):
        # frames every 0.5 s; MAR above the limit on frames 1.0 .. 3.5 s: the opening runs from 0.75 s to 3.75 s = 3.0 s
        y = YawnDetector(C.load()["advisory"])
        out = [y.step(k * 0.5, 0.7 if 1.0 <= k * 0.5 <= 3.5 else 0.2) for k in range(0, 12)]
        got = [r for r in out if r]
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0][2], 0.75)
        self.assertAlmostEqual(got[0][3], 3.0)
        # one frame less above the limit: 2.5 s, not a yawn (the old rule counted up to the first frame below: 3.0 s)
        y = YawnDetector(C.load()["advisory"])
        out = [y.step(k * 0.5, 0.7 if 1.0 <= k * 0.5 <= 3.0 else 0.2) for k in range(0, 12)]
        self.assertEqual([r for r in out if r], [])

    def test_engine_logs_yawn_tier0(self):
        d = calibrated_driver(segs=[Seg(5), Seg(4.0, mar=0.75), Seg(3)])
        ev = events(run(Engine(), d.frames()), "YAWN")
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0].tier, 0)
        self.assertFalse(ev[0].audible)


if __name__ == "__main__":
    unittest.main()
