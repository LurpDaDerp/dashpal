"""Engine scenarios for the audit fixes (docs/rewrite/tracks/AUDIT.md). Each builds an Engine, so
tests/test_engine4_c_scenarios.py also runs it on the C engine (C_audit_*) and side by side with dms (Dual_audit_*).

- learning gate: a parked driver reading a phone (known speed 0) does not move the attentive centre (PROD_SPEC section 6);
- closure gap bridge: at 5 fps, two lost frames inside a closure do not restart the closure timers;
- nod: a head that drops after the eyes closed does not suspend MICROSLEEP / SLEEP (a head already down at the onset does);
- blink inside an eyes-only glance: the glance goes on (5 and 15 fps);
- head-only hand-over: sparse readable moments never hand over to a gaze centre learned only from them;
- guard: a one-frame gaze outlier is removed at 5 fps;
- mount quarter-turn: an orient_k change re-learns the centre (CALIBRATION_RESET), no alert while the driver looks ahead;
- non-frontal yaw: measured from head_R against the optical axis, not from the FRAME's AIM angles;
- mirrored picture: FRAME bit 11 frames give the same glance zone as the unmirrored stream.
"""
from __future__ import annotations

import dataclasses
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dms.engine import Engine  # noqa: E402
from dms.frame import F_EYE_OK_L, F_EYE_OK_R, F_MIRRORED, Frame  # noqa: E402
from engine4_synth import Driver, Seg, calibrated_driver, events, run  # noqa: E402

ROAD = dict(speed_kmh=60.0, phone_live=1.0)
PARK = dict(speed_kmh=0.0, phone_live=1.0)
FAST = dict(speed_kmh=80.0, phone_live=1.0)
ALERTS = ("LONG_GLANCE", "VATS", "UNRESPONSIVE")


def kinds(outs, t0=-math.inf, types=ALERTS):
    return [e.type for e in events(outs) if e.type in types and e.t >= t0]


class LearningGate(unittest.TestCase):
    def test_parked_phone_use_does_not_move_the_centre(self):
        d = calibrated_driver(warm_s=40.0, fps=5.0, **ROAD,
                              segs=[Seg(45.0, yaw=4.0, pitch=-18.0, head_pitch=-12.0, **PARK), Seg(40.0, **ROAD)])
        outs = run(Engine(), d.frames())
        self.assertEqual(kinds(outs, t0=85.0), [])
        self.assertEqual([o.t for o in outs if o.t > 86.0 and o.offroad], [])

    def test_trip_start_parked_on_the_phone_calibrates_only_once_driving(self):
        d = Driver(fps=5.0, segs=[Seg(40.0, yaw=4.0, pitch=-18.0, head_pitch=-12.0, **PARK), Seg(50.0, **ROAD)])
        outs = run(Engine(), d.frames())
        cal = events(outs, "CALIBRATED")
        self.assertEqual(len(cal), 1)
        self.assertGreater(cal[0].t, 69.0)          # 30 s of face time at 20 km/h or more
        self.assertEqual(kinds(outs), [])

    def test_unknown_speed_still_learns(self):
        d = Driver(fps=5.0, segs=[Seg(40.0)])
        self.assertEqual(len(events(run(Engine(), d.frames()), "CALIBRATED")), 1)


class ClosureGapBridge(unittest.TestCase):
    def test_two_lost_frames_inside_a_closure_at_5fps(self):
        cyc = [s for _ in range(14) for s in (Seg(1.0, closed=True, **FAST), Seg(0.4, face=False, **FAST))]
        d = calibrated_driver(warm_s=90.0, fps=5.0, **FAST, segs=cyc + [Seg(5.0, **FAST)])
        outs = run(Engine(), d.frames())
        self.assertEqual(kinds(outs, t0=90.0, types=("MICROSLEEP", "SLEEP")), ["MICROSLEEP", "SLEEP"])
        # the closure path's own escalation (a full closure with a level head also reads about 18 deg down on the fused down
        # channel, so a distraction warning and its no-return escalation may come as well: not the closure path)
        self.assertEqual([e.detail for e in events(outs, "UNRESPONSIVE") if e.t > 90.0 and e.detail != "no_return"], ["eyes_closed"])

    def test_eyes_open_after_the_gap_end_the_episode(self):
        # 1.2 s closed, 0.6 s without a face, then open: the episode ends at its last closed frame, no microsleep
        d = calibrated_driver(warm_s=90.0, fps=5.0, **FAST,
                              segs=[Seg(1.2, closed=True, **FAST), Seg(0.6, face=False, **FAST), Seg(5.0, blinks=False, **FAST)])
        self.assertEqual(kinds(run(Engine(), d.frames()), t0=90.0, types=("MICROSLEEP", "SLEEP")), [])


class Nod(unittest.TestCase):
    def test_head_drop_after_the_eyes_close_keeps_the_closure_alerts(self):
        d = calibrated_driver(warm_s=60.0, **FAST,
                              segs=[Seg(1.0, closed=True, **FAST), Seg(9.0, closed=True, head_pitch=-35.0, **FAST), Seg(5.0, **FAST)])
        outs = run(Engine(), d.frames())
        ms = events(outs, "MICROSLEEP")
        self.assertEqual(len(ms), 1)
        self.assertLess(ms[0].t, 62.0)
        self.assertEqual(len(events(outs, "SLEEP")), 1)

    def test_head_already_down_at_the_onset_stays_suspended(self):
        # a look at the lap: the head is down before the eyes "close" (low EAR from the pose)
        d = calibrated_driver(warm_s=60.0, **FAST,
                              segs=[Seg(1.0, head_pitch=-35.0, blinks=False, **FAST), Seg(4.0, closed=True, head_pitch=-35.0, **FAST),
                                    Seg(5.0, **FAST)])
        outs = run(Engine(), d.frames())
        self.assertEqual(events(outs, "MICROSLEEP") + events(outs, "SLEEP"), [])


class BlinkInsideAGlance(unittest.TestCase):
    def _glance(self, fps, yaw, pitch):
        S = dict(blinks=False, **FAST)
        segs = []
        for _ in range(4):
            segs += [Seg(2.1, yaw=yaw, pitch=pitch, **S), Seg(0.4, yaw=yaw, pitch=pitch, closed=True, **S)]
        d = calibrated_driver(warm_s=60.0, fps=fps, **FAST, segs=segs + [Seg(6.0, **S)])
        return run(Engine(), d.frames())

    def test_left_glance_with_blinks_warns_at_5fps(self):
        outs = self._glance(5.0, 30.0, 0.0)
        lg = events(outs, "LONG_GLANCE")
        self.assertEqual([e.detail for e in lg], ["left"])
        self.assertLess(lg[0].t, 64.0)

    def test_up_glance_with_blinks_warns_at_15fps(self):
        lg = events(self._glance(15.0, 0.0, 16.0), "LONG_GLANCE")
        self.assertEqual([e.detail for e in lg], ["up"])


class HeadOnlyHandover(unittest.TestCase):
    def test_sparse_readable_glances_never_hand_over(self):
        UNR = (False, False)
        segs = [Seg(60.0, eyes_ok=UNR, **FAST)]
        for _ in range(16):
            segs += [Seg(18.0, eyes_ok=UNR, **FAST), Seg(2.0, pitch=-15.0, head_pitch=-6.0, **FAST)]
        segs += [Seg(60.0, **FAST)]
        outs = run(Engine(), Driver(fps=5.0, segs=segs).frames())
        t_off = 60.0 + 16 * 20.0
        self.assertEqual(kinds(outs, t0=t_off), [])
        self.assertEqual([o.t for o in outs if o.t > t_off and o.offroad], [])


class GuardAt5fps(unittest.TestCase):
    def test_one_frame_outlier_is_removed(self):
        d = calibrated_driver(warm_s=60.0, fps=5.0, noise_deg=0.0, **FAST, segs=[Seg(4.0, blinks=False, **FAST)])
        clean = d.frames()
        bad = Driver(fps=5.0, noise_deg=0.0, segs=[Seg(60.0 + 4.0, yaw=40.0, blinks=False, **FAST)]).frames()
        i = len(clean) - 10
        stream = list(clean)
        stream[i] = (dataclasses.replace(clean[i][0], gaze=bad[i][0].gaze), clean[i][1])
        outs = run(Engine(), stream)
        self.assertTrue(outs[i - 1].calibrated)
        self.assertFalse(outs[i].offroad)


class OrientChange(unittest.TestCase):
    def test_quarter_turn_change_relearns_the_centre(self):
        d = calibrated_driver(warm_s=60.0, fps=5.0, **FAST, segs=[Seg(40.0, **FAST)])
        stream = [(dataclasses.replace(fr, orient_k=1) if fr.t > 70.0 else fr, ctx) for fr, ctx in d.frames()]
        outs = run(Engine(), stream)
        resets = events(outs, "CALIBRATION_RESET")
        self.assertEqual(len(resets), 1)
        self.assertAlmostEqual(resets[0].t, 70.1, delta=0.15)
        i = next(k for k, o in enumerate(outs) if o.t > 70.0)
        self.assertTrue(outs[i - 1].calibrated)
        self.assertFalse(outs[i].calibrated)
        self.assertTrue(outs[i].drowsy_armed)               # the open-eye level is kept
        self.assertEqual(kinds(outs, t0=60.0), [])


class NonFrontalYaw(unittest.TestCase):
    def test_aim_angles_do_not_suspend_a_frontal_closure(self):
        # head_R frontal, the FRAME's AIM yaw 57 deg (line of sight 22 deg off the axis): not non-frontal
        d = calibrated_driver(warm_s=60.0, **FAST, segs=[Seg(4.0, closed=True, **FAST), Seg(3.0, **FAST)])
        stream = [(dataclasses.replace(fr, head_ypr_deg=(57.0, 0.0, 0.0)) if fr.t > 60.0 else fr, ctx) for fr, ctx in d.frames()]
        outs = run(Engine(), stream)
        self.assertEqual(len(events(outs, "MICROSLEEP")), 1)
        self.assertEqual(len(events(outs, "SLEEP")), 1)

    def test_head_yaw_cam_reads_head_r(self):
        fr = Driver(segs=[Seg(0.2, head_yaw=50.0)]).frames()[0][0]
        y = dataclasses.replace(fr, head_ypr_deg=(0.0, 0.0, 0.0)).head_yaw_cam()
        self.assertTrue(math.isfinite(y))
        self.assertGreater(abs(y), 40.0)


def mirror(fr: Frame) -> Frame:
    """The frame a mirrored sensor gives for the same scene (the inverse of Frame.unmirrored), with bit 11 set."""
    m = dataclasses.replace(fr, flags=fr.flags | F_MIRRORED)
    u = m.unmirrored()                                  # unmirrored is its own inverse on the fields
    fl = (fr.flags & ~(F_EYE_OK_R | F_EYE_OK_L)) | F_MIRRORED
    fl |= (F_EYE_OK_L if fr.flags & F_EYE_OK_R else 0) | (F_EYE_OK_R if fr.flags & F_EYE_OK_L else 0)
    return dataclasses.replace(u, flags=fl)


class Mirrored(unittest.TestCase):
    def test_left_glance_stays_left_on_a_mirrored_picture(self):
        d = calibrated_driver(warm_s=40.0, **FAST, segs=[Seg(5.0, yaw=40.0, **FAST), Seg(3.0, **FAST)])
        plain = run(Engine(), d.frames())
        mirr = run(Engine(), [(mirror(fr), ctx) for fr, ctx in d.frames()])
        self.assertEqual([e.detail for e in events(plain, "LONG_GLANCE")], ["left"])
        self.assertEqual([(e.type, e.detail, round(e.t, 3)) for e in events(mirr)], [(e.type, e.detail, round(e.t, 3)) for e in events(plain)])


if __name__ == "__main__":
    unittest.main()
