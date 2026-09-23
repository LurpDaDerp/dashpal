"""AttentionRules: zones, glance classes, accumulation, buffer, phone pattern, head rules (DESIGN §5)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.alerts import EventType  # noqa: E402
from dms.attention import AttentionRules, TimeMedian, classify, driver_relative  # noqa: E402
from dms.config import DmsConfig  # noqa: E402

LAP = (0.0, -40.0)
CENTER_STACK = (-25.0, -20.0)
CLUSTER = (0.0, -20.0)
REARVIEW = (-30.0, 15.0)
SIDE = (30.0, 0.0)          # OTHER, inside the hard limits: lateral


def run(rules: AttentionRules, t0: float, seconds: float, left: float, up: float, fps: float = 30.0, usable: bool = True,
        confidence: str = "CONFIRMED", head_dev=None, head_pitch=None, speed_kmh=None):
    """``head_pitch`` may be a callable of the frame index (noisy streams)."""
    events, states = [], []
    n = int(round(seconds * fps))
    for k in range(n):
        t = t0 + (k + 1) / fps
        hp = head_pitch(k) if callable(head_pitch) else head_pitch
        if speed_kmh is None:
            st = rules.update(t, (left, up) if usable else None, usable, head_dev, hp, confidence)   # positional (lbw_replay_eval)
        else:
            st = rules.update(t, (left, up) if usable else None, usable, head_dev, hp, confidence, speed_kmh=speed_kmh)
        events.extend(st.events)
        states.append(st)
    return t0 + n / fps, events, states


def of(events, etype):
    return [e for e in events if e.type == etype]


class ZoneTest(unittest.TestCase):
    def test_zone_mapping(self):
        z = DmsConfig().zones
        self.assertEqual(classify(0, 0, z).name, "ROAD")
        self.assertEqual(classify(14, 0, z).name, "ROAD")
        self.assertEqual(classify(20, 0, z).name, "ROAD_WIDE")
        self.assertEqual(classify(-30, 15, z).name, "REARVIEW_MIRROR")
        self.assertEqual(classify(50, -5, z).name, "LEFT_MIRROR")
        self.assertEqual(classify(-60, -5, z).name, "RIGHT_MIRROR")
        self.assertEqual(classify(0, -20, z).name, "CLUSTER")
        self.assertEqual(classify(-30, -25, z).name, "CENTER_STACK")
        self.assertEqual(classify(0, -40, z).name, "LAP")
        self.assertEqual(classify(-60, 10, z).name, "PASSENGER")
        self.assertEqual(classify(90, 0, z).name, "DRIVER_WINDOW")
        self.assertEqual(classify(0, 30, z).name, "UP")
        self.assertEqual(classify(-100, -40, z).name, "OTHER")

    def test_provisional_margin_widens_far_zones(self):
        z = DmsConfig().zones
        self.assertEqual(classify(0, -34, z).name, "LAP")
        self.assertNotEqual(classify(0, -34, z, 5.0).name, "LAP")
        self.assertEqual(classify(0, -40, z, 5.0).name, "LAP")
        self.assertEqual(classify(77, 0, z).name, "DRIVER_WINDOW")
        self.assertNotEqual(classify(77, 0, z, 5.0).name, "DRIVER_WINDOW")

    def test_driver_relative_mapping(self):
        a = DmsConfig().attention
        self.assertEqual(driver_relative(10.0, -3.0, a), (10.0, -3.0))
        a.image_right_is_driver_left = False
        self.assertEqual(driver_relative(10.0, -3.0, a), (-10.0, -3.0))
        a.image_right_is_driver_left = True
        a.driver_side = "right"
        self.assertEqual(driver_relative(10.0, -3.0, a), (-10.0, -3.0))
        a.driver_side = "left"
        a.rel_yaw_gain = 2.0
        self.assertEqual(driver_relative(10.0, -3.0, a), (20.0, -3.0))

    def test_time_median(self):
        m = TimeMedian(1.0)
        self.assertEqual(m.push(0.0, 5.0), 5.0)             # one sample: the raw value
        self.assertEqual(m.push(0.1, -25.0), -25.0)         # two: still the raw value (a 2-sample median only delays)
        self.assertEqual(m.push(0.2, 1.0), 1.0)
        self.assertEqual(m.push(1.5, 7.0), 7.0)             # the old samples left the window


class RulesTest(unittest.TestCase):
    def setUp(self):
        self.cfg = DmsConfig()
        self.rules = AttentionRules(self.cfg)

    # ---- glance classes ------------------------------------------------------------------
    def test_long_glance_with_gap_tolerance(self):
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        self.assertFalse(ev)
        t, ev, _ = run(self.rules, t, 2.5, *CENTER_STACK)      # centre stack 2.5 s (cabin limit 3.0 s)
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        t, ev, _ = run(self.rules, t, 0.2, 0, 0)          # back to the road briefly (< gap tolerance)
        t, ev, _ = run(self.rules, t, 0.6, *CENTER_STACK)      # 2.5 + 0.2 + 0.6 = 3.3 s -> long glance
        self.assertTrue(of(ev, EventType.LONG_GLANCE))
        t, ev, _ = run(self.rules, t, 0.5, 0, 0)          # back for good
        t, ev, _ = run(self.rules, t, 2.9, *CENTER_STACK)      # a fresh 2.9 s glance: no event
        self.assertFalse(of(ev, EventType.LONG_GLANCE))

    def test_forward_includes_road_wide_at_every_confidence(self):
        # ROAD_WIDE is the windshield: an 18-deg look is never a glance, provisional or confirmed
        t, ev, st = run(self.rules, 0.0, 5.0, 18, 0, confidence="PROVISIONAL")
        self.assertEqual(st[-1].zone, "ROAD_WIDE")
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        t, ev, st = run(self.rules, t, 10.0, 18, 0)
        self.assertEqual(st[-1].zone, "ROAD_WIDE")
        self.assertEqual(st[-1].glance_class, "forward")
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        self.assertFalse(of(ev, EventType.PROLONGED_STARE))

    def test_cabin_limit_3s_and_stare_at_6s(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, ev, st = run(self.rules, t, 7.0, *CENTER_STACK)
        self.assertEqual(st[-1].glance_class, "cabin")
        lg, ps = of(ev, EventType.LONG_GLANCE), of(ev, EventType.PROLONGED_STARE)
        self.assertAlmostEqual(lg[0].value, 3.0, delta=0.05)
        self.assertEqual(lg[0].extra.get("class"), "cabin")
        self.assertAlmostEqual(ps[0].value, 6.0, delta=0.05)

    def test_instrument_limit_4s_and_stare_at_7s(self):
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, ev, st = run(self.rules, t, 3.5, *CLUSTER)        # cluster 3.5 s: allowed (4 s)
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        self.assertEqual(st[-1].glance_class, "driving_task")
        t, ev2, _ = run(self.rules, t, 3.6, *CLUSTER)       # 7.1 s -> long glance at 4 s then prolonged stare at 7 s
        lg, ps = of(ev2, EventType.LONG_GLANCE), of(ev2, EventType.PROLONGED_STARE)
        self.assertAlmostEqual(lg[0].value, 4.0, delta=0.05)
        self.assertAlmostEqual(ps[0].value, 7.0, delta=0.05)

    def test_mirror_is_lateral(self):
        # the mirror boxes also hold level side gaze at the road scene (gaze pitch gain ~0.1): lateral limits
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, ev, st = run(self.rules, t, 11.5, *REARVIEW)
        self.assertEqual((st[-1].zone, st[-1].glance_class), ("REARVIEW_MIRROR", "lateral"))
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        t, ev, _ = run(self.rules, t, 1.0, *REARVIEW)
        self.assertAlmostEqual(of(ev, EventType.LONG_GLANCE)[0].value, 12.0, delta=0.05)
        self.rules.reset()
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, speed_kmh=50.0)
        t, ev, _ = run(self.rules, t, 7.5, 50, -5, speed_kmh=50.0)   # LEFT_MIRROR at 50 km/h: 4 s, stare 7 s
        lg, ps = of(ev, EventType.LONG_GLANCE), of(ev, EventType.PROLONGED_STARE)
        self.assertEqual(lg[0].detail, "LEFT_MIRROR")
        self.assertAlmostEqual(lg[0].value, 4.0, delta=0.05)
        self.assertAlmostEqual(ps[0].value, 7.0, delta=0.05)

    def test_lateral_limit_depends_on_speed(self):
        # outside-world gaze through the side glass: 12 s when the speed is unknown or slow ...
        for speed in (None, 20.0):
            self.rules.reset()
            t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, speed_kmh=speed)
            t, ev, st = run(self.rules, t, 11.5, *SIDE, speed_kmh=speed)
            self.assertEqual(st[-1].glance_class, "lateral")
            self.assertFalse(of(ev, EventType.LONG_GLANCE), speed)
            t, ev, _ = run(self.rules, t, 1.0, *SIDE, speed_kmh=speed)
            lg = of(ev, EventType.LONG_GLANCE)
            self.assertTrue(lg, speed)
            self.assertAlmostEqual(lg[0].value, 12.0, delta=0.05)
        # ... 4 s (stare at 7 s) once the vehicle is known to move >= 30 km/h
        self.rules.reset()
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, speed_kmh=50.0)
        t, ev, _ = run(self.rules, t, 7.5, *SIDE, speed_kmh=50.0)
        lg, ps = of(ev, EventType.LONG_GLANCE), of(ev, EventType.PROLONGED_STARE)
        self.assertAlmostEqual(lg[0].value, 4.0, delta=0.05)
        self.assertAlmostEqual(ps[0].value, 7.0, delta=0.05)
        # no OFF_ROAD_GLANCE: lateral is not far
        self.assertFalse(of(ev, EventType.OFF_ROAD_GLANCE))

    def test_passenger_within_60_is_lateral_beyond_is_cabin(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, ev, st = run(self.rules, t, 3.5, -50, 10)
        self.assertEqual((st[-1].zone, st[-1].glance_class), ("PASSENGER", "lateral"))
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        t, _, _ = run(self.rules, t, 1.0, 0, 0)
        t, ev, st = run(self.rules, t, 3.5, -70, 10)
        self.assertEqual((st[-1].zone, st[-1].glance_class), ("PASSENGER", "cabin"))
        self.assertTrue(of(ev, EventType.LONG_GLANCE))

    def test_glance_takes_the_most_severe_class(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, ev, _ = run(self.rules, t, 5.0, *SIDE)                # lateral 5 s: silent (12 s)
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        t, ev, st = run(self.rules, t, 0.2, *LAP)                # the same glance reaches the lap: cabin, 5 s >= 3 s
        lg = of(ev, EventType.LONG_GLANCE)
        self.assertTrue(lg)
        self.assertEqual(lg[0].extra.get("class"), "cabin")
        t, ev, st = run(self.rules, t, 0.5, *SIDE)               # back to the side: still a cabin glance
        self.assertEqual(st[-1].glance_class, "cabin")

    def test_long_side_glance_while_provisional(self):
        # side gaze and mirrors are lateral: 4.3 s is silent with an unknown speed, voiced at 50 km/h,
        # also before the reference confirms
        for left in (30.0, -30.0, 50.0, -50.0):
            for speed, expect in ((None, False), (50.0, True)):
                self.rules.reset()
                t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0, confidence="PROVISIONAL", speed_kmh=speed)
                t, ev, _ = run(self.rules, t, 4.3, left, 0, confidence="PROVISIONAL", speed_kmh=speed)
                self.assertEqual(bool(of(ev, EventType.LONG_GLANCE)), expect, (left, speed))

    # ---- lateral eye-head coupling guard ---------------------------------------------------
    def test_lateral_guard_head_at_rest_is_silent(self):
        # a reference offset reads straight-ahead driving as a sustained side glance with the head at rest
        self.cfg.attention.lateral_head_min_deg = 8.0
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_dev=2.0)
        t, ev, st = run(self.rules, t, 20.0, *SIDE, head_dev=3.0)
        self.assertEqual(st[-1].glance_class, "lateral")
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        self.assertFalse(of(ev, EventType.PROLONGED_STARE))
        self.rules.reset()                                           # also at speed (4-s limit)
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_dev=2.0, speed_kmh=50.0)
        t, ev, _ = run(self.rules, t, 8.0, *SIDE, head_dev=3.0, speed_kmh=50.0)
        self.assertFalse(of(ev, EventType.LONG_GLANCE))

    def test_lateral_guard_turned_head_fires(self):
        self.cfg.attention.lateral_head_min_deg = 8.0
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_dev=2.0)
        t, ev, _ = run(self.rules, t, 13.0, *SIDE, head_dev=20.0)    # the head carries a real side look
        lg = of(ev, EventType.LONG_GLANCE)
        self.assertTrue(lg)
        self.assertAlmostEqual(lg[0].value, 12.0, delta=0.05)

    def test_lateral_guard_does_not_touch_cabin_or_instrument(self):
        self.cfg.attention.lateral_head_min_deg = 8.0
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_dev=2.0)
        t, ev, _ = run(self.rules, t, 5.0, *SIDE, head_dev=3.0)
        t, ev, _ = run(self.rules, t, 0.2, *LAP, head_dev=3.0)       # escalates to cabin: no guard
        self.assertTrue(of(ev, EventType.LONG_GLANCE))
        t, _, _ = run(self.rules, t, 2.0, 0, 0, head_dev=2.0)
        t, ev, _ = run(self.rules, t, 4.5, *CLUSTER, head_dev=3.0)   # eye-only cluster look: driving_task, no guard
        self.assertTrue(of(ev, EventType.LONG_GLANCE))

    # ---- head-pitch override -------------------------------------------------------------
    def test_look_down_with_gaze_reading_road(self):
        # vertical blindness: the gaze still reads ROAD while the head is dropped toward the lap;
        # the 1-s pitch median enters LOOK_DOWN about 0.5 s into the dip
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        t, ev, st = run(self.rules, t, 4.0, 0, 0, head_pitch=-15.0)
        self.assertEqual((st[-1].zone, st[-1].zone_kind, st[-1].glance_class), ("LOOK_DOWN", "far", "cabin"))
        self.assertTrue(st[-1].look_down)
        lg = of(ev, EventType.LONG_GLANCE)
        self.assertAlmostEqual(lg[0].value, 3.0, delta=0.05)
        self.assertLess(lg[0].t - 5.0, 3.7)
        far = of(ev, EventType.OFF_ROAD_GLANCE)
        self.assertEqual(len(far), 1)
        self.assertEqual(far[0].detail, "LOOK_DOWN")
        self.assertFalse(far[0].extra.get("audible", True))

    def test_look_down_with_unusable_gaze_is_off_road_not_a_hold(self):
        # lowered lids make the gaze unusable: the head pitch still says "looking down"
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        t, ev, st = run(self.rules, t, 3.0, 0, 0, usable=False, head_pitch=-15.0)
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        self.assertEqual(st[-1].zone, "LOOK_DOWN")
        self.assertTrue(math.isnan(st[-1].left_deg) and math.isnan(st[-1].up_deg))
        t, ev, st = run(self.rules, t, 1.0, 0, 0, usable=False, head_pitch=-15.0)
        lg = of(ev, EventType.LONG_GLANCE)
        self.assertTrue(lg)
        self.assertAlmostEqual(lg[0].value, 3.0, delta=0.05)

    def test_look_down_hysteresis(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        t, _, st = run(self.rules, t, 1.0, 0, 0, head_pitch=-11.0)   # above the entry threshold
        self.assertFalse(st[-1].look_down)
        self.assertEqual(st[-1].zone, "ROAD")
        t, _, st = run(self.rules, t, 1.0, 0, 0, head_pitch=-13.0)   # enters
        self.assertTrue(st[-1].look_down)
        t, _, st = run(self.rules, t, 1.0, 0, 0, head_pitch=-10.0)   # stays (exit above -9)
        self.assertTrue(st[-1].look_down)
        self.assertEqual(st[-1].zone, "LOOK_DOWN")
        t, _, st = run(self.rules, t, 1.0, 0, 0, head_pitch=-8.0)    # exits
        self.assertFalse(st[-1].look_down)
        self.assertEqual(st[-1].zone, "ROAD")

    def test_single_frame_pitch_dips_do_not_enter_look_down(self):
        # the aux head pitch jumping 5-28 deg frame to frame (LBW Subject26_1)
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        noisy = lambda k: -25.0 if k % 3 == 0 else (-6.0 if k % 3 == 1 else 3.0)   # a dip every third frame
        t, ev, st = run(self.rules, t, 20.0, 0, 0, head_pitch=noisy)
        self.assertFalse(any(s.look_down for s in st))
        for etype in (EventType.LONG_GLANCE, EventType.PROLONGED_STARE, EventType.PHONE_PATTERN, EventType.OFF_ROAD_GLANCE):
            self.assertFalse(of(ev, etype), etype)
        # a sustained dip (from a clean window) still enters, after the filter delay (about half the 1-s window)
        t, _, _ = run(self.rules, t, 2.0, 0, 0, head_pitch=0.0)
        t, ev, st = run(self.rules, t, 2.0, 0, 0, head_pitch=-15.0)
        first = next(k for k, s in enumerate(st) if s.look_down)
        self.assertGreater(first / 30.0, 0.3)
        self.assertLess(first / 30.0, 0.7)
        self.assertTrue(st[-1].look_down)

    def test_head_down_rule_uses_the_raw_pitch(self):
        # A6 HEAD_DOWN is unchanged: raw pitch, eyes unreadable -> audible at 4 s
        t, ev, _ = run(self.rules, 0.0, 4.5, 0, 0, usable=False, confidence="NONE", head_dev=25.0, head_pitch=-25.0)
        self.assertAlmostEqual(of(ev, EventType.HEAD_DOWN)[0].value, 4.0, delta=0.05)

    def test_look_up(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        t, ev, st = run(self.rules, t, 1.0, 0, 0, head_pitch=22.0)
        self.assertEqual((st[-1].zone, st[-1].glance_class), ("LOOK_UP", "cabin"))
        self.assertFalse(st[-1].look_down)
        t, ev, st = run(self.rules, t, 1.0, 0, 0, head_pitch=17.0)   # stays (exit below 15)
        self.assertEqual(st[-1].zone, "LOOK_UP")
        t, ev, st = run(self.rules, t, 2.0, 0, 0, head_pitch=17.0)   # ~3.5 s -> cabin long glance
        self.assertTrue(of(ev, EventType.LONG_GLANCE))
        t, ev, st = run(self.rules, t, 1.0, 0, 0, head_pitch=14.0)
        self.assertEqual(st[-1].zone, "ROAD")

    def test_override_needs_calibration(self):
        t, ev, st = run(self.rules, 0.0, 4.0, 0, 0, usable=False, confidence="NONE", head_pitch=-15.0)
        self.assertFalse(st[-1].look_down)
        self.assertEqual(st[-1].glance_class, "none")
        self.assertFalse(of(ev, EventType.LONG_GLANCE))

    def test_brief_look_down_is_silent(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        t, ev, _ = run(self.rules, t, 1.5, 0, 0, head_pitch=-15.0)
        t, ev2, _ = run(self.rules, t, 5.0, 0, 0, head_pitch=0.0)
        for etype in (EventType.LONG_GLANCE, EventType.PROLONGED_STARE, EventType.PHONE_PATTERN, EventType.VATS_DISTRACTION):
            self.assertFalse(of(ev + ev2, etype), etype)

    # ---- far glances and the phone pattern ------------------------------------------------
    def test_far_glance_is_info_once_and_phone_pattern(self):
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        all_ev = []
        for _ in range(3):
            t, ev, _ = run(self.rules, t, 1.0, *LAP)       # lap glances (1.0 s)
            all_ev += ev
            t, ev, _ = run(self.rules, t, 3.0, 0, 0)
            all_ev += ev
        far = of(all_ev, EventType.OFF_ROAD_GLANCE)
        self.assertEqual(len(far), 3)
        self.assertTrue(all(not e.extra.get("audible", True) for e in far))
        self.assertTrue(of(all_ev, EventType.PHONE_PATTERN))
        t, ev, _ = run(self.rules, t, 1.2, *LAP)           # a 1.2 s lap glance: one info event, never audible
        far = of(ev, EventType.OFF_ROAD_GLANCE)
        self.assertEqual(len(far), 1)
        self.assertFalse(far[0].extra.get("audible", True))

    def test_phone_pattern_from_head_down_glances(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        all_ev = []
        for _ in range(3):
            t, ev, _ = run(self.rules, t, 1.0, 0, 0, head_pitch=-15.0)
            all_ev += ev
            t, ev, _ = run(self.rules, t, 3.0, 0, 0, head_pitch=0.0)
            all_ev += ev
        self.assertTrue(of(all_ev, EventType.PHONE_PATTERN))
        self.assertFalse(of(all_ev, EventType.LONG_GLANCE))

    def test_no_phone_pattern_for_short_or_center_stack_glances(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        all_ev = []
        for _ in range(3):
            t, ev, _ = run(self.rules, t, 0.4, 0, 0, head_pitch=-15.0)   # 0.4 s look downs
            all_ev += ev
            t, ev, _ = run(self.rules, t, 3.0, 0, 0, head_pitch=0.0)
            all_ev += ev
        self.assertFalse(of(all_ev, EventType.PHONE_PATTERN))
        self.rules.reset()
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0)
        all_ev = []
        for _ in range(3):
            t, ev, _ = run(self.rules, t, 1.0, *CENTER_STACK)    # centre-stack glances no longer count
            all_ev += ev
            t, ev, _ = run(self.rules, t, 3.0, 0, 0)
            all_ev += ev
        self.assertFalse(of(all_ev, EventType.PHONE_PATTERN))

    def test_far_rules_run_while_provisional_with_margin(self):
        t, ev, _ = run(self.rules, 0.0, 1.0, 0, -34, confidence="PROVISIONAL")
        self.assertFalse(of(ev, EventType.OFF_ROAD_GLANCE))
        t, ev, _ = run(self.rules, t, 1.0, 0, -45, confidence="PROVISIONAL")
        self.assertTrue(of(ev, EventType.OFF_ROAD_GLANCE))
        t, ev, _ = run(self.rules, t, 3.0, *CENTER_STACK, confidence="PROVISIONAL")
        self.assertTrue(of(ev, EventType.LONG_GLANCE))   # A2 runs while provisional too

    # ---- low frame rate --------------------------------------------------------------------
    def _lap_look(self, fps: float) -> None:
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, fps=fps)
        t, ev, _ = run(self.rules, t, 2.0, *LAP, fps=fps)     # a 2-s lap look: silent
        self.assertFalse(of(ev, EventType.LONG_GLANCE), fps)
        t, _, _ = run(self.rules, t, 3.0, 0, 0, fps=fps)
        t, ev, _ = run(self.rules, t, 4.0, *LAP, fps=fps)     # a 4-s lap look: long glance at 3 s
        lg = of(ev, EventType.LONG_GLANCE)
        self.assertTrue(lg, fps)
        self.assertAlmostEqual(lg[0].value, 3.0, delta=0.05)

    def test_lap_look_30hz(self):
        self._lap_look(30.0)

    def test_lap_look_1hz(self):
        self.rules.max_dt = 2.5   # the monitor widens the dt clip to 2.5 x the frame period
        self._lap_look(1.0)

    def test_phone_pattern_1hz(self):
        self.rules.max_dt = 2.5
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, fps=1.0)
        all_ev = []
        for _ in range(3):
            t, ev, _ = run(self.rules, t, 2.0, *LAP, fps=1.0)    # two lap frames 1 s apart: a 1-s glance
            all_ev += ev
            t, ev, _ = run(self.rules, t, 3.0, 0, 0, fps=1.0)
            all_ev += ev
        self.assertTrue(of(all_ev, EventType.PHONE_PATTERN))
        self.assertFalse(of(all_ev, EventType.LONG_GLANCE))

    # ---- accumulation, buffer, display ------------------------------------------------------
    def test_vats_accumulation(self):
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        all_ev = []
        for _ in range(6):
            t, ev, _ = run(self.rules, t, 1.8, *CENTER_STACK)  # 1.8 s glances, never a long glance
            all_ev += ev
            t, ev, _ = run(self.rules, t, 1.0, 0, 0)
            all_ev += ev
        self.assertFalse(of(all_ev, EventType.LONG_GLANCE))
        self.assertTrue(of(all_ev, EventType.VATS_DISTRACTION))  # 10.8 s off road in 16.8 s

    def test_vats_counts_lateral_only_when_moving(self):
        # two 8-s side looks within 30 s (an intersection): no VATS without a known speed >= 30 km/h;
        # cabin frames keep counting at any speed (test_vats_accumulation)
        for speed, expect in ((None, False), (20.0, False), (50.0, True)):
            self.rules.reset()
            t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, speed_kmh=speed)
            all_ev = []
            for left in (30.0, -35.0):
                t, ev, _ = run(self.rules, t, 8.0, left, 0, speed_kmh=speed)
                all_ev += ev
                t, ev, _ = run(self.rules, t, 2.0, 0, 0, speed_kmh=speed)
                all_ev += ev
            self.assertEqual(bool(of(all_ev, EventType.VATS_DISTRACTION)), expect, speed)

    def test_vats_counts_head_down_frames_without_gaze(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0, head_pitch=0.0)
        all_ev = []
        for _ in range(7):
            t, ev, _ = run(self.rules, t, 1.8, 0, 0, usable=False, head_pitch=-15.0)
            all_ev += ev
            t, ev, _ = run(self.rules, t, 1.0, 0, 0, head_pitch=0.0)
            all_ev += ev
        self.assertFalse(of(all_ev, EventType.LONG_GLANCE))
        self.assertTrue(of(all_ev, EventType.VATS_DISTRACTION))
        self.assertTrue(of(all_ev, EventType.ATTENTION_BUFFER_EMPTY))   # AttenD depletes on them too

    def test_attend_buffer_dynamics(self):
        t, ev, st = run(self.rules, 0.0, 3.0, 0, 0)
        self.assertAlmostEqual(st[-1].buffer_s, 2.0, places=2)
        t, ev, st = run(self.rules, t, 1.0, *CENTER_STACK)
        self.assertAlmostEqual(st[-1].buffer_s, 1.0, delta=0.1)
        t, ev, st = run(self.rules, t, 1.0, *REARVIEW)      # mirror: 1 s delay before it decreases
        self.assertAlmostEqual(st[-1].buffer_s, 1.0, delta=0.1)
        t, ev, st = run(self.rules, t, 1.2, *REARVIEW)
        self.assertLess(st[-1].buffer_s, 0.05)
        self.assertTrue(of(ev, EventType.ATTENTION_BUFFER_EMPTY))
        t, ev, st = run(self.rules, t, 1.0, 0, 0)
        self.assertAlmostEqual(st[-1].buffer_s, 0.9, delta=0.1)   # refill after 0.1 s latency

    def test_exposure_glance_count_and_road_share(self):
        t, _, st = run(self.rules, 0.0, 20.0, 0, 0)
        self.assertIsNone(st[-1].road_share_60s)                  # < 30 s of readings
        t, _, st = run(self.rules, t, 20.0, 0, 0)
        self.assertAlmostEqual(st[-1].road_share_60s, 1.0, places=6)
        self.assertEqual((st[-1].exposure_60s, st[-1].offroad_glances_60s, st[-1].glance_class), (0.0, 0, "forward"))
        t, _, _ = run(self.rules, t, 1.0, *CENTER_STACK)          # cabin 1 s: weight 1.0
        t, _, _ = run(self.rules, t, 3.0, 0, 0)
        t, _, _ = run(self.rules, t, 1.0, *CLUSTER)               # instrument 1 s: weight 0.25
        t, _, _ = run(self.rules, t, 3.0, 0, 0)
        t, _, _ = run(self.rules, t, 1.0, *REARVIEW)              # mirror (lateral) 1 s: weight 0.5
        t, _, st = run(self.rules, t, 3.0, 0, 0)
        self.assertAlmostEqual(st[-1].exposure_60s, 1.75, delta=0.05)
        self.assertEqual(st[-1].offroad_glances_60s, 3)
        self.assertAlmostEqual(st[-1].road_share_60s, 49.0 / 52.0, delta=0.01)
        t, _, st = run(self.rules, t, 4.0, *CENTER_STACK)         # 4 s cabin: 2 s x 1 + 2 s x 2
        self.assertAlmostEqual(st[-1].exposure_60s, 1.75 + 6.0, delta=0.1)
        self.assertEqual(st[-1].offroad_glances_60s, 4)
        t, _, st = run(self.rules, t, 0.2, *CENTER_STACK)         # still the same glance
        self.assertEqual(st[-1].offroad_glances_60s, 4)
        t, _, st = run(self.rules, t, 65.0, 0, 0)                 # everything left the window
        self.assertAlmostEqual(st[-1].exposure_60s, 0.0, places=6)
        self.assertEqual(st[-1].offroad_glances_60s, 0)
        self.assertAlmostEqual(st[-1].road_share_60s, 1.0, places=6)

    def test_short_excursion_not_counted(self):
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, _, _ = run(self.rules, t, 0.2, *CENTER_STACK)
        t, _, st = run(self.rules, t, 2.0, 0, 0)
        self.assertEqual(st[-1].offroad_glances_60s, 0)

    # ---- head rules and holds --------------------------------------------------------------
    def test_head_rules_without_gaze(self):
        # eyes unreadable: the head rules are the fallback and become audible after head_rule_audible_s (4 s)
        t, ev, _ = run(self.rules, 0.0, 3.0, 0, 0, usable=False, confidence="NONE", head_dev=40.0, head_pitch=-5.0)
        self.assertFalse(of(ev, EventType.HEAD_TURNED))
        t, ev, _ = run(self.rules, t, 1.5, 0, 0, usable=False, confidence="NONE", head_dev=40.0, head_pitch=-5.0)
        turned = of(ev, EventType.HEAD_TURNED)
        self.assertTrue(turned)
        self.assertTrue(turned[0].extra.get("audible", True))
        t, ev, _ = run(self.rules, t, 4.5, 0, 0, usable=False, confidence="NONE", head_dev=25.0, head_pitch=-25.0)
        types = [e.type for e in ev]
        self.assertIn(EventType.HEAD_DOWN, types)
        self.assertNotIn(EventType.HEAD_TURNED, types)

    def test_head_rules_silent_while_gaze_is_readable(self):
        # a normal mirror check turns the head 45 deg with a readable gaze: logged at 2 s, never voiced
        self.rules.reset()
        t, ev, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, ev, _ = run(self.rules, t, 2.5, *REARVIEW, head_dev=45.0, head_pitch=0.0)
        turned = of(ev, EventType.HEAD_TURNED)
        self.assertTrue(turned)
        self.assertFalse(turned[0].extra.get("audible", True))

    def test_unusable_gaze_holds_then_resets(self):
        t, ev, _ = run(self.rules, 0.0, 3.0, 0, 0)
        t, ev, _ = run(self.rules, t, 2.5, *CENTER_STACK)
        t, ev, st = run(self.rules, t, 1.0, 0, 0, usable=False)   # hold: unreadable time counts neither way
        self.assertEqual(st[-1].glance_class, "none")
        t, ev, st = run(self.rules, t, 0.3, *CENTER_STACK)              # 2.8 s observed: not yet
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        t, ev, st = run(self.rules, t, 0.4, *CENTER_STACK)              # 3.2 s observed -> long glance
        self.assertTrue(of(ev, EventType.LONG_GLANCE))
        t, ev, _ = run(self.rules, t, 2.5, 0, 0, usable=False)   # > 2 s unusable: reset
        t, ev, _ = run(self.rules, t, 1.0, *CENTER_STACK)
        self.assertFalse(of(ev, EventType.LONG_GLANCE))

    def test_stream_gap_is_a_hold(self):
        # LBW sessions drop frames for seconds: the missing time is unknown, not glance time
        t, _, _ = run(self.rules, 0.0, 5.0, 0, 0)
        t, _, _ = run(self.rules, t, 1.0, *CENTER_STACK)
        t, _, _ = run(self.rules, t, 1.0 / 30.0, 0, 0)                        # one road frame, then 2.2 s without frames
        t, ev, _ = run(self.rules, t + 2.2 - 1.0 / 30.0, 0.4, *CENTER_STACK)
        self.assertFalse(of(ev, EventType.LONG_GLANCE))                     # ~1.9 s observed, not 3.6 s
        t, ev, _ = run(self.rules, t, 1.5, *CENTER_STACK)                     # the glance goes on: 3 s observed
        self.assertTrue(of(ev, EventType.LONG_GLANCE))
        t, ev, _ = run(self.rules, t + 10.0, 2.5, *CENTER_STACK)              # a 10-s gap starts the glance over
        self.assertFalse(of(ev, EventType.LONG_GLANCE))
        self.assertFalse(of(ev, EventType.PROLONGED_STARE))

    def test_gaze_concentration_info(self):
        t, ev, st = run(self.rules, 0.0, 65.0, 0, 0)
        self.assertTrue(of(ev, EventType.GAZE_CONCENTRATION))
        self.assertGreaterEqual(st[-1].prc, 0.99)

    def test_gaze_sd_of_an_off_centre_steady_gaze(self):
        # a steady gaze at (-10, -5) with 1-deg noise per axis: the SD is the noise (~1.4 deg); a clamped
        # (non-negative) mean turned the offset itself into the SD (~11 deg)
        import numpy as np
        rng = np.random.default_rng(7)
        st = None
        for k in range(int(65.0 * 30)):
            t = (k + 1) / 30.0
            rel = (-10.0 + rng.normal(0.0, 1.0), -5.0 + rng.normal(0.0, 1.0))
            st = self.rules.update(t, rel, True, None, None, "CONFIRMED")
        self.assertIsNotNone(st.gaze_sd_deg)
        self.assertLess(st.gaze_sd_deg, 2.5)
        self.assertGreater(st.gaze_sd_deg, 0.5)


if __name__ == "__main__":
    unittest.main()
