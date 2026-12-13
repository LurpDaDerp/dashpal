"""The deviation-dependent single-glance limit (decision.glance_curve), the VATS radius rule (decision.vats_min_r), the
distance-dependent no-return escalation (alerts.no_return_ref_s, unresponsive_after_max_s) and the faster level steps of a
no-return critical (adapter.critical_step_no_return_s), in dms and the C twin.

Product zone: true_deg 20 / 20 / 15 / 30 with the gains 0.69 / 0.69 / 0.412 / 0.2667, so in model degrees 13.8 left,
13.8 right, 6.18 up, 8.0 down; head zone 30 / 30 / 20 / 30. A test glance is given by its true-degree deviation E on the
curve's axis: model yaw = E / 20 x 13.8, model pitch = -E / 30 x 8.0 (down).

Curves (the owner's numbers with the research amendment): left / right 3.5 s up to 20 deg, linear to 2.0 s at 60 deg and on
with that slope to the 1.5 s floor; up 3.5 s flat; down 2.0 s up to 25 deg, linear to 1.5 s at 35 deg and beyond;
force_down and lost_off frames 1.5 s; +1.0 s at a known speed below 50 km/h.
"""
from __future__ import annotations

import ctypes
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dms import config as C  # noqa: E402
from dms.adapter import Adapter  # noqa: E402
from dms.alerts import AlertMachine  # noqa: E402
from dms.decision import DecisionLayer, FrameIn  # noqa: E402
from dms.engine import Engine  # noqa: E402
from dms.events import Event  # noqa: E402
from engine4_synth import Seg, calibrated_driver, events, run  # noqa: E402

CFG = C.load()
D = CFG["decision"]
B = DecisionLayer(D).gaze_bounds()            # model degrees: left, right, up, down


def yaw_of(e_true, side="left"):
    return e_true / D["true_deg"][0] * B[0] if side == "left" else -e_true / D["true_deg"][1] * B[1]


def pitch_of(e_true, side="down"):
    return -e_true / D["true_deg"][3] * B[3] if side == "down" else e_true / D["true_deg"][2] * B[2]


def t_lr(e):
    x = 3.5 if e <= 20 else 3.5 + (e - 20) * (2.0 - 3.5) / (60 - 20)
    return max(x, 1.5)


def t_dn(e):
    x = 2.0 if e <= 25 else 2.0 + (e - 25) * (1.5 - 2.0) / (35 - 25)
    return max(x, 1.5)


def layer(**over):
    cfg = C.load()["decision"]
    cfg.update(over)
    return DecisionLayer(cfg)


def frame(t, dy=0.0, dp=0.0, hy=0.0, hp=0.0, speed=math.nan, data="face", level="both", lost_off=False, force_down=False):
    return FrameIn(t, data, True, level, dy, dp, hy, hp, lost_off, speed, force_down)


def limit_at(dy=0.0, dp=0.0, hy=0.0, hp=0.0, speed=math.nan, **kw):
    """The single_limit_s of one off-road frame after an on-road one."""
    dl = layer()
    dl.step(frame(0.0, speed=speed))
    o = dl.step(frame(0.1, dy, dp, hy, hp, speed=speed, **kw))
    assert o.offroad is True, (dy, dp, hy, hp, kw)
    return o.single_limit_s


class Constants(unittest.TestCase):
    def test_zone_and_pins(self):
        self.assertEqual(tuple(D["true_deg"]), (20.0, 20.0, 15.0, 30.0))
        self.assertEqual(tuple(D["gain"]), (0.69, 0.69, 0.412, 0.2667))
        for got, want in zip(B, (13.8, 13.8, 6.18, 8.001)):
            self.assertAlmostEqual(got, want, places=9)
        self.assertEqual(tuple(D["head_deg"]), (30.0, 30.0, 20.0, 30.0))
        # the look-down cue keeps today's 8.0 model degrees (it followed the old down boundary 0.2667 x 30)
        self.assertEqual(CFG["drowsy"]["look_down_deg"], 8.0)
        self.assertTrue(D["glance_curve"])
        self.assertEqual((D["vats_min_r"], CFG["alerts"]["unresponsive_after_s"], CFG["alerts"]["unresponsive_after_max_s"],
                          CFG["alerts"]["no_return_ref_s"], CFG["adapter"]["critical_step_no_return_s"]), (1.5, 2.0, 3.0, 1.5, 1.5))

    def test_reference_mode_keeps_the_old_rules(self):
        r = C.reference_mode()
        self.assertEqual(tuple(r["decision"]["true_deg"]), (30.0,) * 4)
        self.assertEqual(tuple(r["decision"]["head_deg"]), (30.0,) * 4)
        self.assertFalse(r["decision"]["down_fused"])
        self.assertFalse(r["decision"]["away_latch"])
        self.assertFalse(r["decision"]["glance_curve"])
        self.assertIsNone(r["decision"]["vats_min_r"])
        self.assertEqual(r["alerts"]["unresponsive_after_s"], 3.0)
        self.assertIsNone(r["alerts"]["no_return_ref_s"])


class Limit(unittest.TestCase):
    def test_left_right(self):
        for side in ("left", "right"):
            for e, want in ((20.5, 3.48125), (30, 3.125), (55, 2.1875), (60, 2.0), (70, 1.625), (80, 1.5), (100, 1.5)):
                with self.subTest(side=side, e=e):
                    self.assertAlmostEqual(limit_at(dy=yaw_of(e, side)), want, places=9)
                    self.assertAlmostEqual(t_lr(e), want, places=12)

    def test_up_is_flat(self):
        for e in (16, 25, 40, 70):
            with self.subTest(e=e):
                self.assertAlmostEqual(limit_at(dp=pitch_of(e, "up")), 3.5, places=9)

    def test_down(self):
        # the gaze down boundary is 30 true deg: 31, 33, 35, 50 (the curve's near part is tested on the fused channel)
        for e, want in ((31, 1.7), (33, 1.6), (35, 1.5), (50, 1.5)):
            with self.subTest(e=e):
                self.assertAlmostEqual(limit_at(dp=pitch_of(e)), want, places=9)

    def test_diagonals_blend_by_direction(self):
        # equal normalised components: w = 1/2; E_lr = r x 20, E_dn = r x 30
        for r in (1.2, 2.0, 3.0):
            u = v = r / math.sqrt(2.0)
            with self.subTest(r=r, kind="down-left"):
                want = 0.5 * t_lr(r * 20) + 0.5 * t_dn(r * 30)
                self.assertAlmostEqual(limit_at(dy=u * B[0], dp=-v * B[3]), want, places=9)
            with self.subTest(r=r, kind="up-right"):
                want = 0.5 * t_lr(r * 20) + 0.5 * 3.5
                self.assertAlmostEqual(limit_at(dy=-u * B[1], dp=v * B[2]), want, places=9)
        # mostly sideways (u = 2, v = -1): w = 1/5
        r = math.hypot(2.0, 1.0)
        self.assertAlmostEqual(limit_at(dy=2.0 * B[0], dp=-1.0 * B[3]), 0.8 * t_lr(r * 20) + 0.2 * t_dn(r * 30), places=9)

    def test_head_channel(self):
        # head zone 30 deg each way: a 40 deg head turn is r 4/3, E_lr = r x 30 = 40 deg
        self.assertAlmostEqual(limit_at(hy=40.0), t_lr(40), places=9)
        self.assertAlmostEqual(limit_at(hy=-70.0), t_lr(70), places=9)
        self.assertAlmostEqual(limit_at(hp=-40.0), t_dn(40), places=9)      # E_dn = r x 30 = 40
        self.assertAlmostEqual(limit_at(hp=25.0), 3.5, places=9)             # the head zone's up boundary is 20 deg

    def test_both_channels_take_the_smaller(self):
        self.assertAlmostEqual(limit_at(dy=yaw_of(30), hy=70.0), t_lr(70), places=9)     # head far, gaze near
        self.assertAlmostEqual(limit_at(dy=yaw_of(70), hy=40.0), t_lr(70), places=9)     # gaze far, head near
        self.assertAlmostEqual(limit_at(dy=yaw_of(30), hy=10.0), t_lr(30), places=9)     # head inside: the gaze alone

    def test_speed_tiers(self):
        e = yaw_of(70)
        self.assertAlmostEqual(limit_at(dy=e, speed=30.0), t_lr(70) + 1.0, places=9)
        self.assertAlmostEqual(limit_at(dy=e, speed=49.9), t_lr(70) + 1.0, places=9)
        self.assertAlmostEqual(limit_at(dy=e, speed=50.0), t_lr(70), places=9)
        self.assertAlmostEqual(limit_at(dy=e, speed=90.0), t_lr(70), places=9)
        self.assertAlmostEqual(limit_at(dy=e), t_lr(70), places=9)

    def test_force_down_and_lost_off(self):
        self.assertEqual(limit_at(force_down=True, level="head", dy=math.nan, dp=math.nan), 1.5)
        self.assertEqual(limit_at(force_down=True, level="head", dy=math.nan, dp=math.nan, speed=30.0), 2.5)
        self.assertEqual(limit_at(data="face_lost", lost_off=True, dy=math.nan, dp=math.nan, hy=math.nan, hp=math.nan), 1.5)

    def test_on_road_frame_reports_the_boundary_limit(self):
        dl = layer()
        self.assertEqual(dl.step(frame(0.0)).single_limit_s, 3.5)
        self.assertEqual(dl.step(frame(0.1, speed=30.0)).single_limit_s, 4.5)

    def test_hysteresis_band_uses_the_near_value(self):
        dl = layer(hyst_frac=0.1)                         # the mechanism (the product runs 0)
        dl.step(frame(0.0))
        self.assertTrue(dl.step(frame(0.1, dy=yaw_of(70))).offroad)
        o = dl.step(frame(0.2, dy=0.95 * B[0]))           # inside the boundary, outside 90 % of it: still off the road
        self.assertTrue(o.offroad)
        self.assertEqual(o.single_limit_s, 3.5)
        o = dl.step(frame(0.3, dy=0.85 * B[0]))           # inside 90 %: back on the road
        self.assertFalse(o.offroad)


def fire_time(script, **over):
    dl = layer(**over)
    for t, dy, dp in script:
        o = dl.step(frame(t, dy, dp))
        for e in o.events:
            if e.kind == "distraction_start" and e.cause == "long_glance":
                return e.t, e.t_onset, dl
    return None, None, dl


def glance_script(parts, step=0.1):
    """on-road frames 0.0-1.0, then parts = [(n_frames, dy, dp)], then on-road for 1 s."""
    fr, t = [], 0.0
    for _ in range(11):
        fr.append((round(t, 6), 0.0, 0.0))
        t += step
    t = 1.1
    for n, dy, dp in parts:
        for _ in range(n):
            fr.append((round(t, 6), dy, dp))
            t += step
    for _ in range(10):
        fr.append((round(t, 6), 0.0, 0.0))
        t += step
    return fr


class Integrator(unittest.TestCase):
    def test_constant_far_glance(self):
        # first off-road frame 1.1 (glance from 1.05): 1.625 s is reached at the frame 2.7
        t, t0, _ = fire_time(glance_script([(40, yaw_of(70), 0.0)]))
        self.assertAlmostEqual(t0, 1.05, places=9)
        self.assertAlmostEqual(t, 2.7, places=9)

    def test_deviation_changing_during_the_glance(self):
        # 1.0 s near (E 20.5: 3.48 s; frames 1.1-2.0, glance from 1.05: 0.95 s plus the frame to 2.0) then far (1.625 s)
        t, t0, _ = fire_time(glance_script([(10, yaw_of(20.5), 0.0), (40, yaw_of(70), 0.0)]))
        i_near = 0.95 / t_lr(20.5)
        n_far = math.ceil((1.0 - i_near) * 1.625 / 0.1 - 1e-9)
        self.assertAlmostEqual(t, round(2.0 + 0.1 * n_far, 6), places=9)
        t_near, _, _ = fire_time(glance_script([(50, yaw_of(20.5), 0.0)]))
        t_far, _, _ = fire_time(glance_script([(50, yaw_of(70), 0.0)]))
        self.assertLess(t_far, t)
        self.assertLess(t, t_near)

    def test_glance_curve_off_is_the_speed_tiers(self):
        # glance_curve false: every glance warns at single_glance_speed_unknown_s (2.5 s), near or far
        for e in (20.5, 70):
            t, t0, _ = fire_time(glance_script([(40, yaw_of(e), 0.0)]), glance_curve=False)
            with self.subTest(e=e):
                self.assertAlmostEqual(t - t0, 2.55, places=9)       # first frame past 2.5 s (frames 0.1 s apart)


def vats_after(parts, **over):
    dl = layer(**over)
    acc = []
    for t, dy, dp in glance_script(parts):
        acc.append(dl.step(frame(t, dy, dp)).vats_s)
    return acc[-1]


class VatsRadius(unittest.TestCase):
    def test_below_and_above(self):
        self.assertEqual(vats_after([(20, yaw_of(25), 0.0)]), 0.0)                  # r 1.25: no VATS time
        self.assertAlmostEqual(vats_after([(20, yaw_of(40), 0.0)]), 2.0, places=9)   # r 2.0: all of it
        self.assertAlmostEqual(vats_after([(20, yaw_of(25), 0.0)], vats_min_r=None), 2.0, places=9)   # null: today's rule
        self.assertAlmostEqual(vats_after([(20, yaw_of(25), 0.0)], vats_min_r=1.0), 2.0, places=9)

    def test_down_zone_counts_at_any_radius(self):
        self.assertAlmostEqual(vats_after([(20, 0.0, pitch_of(32))]), 2.0, places=9)        # r 1.07, down

    def test_crossing_starts_and_ends_half_way(self):
        # r 1.25 for 1 s, then r 2.0 for 1 s: the counted stretch runs from half-way between the two to half-way back on
        self.assertAlmostEqual(vats_after([(10, yaw_of(25), 0.0), (10, yaw_of(40), 0.0)]), 1.0, places=9)
        # r 2.0 first, then r 1.25: from the glance's start to half-way between the two
        self.assertAlmostEqual(vats_after([(10, yaw_of(40), 0.0), (10, yaw_of(25), 0.0)]), 1.0, places=9)
        # in and out twice
        self.assertAlmostEqual(vats_after([(5, yaw_of(25), 0.0), (5, yaw_of(40), 0.0), (5, yaw_of(25), 0.0), (5, yaw_of(40), 0.0)]),
                               1.0, places=9)

    def test_head_off_counts(self):
        dl = layer()
        for i in range(11):
            dl.step(frame(0.1 * i))
        for i in range(20):
            o = dl.step(frame(round(1.1 + 0.1 * i, 6), dy=yaw_of(25), hy=40.0))
        self.assertAlmostEqual(o.vats_s, 1.95 + 0.0, places=9)      # from 1.05 to 3.0

    def test_force_down_and_lost_off_count(self):
        dl = layer()
        for i in range(11):
            dl.step(frame(0.1 * i))
        for i in range(10):
            o = dl.step(frame(round(1.1 + 0.1 * i, 6), dy=math.nan, dp=math.nan, level="head", force_down=True))
        self.assertAlmostEqual(o.vats_s, 0.95, places=9)
        for i in range(10):
            o = dl.step(frame(round(2.1 + 0.1 * i, 6), dy=math.nan, dp=math.nan, hy=math.nan, hp=math.nan, data="face_lost",
                              lost_off=True))
        self.assertAlmostEqual(o.vats_s, 1.95, places=9)

    def test_near_glances_still_warn_and_log(self):
        dl = layer()
        evs = []
        for t, dy, dp in glance_script([(40, yaw_of(25), 0.0)]):
            o = dl.step(frame(t, dy, dp))
            evs += o.events
        self.assertTrue(any(e.kind == "distraction_start" and e.cause == "long_glance" for e in evs))
        self.assertTrue(any(e.kind == "glance" for e in evs))
        self.assertEqual(o.vats_s, 0.0)


class NoReturnRate(unittest.TestCase):
    def escalation(self, limit, cfg=None, step=0.05, unknown_from=None):
        am = AlertMachine(cfg or C.load()["alerts"])
        t = 0.0
        am.step(t, True, (), False)
        t0 = 1.0
        t = t0
        while t < t0 + 10:
            off = None if (unknown_from is not None and t >= unknown_from) else True
            a = am.step(t, True, ("long_glance",), off, limit_s=limit if off else math.nan)
            if a.distraction_unresponsive:
                return t - t0
            t = round(t + step, 9)
        return None

    def test_far_near_and_between(self):
        self.assertAlmostEqual(self.escalation(1.5), 2.0, places=9)       # far: R / T = 1
        self.assertAlmostEqual(self.escalation(1.2), 2.0, places=9)       # never faster than unresponsive_after_s
        self.assertAlmostEqual(self.escalation(3.5), 3.0, places=9)       # near: clamped to unresponsive_after_max_s
        self.assertAlmostEqual(self.escalation(2.0), 2.7, places=9)       # 2.0 x 2.0 / 1.5 = 2.667: the first 0.05 s frame after
        self.assertAlmostEqual(self.escalation(4.5), 3.0, places=9)       # the low-speed tier stays at 3 s

    def test_unknown_frames_keep_the_last_rate(self):
        self.assertAlmostEqual(self.escalation(3.5, unknown_from=1.5), 3.0, places=9)
        self.assertAlmostEqual(self.escalation(1.5, unknown_from=1.5), 2.0, places=9)

    def test_rate_one_is_the_old_rule(self):
        cfg = C.load()["alerts"]
        cfg.update(no_return_ref_s=None, unresponsive_after_s=3.0)
        for lim in (1.5, 3.5):
            self.assertAlmostEqual(self.escalation(lim, cfg), 3.0, places=9)

    def test_rate_changes_mid_distraction(self):
        # near (rate 2/3) for 1.5 s = 1.0 s of timer, then far (rate 1): 1.0 s more -> 2.5 s after the warning
        am = AlertMachine(C.load()["alerts"])
        am.step(0.0, True, (), False)
        t, got = 1.0, None
        while t < 6.0:
            lim = 3.5 if t <= 2.5 + 1e-9 else 1.5
            if am.step(t, True, ("long_glance",), True, limit_s=lim).distraction_unresponsive:
                got = t
                break
            t = round(t + 0.05, 9)
        self.assertAlmostEqual(got, 3.5, places=9)


class CriticalSteps(unittest.TestCase):
    def run_adapter(self, ev_type, detail):
        ad = Adapter(C.load()["adapter"])
        lv = []
        t = 10.0
        raw = [Event(ev_type, t, t, value=0.0, detail=detail, audible=True)]
        while t <= 18.0 + 1e-9:
            _, out = ad.step(t, 0.1, ready=True, in_view=True, eyes_open=True, forward_ok=False, decision_gate_open=True, raw=raw,
                             speed_kmh=math.nan, phone_live=math.nan, muted=False)
            lv.append((round(t - 10.0, 6), out["critical_level"]))
            raw = []
            t = round(t + 0.1, 6)
        return lv

    @staticmethod
    def steps(lv):
        """the times the level went up"""
        return [t1 for (t0, a), (t1, b) in zip(lv, lv[1:]) if b > a]

    def test_no_return_critical_steps_every_1_5_s(self):
        self.assertEqual(self.steps(self.run_adapter("UNRESPONSIVE", "no_return")), [1.5, 3.0, 4.5])

    def test_closure_critical_keeps_2_s(self):
        self.assertEqual(self.steps(self.run_adapter("MICROSLEEP", "")), [2.0, 4.0, 6.0])
        self.assertEqual(self.steps(self.run_adapter("UNRESPONSIVE", "eyes_closed")), [2.0, 4.0, 6.0])


FPS = (8.0, 13.6, 30.0)


def first(outs, typ, detail=None):
    for e in events(outs, typ):
        if detail is None or e.detail == detail:
            return e
    return None


class EngineLevel(unittest.TestCase):
    """The same rules through the whole engine (these run on the C engine and side by side in test_engine4_c_scenarios)."""

    @staticmethod
    def glance(fps, yaw=0.0, pitch=0.0, dur=8.0, speed=float("nan")):
        d = calibrated_driver(fps=fps, noise_deg=0.3, blink_every_s=1e9, speed_kmh=speed,
                              segs=[Seg(3.0, speed_kmh=speed), Seg(dur, yaw=yaw, pitch=pitch, blinks=False, speed_kmh=speed),
                                    Seg(3.0, speed_kmh=speed)])
        return d.frames()

    def test_far_glance_warns_and_escalates(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                outs = run(Engine(), self.glance(fps, yaw=yaw_of(70)))
                lg = first(outs, "LONG_GLANCE")
                self.assertIsNotNone(lg)
                self.assertAlmostEqual(lg.value, t_lr(70), delta=1.0 / fps + 0.25)
                un = first(outs, "UNRESPONSIVE", "no_return")
                self.assertIsNotNone(un)
                # the timer runs at R / T = 1.5 / 1.625: clamp(2.0 x 1.625 / 1.5, 2, 3) = 2.17 s after the warning
                self.assertAlmostEqual(un.t - lg.t, 2.0 * t_lr(70) / 1.5, delta=1.0 / fps + 1e-6)
                # the critical steps every 1.5 s from the no-return escalation
                lv = [(o.t, o.critical_level) for o in outs if o.t >= un.t]
                ups = [t1 for (t0, a), (t1, b) in zip(lv, lv[1:]) if b > a]
                self.assertEqual(len(ups), 3)
                for k, tu in enumerate(ups, start=1):
                    self.assertAlmostEqual(tu - un.t, 1.5 * k, delta=1.0 / fps + 1e-6)

    def test_near_glance_is_slower(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                outs = run(Engine(), self.glance(fps, yaw=yaw_of(24), dur=10.0))
                lg = first(outs, "LONG_GLANCE")
                self.assertIsNotNone(lg)
                self.assertAlmostEqual(lg.value, t_lr(24), delta=1.0 / fps + 0.25)
                un = first(outs, "UNRESPONSIVE", "no_return")
                self.assertIsNotNone(un)
                self.assertAlmostEqual(un.t - lg.t, 3.0, delta=1.0 / fps + 1e-6)
                self.assertEqual(first(outs, "VATS"), None)

    def test_down_glance(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                outs = run(Engine(), self.glance(fps, pitch=pitch_of(40)))
                lg = first(outs, "LONG_GLANCE")
                self.assertIsNotNone(lg)
                self.assertEqual(lg.detail, "down")
                self.assertAlmostEqual(lg.value, 1.5, delta=1.0 / fps + 0.25)

    def test_low_speed_tier_adds_one_second(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                outs = run(Engine(), self.glance(fps, yaw=yaw_of(70), speed=30.0))
                lg = first(outs, "LONG_GLANCE")
                self.assertIsNotNone(lg)
                self.assertAlmostEqual(lg.value, t_lr(70) + 1.0, delta=1.0 / fps + 0.25)

    def test_old_rules_with_the_switches_off(self):
        cfg = C.load()
        cfg["decision"].update(glance_curve=False, vats_min_r=None)
        cfg["alerts"].update(no_return_ref_s=None, unresponsive_after_s=3.0)
        cfg["adapter"].update(critical_step_no_return_s=None)
        for fps in FPS:
            with self.subTest(fps=fps):
                d = calibrated_driver(fps=fps, noise_deg=0.3, blink_every_s=1e9,
                                      segs=[Seg(3.0), Seg(8.0, yaw=yaw_of(70), blinks=False), Seg(3.0)])
                outs = run(Engine(cfg), d.frames())
                lg = first(outs, "LONG_GLANCE")
                self.assertAlmostEqual(lg.value, 2.5, delta=1.0 / fps + 0.25)
                un = first(outs, "UNRESPONSIVE", "no_return")
                self.assertAlmostEqual(un.t - lg.t, 3.0, delta=1.0 / fps + 1e-6)
                lv = [(o.t, o.critical_level) for o in outs if o.t >= un.t]
                ups = [t1 for (t0, a), (t1, b) in zip(lv, lv[1:]) if b > a]
                self.assertAlmostEqual(ups[0] - un.t, 2.0, delta=1.0 / fps + 1e-6)


class CTwinLimit(unittest.TestCase):
    """dec_channel_limit_s in the C twin against dms on a grid of radii and directions."""

    def test_grid(self):
        import dms_engine_c as DC
        e = DC.CEngine()
        L = e.L
        L.dec_channel_limit_s.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        L.dec_channel_limit_s.restype = ctypes.c_double
        dl = DecisionLayer(D)
        for b in (D["true_deg"], D["head_deg"]):
            arr = (ctypes.c_double * 4)(*b)
            for r in (0.9, 1.0, 1.3, 2.0, 2.9, 4.0, 6.0):
                for k in range(16):
                    a = 2 * math.pi * k / 16
                    u, v = r * math.cos(a), r * math.sin(a)
                    want = dl.channel_limit_s(r, u, v, b)
                    self.assertEqual(L.dec_channel_limit_s(e.buf, r, u, v, arr), want, (r, k))


if __name__ == "__main__":
    unittest.main()
