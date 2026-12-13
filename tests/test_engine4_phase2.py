"""The 2026-12-12 phase-2 rules, in dms and (through test_engine4_c_scenarios.py's C_ and Dual_ families, which repeat every
test here that builds an Engine) the C twin, at 8, 13.6 and 30 fps:

- one symmetric yaw gain 0.69 (decision.gain): the gaze boundary is 13.8 model degrees left and right;
- the fused down channel (decision.down_fused): D = degrees below the learned resting head pose + 40 deg per unit of relative
  closure above 0.15 (at most 0.40; the closure's minimum over the last 0.4 s, so a blink adds nothing; 0 in head-only
  calibration), off the road at D > 18 deg, its limit the down curve at D; the gaze down boundary back at 30 true deg
  (8.0 model deg); the head zone's up boundary 20 deg;
- the face-lost rules: the ray test and the far-head attribution on a loss (runtime.lost_ray_*, lost_far_deg), the away
  latch (decision.away_latch), and a lost face ending the head-only stretch (alerts.degraded_reset_on_lost);
- the low-camera closure compensation (drowsy.pitch_comp_*).

The face-lost scenarios are the lost track's synthetic streams (build_orch/scratch/lost/synth_lost.py, a model of what the
vision board sends during a head turn: gaze and head up to 45 deg, head only to 60 deg, no face beyond), with times
recomputed under the deviation-dependent limit (a face lost after a turn away takes curve_lost_s 1.5 s).
"""
from __future__ import annotations

import dataclasses
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dms import config as C  # noqa: E402
from dms import geometry as G  # noqa: E402
from dms.decision import DecisionLayer, FrameIn  # noqa: E402
from dms.drowsy import DrowsyMonitor  # noqa: E402
from dms.engine import Engine  # noqa: E402
from dms.frame import (F_EYE_OK_L, F_EYE_OK_R, F_FACE, F_GAZE, F_GAZE_RAN, F_HEAD_PITCH, F_HEAD_R, F_LID, F_R_DROWSY, Context,  # noqa: E402
                       Frame)
from engine4_synth import Seg, calibrated_driver, events, run  # noqa: E402

FPS = (8.0, 13.6, 30.0)
CFG = C.load()
D = CFG["decision"]
EAR_OPEN = 0.3


def t_dn(e):
    x = 2.0 if e <= 25 else 2.0 + (e - 25) * (1.5 - 2.0) / (35 - 25)
    return max(x, 1.5)


def first(outs, typ, detail=None):
    for e in events(outs, typ):
        if detail is None or e.detail == detail:
            return e
    return None


# ---------------------------------------------------------------- gains and zones
class Zones(unittest.TestCase):
    def test_symmetric_yaw_gain(self):
        b = DecisionLayer(D).gaze_bounds()
        self.assertEqual(tuple(D["gain"][:2]), (0.69, 0.69))
        self.assertAlmostEqual(b[0], 13.8, places=9)
        self.assertAlmostEqual(b[1], 13.8, places=9)
        self.assertAlmostEqual(b[3], 0.2667 * 30.0, places=9)          # the gaze down boundary: 30 true deg = 8.0 model deg
        self.assertEqual(tuple(D["head_deg"]), (30.0, 30.0, 20.0, 30.0))

    def test_a_glance_is_judged_the_same_on_both_sides(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                got = []
                for yaw in (20.0, -20.0):
                    d = calibrated_driver(fps=fps, noise_deg=0.3, blink_every_s=1e9, segs=[Seg(3.0), Seg(6.0, yaw=yaw, blinks=False), Seg(3.0)])
                    lg = first(run(Engine(), d.frames()), "LONG_GLANCE")
                    got.append(lg.t)
                    self.assertEqual(lg.detail, "left" if yaw > 0 else "right")
                self.assertAlmostEqual(got[0], got[1], delta=1e-6)

    def test_head_up_20_deg_is_off_the_road(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                d = calibrated_driver(fps=fps, noise_deg=0.3, blink_every_s=1e9, segs=[Seg(3.0), Seg(6.0, head_pitch=24.0, blinks=False), Seg(3.0)])
                lg = first(run(Engine(), d.frames()), "LONG_GLANCE")
                self.assertIsNotNone(lg)
                self.assertEqual(lg.detail, "up")
                self.assertAlmostEqual(lg.value, 3.5, delta=1.0 / fps + 0.25)


# ---------------------------------------------------------------- fused down channel: decision layer
def layer(**over):
    cfg = C.load()["decision"]
    cfg.update(over)
    return DecisionLayer(cfg)


def fin(t, down=math.nan, dy=0.0, dp=0.0, hy=0.0, hp=0.0, no_credit=False, level="both"):
    return FrameIn(t, "face", True, level, dy, dp, hy, hp, False, math.nan, False, no_credit, down)


class FusedDecision(unittest.TestCase):
    def first_off(self, down, **over):
        dl = layer(**over)
        dl.step(fin(0.0, 0.0))
        return dl.step(fin(0.1, down))

    def test_boundary_and_limit(self):
        self.assertFalse(self.first_off(17.9).offroad)
        self.assertFalse(self.first_off(18.0).offroad)
        for dd in (18.5, 20.0, 25.0, 30.0, 40.0):
            with self.subTest(D=dd):
                o = self.first_off(dd)
                self.assertTrue(o.offroad)
                self.assertEqual(o.zone, "down")
                self.assertAlmostEqual(o.single_limit_s, t_dn(dd), places=12)

    def test_switch_off_and_no_value(self):
        self.assertFalse(self.first_off(40.0, down_fused=False).offroad)
        self.assertFalse(self.first_off(math.nan).offroad)

    def test_hysteresis(self):
        dl = layer(hyst_frac=0.1)                              # the mechanism (reference mode's 10 %)
        dl.step(fin(0.0, 0.0))
        self.assertTrue(dl.step(fin(0.1, 20.0)).offroad)
        self.assertTrue(dl.step(fin(0.2, 16.5)).offroad)       # above 90 % of 18
        self.assertFalse(dl.step(fin(0.3, 16.0)).offroad)

    def test_no_hysteresis_in_the_product(self):
        self.assertEqual(D["hyst_frac"], 0.0)
        dl = layer()
        dl.step(fin(0.0, 0.0))
        self.assertTrue(dl.step(fin(0.1, 20.0)).offroad)
        self.assertFalse(dl.step(fin(0.2, 17.9)).offroad)      # back inside the boundary: on the road

    def test_smallest_limit_over_the_channels(self):
        dl = layer()
        dl.step(fin(0.0, 0.0))
        o = dl.step(fin(0.1, 40.0, dy=20.0))                   # gaze 20 model deg left (r 1.45, E 29: 3.29 s), fused 40 deg: 1.5 s
        self.assertAlmostEqual(o.single_limit_s, 1.5, places=12)
        self.assertEqual(o.zone, "down")                       # the fused channel leads (rd 2.2 > rg 1.45)

    def test_counts_for_vats(self):
        dl = layer()
        for i in range(11):
            dl.step(fin(round(0.1 * i, 6), 0.0))
        for i in range(20):
            o = dl.step(fin(round(1.1 + 0.1 * i, 6), 20.0))
        self.assertAlmostEqual(o.vats_s, 1.95, places=9)

    def test_no_credit_frame_off_by_the_fused_channel(self):
        dl = layer()
        dl.step(fin(0.0, 0.0))
        o = dl.step(fin(0.1, 25.0, dy=math.nan, dp=math.nan, no_credit=True, level="head"))
        self.assertTrue(o.offroad)
        o = layer().step(fin(0.1, 5.0, dy=math.nan, dp=math.nan, no_credit=True, level="head"))
        self.assertIsNone(o.offroad)


# ---------------------------------------------------------------- fused down channel: the whole engine
def lowered(frames, a, b, ear):
    return [(dataclasses.replace(fr, lid=(ear, ear), r_drowsy=ear) if a < fr.t <= b and fr.flags & F_LID else fr, ctx) for fr, ctx in frames]


class FusedEngine(unittest.TestCase):
    WARM = 45.0

    def drive(self, fps, seg, **kw):
        return calibrated_driver(warm_s=self.WARM, fps=fps, noise_deg=0.3, blink_every_s=1e9, segs=[seg, Seg(4.0)], **kw).frames()

    def test_blink_is_no_off_road_frame(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                outs = run(Engine(), self.drive(fps, Seg(0.3, closed=True, blinks=False)))
                self.assertFalse(any(o.offroad is True for o in outs if o.t > self.WARM - 1.0))

    def test_head_20_deg_down_alone_warns_at_the_down_limit(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                outs = run(Engine(), self.drive(fps, Seg(6.0, head_pitch=-20.0, blinks=False)))
                lg = first(outs, "LONG_GLANCE")
                self.assertIsNotNone(lg)
                self.assertEqual(lg.detail, "down")
                self.assertAlmostEqual(lg.value, t_dn(20.0), delta=1.0 / fps + 0.25)

    def test_head_10_deg_with_lowered_lids_warns_after_the_lid_window(self):
        # head 10 deg down alone stays on the road; with the lids lowered to a relative closure of 0.4 (under close_on 0.45:
        # no closure episode) D = 10 + 40 x 0.25 = 20 deg, off the road once the whole 0.4 s window is lowered
        for fps in FPS:
            with self.subTest(fps=fps):
                st = self.drive(fps, Seg(6.0, head_pitch=-10.0, blinks=False))
                self.assertIsNone(first(run(Engine(), st), "LONG_GLANCE"))
                outs = run(Engine(), lowered(st, self.WARM, self.WARM + 6.0, EAR_OPEN * 0.6))
                lg = first(outs, "LONG_GLANCE")
                self.assertIsNotNone(lg)
                self.assertEqual(lg.detail, "down")
                self.assertAlmostEqual(lg.t - self.WARM, 0.4 + t_dn(20.0), delta=1.0 / fps + 0.25)
                self.assertEqual([e.type for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP")], [])

    def test_closure_with_a_level_head_still_alerts(self):
        # a full closure with a level head: MICROSLEEP and SLEEP, and never a downward glance (the lids alone reach at most
        # 40 x 0.40 = 16 deg, under the 18 deg boundary: drowsiness owns a closure)
        self.assertLess(D["down_lid_gain_deg"] * D["down_lid_zcap"], D["down_fused_deg"])
        for fps in FPS:
            with self.subTest(fps=fps):
                st = self.drive(fps, Seg(3.2, closed=True, blinks=False))
                t_closed = min(fr.t for fr, _ in st if fr.t > self.WARM)       # the first closed frame
                outs = run(Engine(), st)
                ms, sl = first(outs, "MICROSLEEP"), first(outs, "SLEEP")
                self.assertIsNotNone(ms)
                self.assertIsNotNone(sl)
                self.assertAlmostEqual(ms.t - t_closed, 1.5, delta=1.0 / fps + 1e-6)
                self.assertAlmostEqual(sl.t - t_closed, 3.0, delta=1.0 / fps + 1e-6)
                self.assertIsNone(first(outs, "LONG_GLANCE"))
                self.assertFalse(any(o.offroad is True for o in outs if o.t > self.WARM - 1.0))

    def test_no_fused_channel_before_calibration(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                d = calibrated_driver(warm_s=5.0, fps=fps, noise_deg=0.3, blink_every_s=1e9, segs=[Seg(6.0, head_pitch=-25.0, blinks=False)])
                outs = run(Engine(), d.frames())
                self.assertFalse(any(o.calibrated for o in outs))
                self.assertFalse(any(o.offroad is True for o in outs))


class FusedValue(unittest.TestCase):
    """dms Engine._down_deg (the C twin's down_deg_of is covered by the Dual_ scenarios above)."""

    def test_lid_term_and_head_only_calibration(self):
        eng = _engine()
        self.assertAlmostEqual(eng._down_deg(1.0, True, 0.6, -5.0), 5.0 + 40.0 * 0.40, places=12)    # z capped at 0.15 + 0.40
        self.assertAlmostEqual(eng._down_deg(1.1, True, 0.30, -5.0), 5.0 + 40.0 * 0.15, places=12)   # the window's minimum
        eng.rt.head_fb = True
        self.assertAlmostEqual(eng._down_deg(1.2, True, 0.6, -5.0), 5.0, places=12)                  # head-only calibration
        eng.rt.head_fb = False
        self.assertTrue(math.isnan(eng._down_deg(1.3, True, 0.6, math.nan)))                         # no head centre
        self.assertTrue(math.isnan(eng._down_deg(1.4, False, 0.6, -5.0)))                            # no face: window cleared
        self.assertAlmostEqual(eng._down_deg(1.5, True, math.nan, -5.0), 5.0, places=12)             # no eye data: no lid term


def _engine(cfg=None):
    return Engine(cfg)


# ---------------------------------------------------------------- low-camera closure compensation
class PitchCompensation(unittest.TestCase):
    def monitor(self, pitch, slope=None):
        c = C.load()["drowsy"]
        if slope is not None:
            c["pitch_comp_slope"] = slope
        m = DrowsyMonitor(c)
        t = 0.0
        for _ in range(200):                                   # 40 s of open eyes on the 0.2 s grid
            t = round(t + 0.2, 6)
            m.step(t, EAR_OPEN, head_pitch=pitch)
        return m, t

    def test_k(self):
        for pitch, k in ((-6.0, 1.0), (12.0, 1.0), (20.0, 1.0 - 0.017 * 8.0), (50.0, 0.6)):
            with self.subTest(pitch=pitch):
                m, _ = self.monitor(pitch)
                self.assertAlmostEqual(m.k, k, places=12)
                self.assertAlmostEqual(m.z_of(EAR_OPEN * 0.6), 0.4 / k, places=9)
        m, _ = self.monitor(30.0, slope=0.0)
        self.assertEqual(m.k, 1.0)

    def test_thresholds_scale(self):
        for pitch, closes in ((20.0, True), (-6.0, False)):
            with self.subTest(pitch=pitch):
                m, t = self.monitor(pitch)
                st = m.step(round(t + 0.2, 6), EAR_OPEN * 0.6, head_pitch=pitch)       # z 0.40: 0.45 x 0.864 = 0.389 <= 0.40
                self.assertEqual(st.closed, closes)

    def test_relearn_clears_the_pitch(self):
        m, _ = self.monitor(30.0)
        self.assertLess(m.k, 1.0)
        m.relearn()
        self.assertEqual(m.k, 1.0)
        self.assertTrue(math.isnan(m.pq.value()))


class PitchCompensationEngine(unittest.TestCase):
    def test_low_camera_closure_alerts(self):
        # a camera 20 deg below the face (head_pitch_cam +20: k 0.864) and lids at a relative closure of 0.40 for 3.2 s: a
        # closure (MICROSLEEP at 1.5 s); the same lids from a camera level with the face: no closure
        for fps in FPS:
            for off, want in ((20.0, ["MICROSLEEP", "SLEEP"]), (-6.0, [])):
                with self.subTest(fps=fps, cam=off):
                    d = calibrated_driver(warm_s=45.0, fps=fps, noise_deg=0.3, blink_every_s=1e9, centre_offset=(8.0, off),
                                          segs=[Seg(3.2, blinks=False), Seg(4.0)])
                    outs = run(Engine(), lowered(d.frames(), 45.0, 48.2, EAR_OPEN * 0.6))
                    self.assertEqual([e.type for e in events(outs) if e.type in ("MICROSLEEP", "SLEEP")], want)


# ---------------------------------------------------------------- face lost after a turn (the lost track's scenarios)
BOX = (0.35, 0.25, 0.65, 0.75)
CENTRE = np.array([0.0, 0.0, -1.0])
OFFSET = (8.0, -6.0)
RAY0 = G.unit(np.array([0.12, 0.06, 1.0]))


def mk(t, tok, yaw=0.0, hyaw=None, rng=None, ear=EAR_OPEN, noise=0.8):
    """One FRAME. tok: 'g' face with a gaze and readable eyes, 'h' face with head_R only, 'n' face without head_R and eyes,
    'L' no face."""
    if tok == "L":
        return Frame.no_face(t)
    c0 = G.offset_dir(CENTRE, *OFFSET)
    ny, np_ = rng.normal(0, noise, 2) if rng is not None else (0.0, 0.0)
    g = G.offset_dir(c0, yaw + ny, np_)
    h = G.offset_dir(c0, yaw if hyaw is None else hyaw, 0.0)
    R = G.q_of(h).T
    fl = F_FACE | F_GAZE_RAN
    if tok in ("g", "h"):
        fl |= F_HEAD_R | F_HEAD_PITCH
    if tok == "g":
        fl |= F_GAZE | F_EYE_OK_R | F_EYE_OK_L | F_LID | F_R_DROWSY
    hy, hp = G.deviation(G.q_of(CENTRE), R @ G.FWD)
    return Frame(t=t, flags=fl, gaze=tuple(g) if tok == "g" else (math.nan,) * 3, ray=tuple(RAY0),
                 head_R=tuple(R.ravel()) if fl & F_HEAD_R else (math.nan,) * 9, lid=(ear, ear) if tok == "g" else (math.nan, math.nan),
                 resid=0.0, r_drowsy=ear if tok == "g" else math.nan, head_pitch_deg=hp, iod_px=80.0,
                 head_ypr_deg=(hy, hp, 0.0) if fl & F_HEAD_R else (math.nan,) * 3, lm_box=BOX, mar=0.2, img_w=640, img_h=480)


def yaw_profile(t, turn_s, away_s, back_s, peak):
    if t < 0:
        return 0.0
    if t < turn_s:
        return peak * t / turn_s
    if t < turn_s + away_s:
        return peak
    if t < turn_s + away_s + back_s:
        return peak * (1.0 - (t - turn_s - away_s) / back_s)
    return 0.0


def front_end(yaw, profile=None):
    a = abs(yaw)
    if a <= 45.0:
        return "g", yaw
    if a <= 60.0:
        return "h", yaw
    if profile is None:
        return "L", 0.0
    return profile[0], profile[1]


def look(fps, kind="turn", warm_s=40.0, speed=math.nan, phone=math.nan, after_s=6.0, turn_s=0.4, away_s=3.2, back_s=0.4, peak=90.0,
         flicker=None, flicker_by_time=None, speed_turn=None, pre_s=5.0, resume_at=None, profile=None, seed=1):
    """(frames, t0): the lost track's scenario builder (t0 = the start of the turn). flicker: {frame index at 13.6 fps: (tok,
    reading)} mapped to the nearest frame at this rate; flicker_by_time: a function of the 13.6-fps frame index (a pattern in
    time) giving (tok, reading) or None."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    out, t = [], 0.0
    ctx = Context(speed_kmh=speed, phone_live=phone)
    for _ in range(int(round(warm_s * fps))):
        t += dt
        out.append((mk(t, "g", rng=rng), ctx))
    if speed_turn is not None:
        ctx = Context(speed_kmh=speed_turn, phone_live=phone)
        for _ in range(int(round(pre_s * fps))):
            t += dt
            out.append((mk(t, "g", rng=rng), ctx))
    t0 = t
    flick = {int(round(k * fps / 13.6)): v for k, v in (flicker or {}).items()}
    for k in range(1, int(round((turn_s + away_s + back_s + after_s) * fps)) + 1):
        t += dt
        ts = t - t0
        if resume_at is not None and ts >= resume_at:
            ctx = Context(speed_kmh=speed, phone_live=phone)
        y = yaw_profile(ts, turn_s, away_s, back_s, peak)
        if kind == "cover":
            tok, gy = ("L", 0.0) if turn_s <= ts < turn_s + away_s else ("g", 0.0)
        elif kind == "blur":
            moving = (0 < ts < turn_s) or (turn_s + away_s <= ts < turn_s + away_s + back_s)
            tok, gy = ("L", 0.0) if (moving or abs(y) > 60.0) else front_end(y)
        else:
            tok, gy = front_end(y, profile)
        if k in flick:
            tok, gy = flick[k]
        if flicker_by_time is not None:
            f = flicker_by_time(int(ts * 13.6))
            if f is not None and kind == "turn" and tok == "L":
                tok, gy = f
        if kind == "knock" and ts > 0:
            ang = min(peak, peak * ts / turn_s)
            Rb = G.rot_y(ang)
            if ang >= 30.0:
                tok = "L"
            fr = mk(t, tok, 0.0, 0.0, rng=rng)
            if tok != "L":
                Rm = np.asarray(fr.head_R).reshape(3, 3)
                fr = dataclasses.replace(fr, gaze=tuple(Rb @ np.asarray(fr.gaze)), ray=tuple(Rb @ RAY0), head_R=tuple((Rb @ Rm).ravel()))
            out.append((fr, ctx))
            continue
        out.append((mk(t, tok, gy, rng=rng), ctx))
    return out, t0


def warn_types(outs):
    return [e.type for e in events(outs) if e.type in ("LONG_GLANCE", "VATS", "UNRESPONSIVE")]


class FaceLost(unittest.TestCase):
    def test_look_behind_warns_and_escalates(self):
        # head passes 30 deg at 0.13 s and is lost beyond 60 deg (0.27 s): the glance warns after 1.5 s of lost frames
        for fps in FPS:
            with self.subTest(fps=fps):
                st, t0 = look(fps)
                outs = run(Engine(), st)
                lg, un = first(outs, "LONG_GLANCE"), first(outs, "UNRESPONSIVE", "no_return")
                self.assertIsNotNone(lg)
                self.assertAlmostEqual(lg.t - t0, 1.7, delta=1.0 / fps + 0.1)
                self.assertIsNotNone(un)
                self.assertAlmostEqual(un.t - lg.t, 2.0, delta=1.0 / fps + 0.15)        # lost frames: T 1.5 s, rate 1

    def test_garbage_on_road_frames_do_not_end_the_look(self):
        for fps in FPS:
            for flick in ({20: ("g", 6.0)}, {20: ("h", 6.0)}, {14: ("g", 12.0), 22: ("g", -25.0), 30: ("g", 8.0)}):
                with self.subTest(fps=fps, flicker=flick):
                    st, t0 = look(fps, flicker=flick)
                    outs = run(Engine(), st)
                    self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)
                    gl = [e for e in events(outs, "GLANCE") if e.t > t0]
                    self.assertEqual(len(gl), 1)
                    self.assertGreater(gl[0].value, 3.5)                      # one glance over the whole look

    def test_long_look_keeps_counting(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                st, t0 = look(fps, away_s=9.2, after_s=8.0)
                outs = run(Engine(), st)
                self.assertTrue(all(o.offroad is True for o in outs if t0 + 0.5 < o.t < t0 + 9.5))
                gl = [e for e in events(outs, "GLANCE") if e.t > t0]
                self.assertGreater(gl[0].value, 9.5)

    def test_nothing_without_a_turn(self):
        cases = {"cover": dict(kind="cover", away_s=6.0), "cover_60kmh": dict(kind="cover", away_s=6.0, speed=60.0, phone=1.0),
                 "knock": dict(kind="knock", turn_s=0.4, away_s=6.0, peak=40.0), "uncalibrated": dict(warm_s=10.0),
                 "never_seen": dict(kind="blur")}
        for fps in FPS:
            for name, kw in cases.items():
                with self.subTest(fps=fps, case=name):
                    st, _ = look(fps, **kw)
                    self.assertEqual(warn_types(run(Engine(), st)), [])

    def test_shoulder_checks_raise_nothing(self):
        for fps in FPS:
            for away in (0.5, 0.9):                                           # 1.1 s and 1.5 s in all
                with self.subTest(fps=fps, total=away + 0.6):
                    st, _ = look(fps, turn_s=0.3, away_s=away, back_s=0.3, peak=80.0)
                    self.assertEqual(warn_types(run(Engine(), st)), [])

    def test_speed_gate(self):
        for fps in FPS:
            with self.subTest(fps=fps, case="standstill"):
                st, _ = look(fps, speed=60.0, phone=1.0, speed_turn=5.0, away_s=7.2, after_s=4.0)
                self.assertEqual(warn_types(run(Engine(), st)), [])
            with self.subTest(fps=fps, case="pull away"):
                st, t0 = look(fps, speed=60.0, phone=1.0, speed_turn=5.0, away_s=7.2, after_s=4.0, resume_at=3.0)
                outs = run(Engine(), st)
                lg = first(outs, "LONG_GLANCE")
                t_open = min(fr.t for fr, _ in st if fr.t - t0 >= 3.0)
                self.assertAlmostEqual(lg.t - t_open, 1.5, delta=1.0 / fps + 1e-6)     # curve_lost_s at 60 km/h, from the gate

    def test_flickering_forward_face_raises_no_unresponsive(self):
        # after a turn that loses the face, the face is found on the road on 3 of every 6 frames at 13.6 fps (the same pattern
        # in time at every rate): a driver facing forward with a flickering detection (LBW drive 43)
        def pat(j):
            return ("g", 5.0) if 8 <= j < 90 and (j // 3) % 2 == 0 else None
        for fps in FPS:
            with self.subTest(fps=fps):
                st, _ = look(fps, away_s=6.0, flicker_by_time=pat)
                self.assertEqual([e for e in events(run(Engine(), st), "UNRESPONSIVE")], [])

    def test_lost_face_is_no_head_only_view(self):
        # head-only frames 1 s, no face 1.5 s, head-only 1 s: never 2 s of head-only view (alerts.degraded_s)
        for fps in FPS:
            with self.subTest(fps=fps):
                rng = np.random.default_rng(3)
                st, t = [], 0.0
                ctx = Context()
                for k in range(int(round(40.0 * fps))):
                    t += 1.0 / fps
                    st.append((mk(t, "g", rng=rng), ctx))
                t0 = t
                for k in range(int(round(3.5 * fps))):
                    t += 1.0 / fps
                    ts = t - t0
                    st.append((mk(t, "L" if 1.0 <= ts < 2.5 else "h", 0.0, rng=rng), ctx))
                outs = run(Engine(), st)
                self.assertEqual([e for e in events(outs, "MONITORING_LIMITED") if e.t > t0], [])


class FaceLostSwitches(unittest.TestCase):
    """Component checks of the attribution (dms Runtime)."""

    def test_knock_is_refused_by_the_ray_test_only(self):
        cfg = C.load()
        cfg["runtime"]["lost_ray_frac"] = None
        st, _ = look(13.6, kind="knock", turn_s=0.4, away_s=6.0, peak=40.0)
        self.assertIn("LONG_GLANCE", warn_types(run(_engine(cfg), st)))      # without the ray test the knock warns

    def test_far_head_attribution(self):
        # a loss with no head rise in the window and no off-road run open: attributed only when the extrapolated head
        # deviation at the loss is at least runtime.lost_far_deg (30 deg); the ray test still applies
        for far, m_l, want in ((30.0, 35.0, True), (30.0, 25.0, False), (None, 35.0, False)):
            with self.subTest(far=far, m_l=m_l):
                cfg = C.load()
                cfg["runtime"]["lost_far_deg"] = far
                rt = _engine(cfg).rt
                rt.off_on = None
                self.assertEqual(rt._attribute_loss_motion((0.0, 0.0, m_l, 0.0, 0.0)), want)


# ---------------------------------------------------------------- a new long glance while VATS keeps the distraction on
class NoReturnRestart(unittest.TestCase):
    """alerts.no_return_restart: the bench repro (a 14 s glance, VATS, 12 s on the road, a second glance while VATS is still
    on) escalates the second glance too."""

    def drive(self, fps, second_s):
        return calibrated_driver(warm_s=50, fps=fps, segs=[Seg(14.0, yaw=37, head_yaw=20), Seg(12.0), Seg(second_s, yaw=37), Seg(10.0)]).frames()

    def test_second_glance_escalates(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                outs = run(Engine(), self.drive(fps, 8.0))
                lg = [e for e in events(outs, "LONG_GLANCE")]
                nr = [e for e in events(outs, "UNRESPONSIVE") if e.detail == "no_return"]
                self.assertEqual(len(lg), 2)
                self.assertEqual(len(nr), 2)
                self.assertTrue(any(o.alert in ("distracted", "unresponsive") for o in outs if lg[0].t < o.t < lg[1].t))
                o2 = next(o for o in outs if o.t >= lg[1].t - 1e-9)
                want = min(3.0, max(2.0, 2.0 * o2.single_limit_s / 1.5))
                self.assertGreaterEqual(nr[1].t - lg[1].t, 2.0 - 1e-6)
                self.assertLessEqual(nr[1].t - lg[1].t, 3.0 + 1.0 / fps + 1e-6)
                self.assertAlmostEqual(nr[1].t - lg[1].t, want, delta=1.0 / fps + 0.05)
                # its critical steps every 1.5 s
                steps, lvl = [], None
                for o in outs:
                    if o.t >= nr[1].t - 1e-9:
                        if lvl is not None and o.critical_level > lvl:
                            steps.append(o.t)
                        lvl = o.critical_level
                        if o.critical_level == 0 and steps:
                            break
                self.assertGreaterEqual(len(steps), 1)
                self.assertAlmostEqual(steps[0] - nr[1].t, 1.5, delta=1.0 / fps + 1e-6)
                for a_, b_ in zip(steps, steps[1:]):
                    self.assertAlmostEqual(b_ - a_, 1.5, delta=1.0 / fps + 1e-6)

    def test_second_glance_that_returns_in_time_gives_none(self):
        for fps in FPS:
            with self.subTest(fps=fps):
                outs = run(Engine(), self.drive(fps, 4.0))
                self.assertEqual(len(events(outs, "LONG_GLANCE")), 2)
                self.assertEqual(len([e for e in events(outs, "UNRESPONSIVE") if e.detail == "no_return"]), 1)

    def test_switch_off_keeps_the_old_behaviour(self):
        cfg = C.load()
        cfg["alerts"]["no_return_restart"] = False
        outs = run(Engine(cfg), self.drive(13.6, 8.0))
        self.assertEqual(len([e for e in events(outs, "UNRESPONSIVE") if e.detail == "no_return"]), 1)


if __name__ == "__main__":
    unittest.main()
