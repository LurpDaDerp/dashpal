"""The face-clipping band and the re-aim severity (dms/aim.py ClipBand, AimWatch level; docs/ENGINE.md "Aim watch",
docs/CLIP_BENCH.md): the per-side overhang and band on every side and corner, the hysteresis (3 frames worse, 1 s better,
the 0.03 margin), the box-shrink backstop with its held size, the aim watch raising CAMERA_AIM on a consistent slight clip
after 120 s and not on brief clips, aim_level for gray / yellow / red / mixed / non-clip placement, red for a face out of view
only under the moving rule, and the frames the vision board sends without a gaze past its cut-off. The whole-engine runs go
through the Python and C engines side by side (tests/dms_engine_c.py DualEngine), so every output field, clip_band and
aim_level included, is also checked for parity on every frame."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dms_engine_c as DC  # noqa: E402
from engine4_synth import DEFAULT_BOX, Driver, Seg, calibrated_driver, clipped_box, events  # noqa: E402

from dms import config as C  # noqa: E402
from dms import events as E  # noqa: E402
from dms.aim import AimWatch, ClipBand, overhang, raw_band  # noqa: E402
from dms.frame import (F_EYE_OK_L, F_EYE_OK_R, F_GAZE, F_HEAD_PITCH, F_HEAD_R, F_LID, F_R_DROWSY)  # noqa: E402

AIM = C.load()["aim"]
FPS = 10.0
# what the vision board leaves clear on a frame past its gaze cut-off (bit 10 set: the gaze stage decided)
GATED = F_GAZE | F_EYE_OK_R | F_EYE_OK_L | F_LID | F_R_DROWSY
HEAD_CUT = F_HEAD_R | F_HEAD_PITCH


def dual(stream, cfg=None):
    eng = DC.DualEngine(cfg)
    outs = [eng.step(f, c) for f, c in stream]
    return eng, outs


def clip_seg(dur, side, o, **kw):
    return Seg(dur, lm_box=clipped_box(side, o), **kw)


def gated_seg(dur, side, o, head_cut=False, **kw):
    return Seg(dur, lm_box=clipped_box(side, o), gaze_ran=True, flags_off=GATED | (HEAD_CUT if head_cut else 0), **kw)


class Overhang(unittest.TestCase):
    def test_per_side(self):
        for side, idx in (("left", 0), ("right", 1), ("top", 2), ("bottom", 3)):
            o = overhang(clipped_box(side, 0.10))
            self.assertAlmostEqual(o[idx], 0.10, places=12, msg=side)
            self.assertTrue(all(v < 0 for k, v in enumerate(o) if k != idx), side)
        self.assertTrue(all(v < 0 for v in overhang(DEFAULT_BOX)))
        self.assertIsNone(overhang((math.nan,) * 4))
        self.assertIsNone(overhang((0.5, 0.2, 0.5, 0.6)))          # no width
        self.assertIsNone(overhang(None))

    def test_raw_band_every_side_and_corner(self):
        # (side, band thresholds none / gaze / off)
        cut = {"left": (0.02, 0.06, 0.25), "right": (0.02, 0.06, 0.25), "top": (0.02, 0.25, 0.40), "bottom": (0.02, 0.35, 0.50)}
        for side, (t1, t2, t3) in cut.items():
            for o, want in ((-0.05, 0), (0.0, 0), (t1 - 0.005, 0), (t1 + 0.005, 1), (t2 - 0.005, 1), (t2 + 0.005, 2), (t3 - 0.005, 2),
                            (t3 + 0.005, 3), (0.9, 3)):
                with self.subTest(side=side, o=o):
                    self.assertEqual(raw_band(AIM, overhang(clipped_box(side, o)), False), want)
        # corners: the worse of the two sides (left 0.10 is past the side gaze cut-off; top 0.10 alone is only gray)
        self.assertEqual(raw_band(AIM, overhang(clipped_box("top_left", 0.10)), False), 2)
        self.assertEqual(raw_band(AIM, overhang(clipped_box("bottom_right", 0.04)), False), 1)
        self.assertEqual(raw_band(AIM, overhang(clipped_box("top_right", 0.30)), False), 3)
        self.assertEqual(raw_band(AIM, overhang(clipped_box("bottom_left", 0.30)), False), 3)   # left 0.30 > 0.25
        # the shrink backstop makes a fully-inside frame yellow
        self.assertEqual(raw_band(AIM, overhang(DEFAULT_BOX), True), 2)
        # the leave thresholds: lowered by 0.03, never below 0
        self.assertEqual(raw_band(AIM, overhang(clipped_box("right", 0.04)), False, 0.03), 2)   # 0.04 > 0.06 - 0.03
        self.assertEqual(raw_band(AIM, overhang(clipped_box("right", 0.005)), False, 0.03), 1)  # gray -> none needs <= 0


def feed(cb, boxes, t0=0.0, dt=0.1):
    out = []
    t = t0
    for b in boxes:
        t += dt
        out.append(cb.step(t, b))
    return out, t


class Hysteresis(unittest.TestCase):
    def test_worse_after_three_frames(self):
        cb = ClipBand(AIM)
        out, _ = feed(cb, [clipped_box("right", 0.04)] * 3)
        self.assertEqual(out, [0, 0, 1])
        cb = ClipBand(AIM)
        out, _ = feed(cb, [clipped_box("right", 0.04)] * 2 + [DEFAULT_BOX] + [clipped_box("right", 0.04)] * 2)
        self.assertEqual(out, [0, 0, 0, 0, 0])                      # a break restarts the count
        cb = ClipBand(AIM)
        out, _ = feed(cb, [clipped_box("right", 0.30), clipped_box("right", 0.10), clipped_box("right", 0.30)])
        self.assertEqual(out[-1], 2)                                # to the least bad of the three
        out, _ = feed(cb, [clipped_box("right", 0.30)] * 3, t0=1.0)
        self.assertEqual(out[-1], 3)

    def test_better_after_one_second_below_the_lowered_threshold(self):
        cb = ClipBand(AIM)
        _, t = feed(cb, [clipped_box("right", 0.30)] * 3)
        self.assertEqual(cb.band, 3)
        # 0.23 is below red but within the 0.03 margin: red holds
        out, t = feed(cb, [clipped_box("right", 0.23)] * 20, t0=t)
        self.assertEqual(set(out), {3})
        # 0.21 is below 0.25 - 0.03: yellow after 1 s (10 frames at 0.1 s: the 11th frame is 1.0 s after the first)
        out, t = feed(cb, [clipped_box("right", 0.21)] * 12, t0=t)
        self.assertEqual(out[:10], [3] * 10)
        self.assertEqual(out[10:], [2, 2])
        # gray -> none needs every overhang <= 0
        cb = ClipBand(AIM)
        _, t = feed(cb, [clipped_box("right", 0.04)] * 3)
        out, t = feed(cb, [clipped_box("right", 0.005)] * 30, t0=t)
        self.assertEqual(set(out), {1})
        out, t = feed(cb, [clipped_box("right", -0.01)] * 11, t0=t)
        self.assertEqual(out[-1], 0)
        # straight from red to none when every frame of the second is inside
        cb = ClipBand(AIM)
        _, t = feed(cb, [clipped_box("right", 0.30)] * 3)
        out, t = feed(cb, [DEFAULT_BOX] * 11, t0=t)
        self.assertEqual(out[-1], 0)

    def test_frames_without_a_box_hold_the_band_and_break_the_runs(self):
        cb = ClipBand(AIM)
        _, t = feed(cb, [clipped_box("right", 0.30)] * 3)
        out, t = feed(cb, [None] * 50, t0=t)
        self.assertEqual(set(out), {-1})
        self.assertEqual(cb.band, 3)
        out, t = feed(cb, [DEFAULT_BOX] * 5 + [None] + [DEFAULT_BOX] * 8, t0=t)
        self.assertEqual(out[-1], 3)                                # the gap restarted the 1 s
        out, t = feed(cb, [DEFAULT_BOX] * 3, t0=t)
        self.assertEqual(out[-1], 0)


def scaled(box, k):
    x0, y0, x1, y1 = box
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return (cx + k * (x0 - cx), cy + k * (y0 - cy), cx + k * (x1 - cx), cy + k * (y1 - cy))


EDGE_BOX = (0.69, 0.25, 0.99, 0.75)   # fully inside, its right side 0.033 box widths from the edge


def collapsed(box, k):
    """The box k times smaller, its right side where it was (a mesh collapsing against the right edge)."""
    x0, y0, x1, y1 = box
    cy, w, h = 0.5 * (y0 + y1), k * (x1 - x0), k * (y1 - y0)
    return (x1 - w, cy - 0.5 * h, x1, cy + 0.5 * h)


class Shrink(unittest.TestCase):
    def test_box_shrink_backstop(self):
        cb = ClipBand(AIM)
        _, t = feed(cb, [EDGE_BOX] * 30)
        self.assertAlmostEqual(cb.size_ref, math.sqrt(0.3 * 0.5), places=12)
        out, t2 = feed(cb, [collapsed(EDGE_BOX, 0.80)] * 3, t0=t)       # a collapsed mesh at the edge: inside, 20 % smaller
        self.assertEqual(out, [0, 0, 2])
        self.assertAlmostEqual(cb.size_ref, math.sqrt(0.3 * 0.5), places=12)   # collapsed frames do not move the held size
        cb = ClipBand(AIM)
        _, t = feed(cb, [DEFAULT_BOX] * 30)
        out, _ = feed(cb, [scaled(DEFAULT_BOX, 0.90)] * 30, t0=t)        # 10 % smaller: a driver leaning back, followed
        self.assertEqual(set(out), {0})
        self.assertLess(cb.size_ref, math.sqrt(0.3 * 0.5) * 0.91)

    def test_shrink_only_near_an_edge(self):
        """As the vision board's gate (DPV_CLIP_SHRINK_EDGE): the test runs only with some side within
        clip_shrink_edge_box (0.10 box sizes) of an edge, so a driver leaning back mid-frame is never clipped."""
        cb = ClipBand(AIM)
        _, t = feed(cb, [DEFAULT_BOX] * 30)
        out, _ = feed(cb, [scaled(DEFAULT_BOX, 0.70)] * 10, t0=t)        # 30 % smaller mid-frame
        self.assertEqual(set(out), {0})
        for gap, want in ((0.09, 2), (0.11, 0)):                         # the right side 0.09 / 0.11 widths from the edge
            with self.subTest(gap=gap):
                cb = ClipBand(AIM)
                _, t = feed(cb, [EDGE_BOX] * 30)
                b = collapsed(EDGE_BOX, 0.80)
                d = 1.0 - gap * (b[2] - b[0]) - b[2]
                out, _ = feed(cb, [(b[0] + d, b[1], b[2] + d, b[3])] * 3, t0=t)
                self.assertEqual(out[-1], want)

    def test_shrink_in_both_engines(self):
        d = calibrated_driver(segs=[Seg(5, lm_box=EDGE_BOX), Seg(5, lm_box=collapsed(EDGE_BOX, 0.80)), Seg(5, lm_box=scaled(DEFAULT_BOX, 0.7))],
                              fps=FPS)
        eng, outs = dual(d.frames())
        self.assertEqual(eng.mismatches[:3], [])
        tail = [o.clip_band for o in outs[-150:]]
        self.assertEqual(tail[:50].count(2), 0)                          # the edge box: none
        self.assertIn(2, tail[50:100])                                   # collapsed at the edge: yellow
        self.assertEqual(tail[-1], 0)                                    # mid-frame and smaller: none again

    def test_held_size_expires(self):
        cb = ClipBand(AIM)
        _, t = feed(cb, [EDGE_BOX] * 10)
        _, t = feed(cb, [clipped_box("right", 0.04)] * 3, t0=t)            # gray: no update of the held size
        _, t = feed(cb, [clipped_box("right", 0.04)] * 1, t0=t + AIM["clip_shrink_hold_s"])
        out, _ = feed(cb, [collapsed(EDGE_BOX, 0.80)] * 3, t0=t)         # the held size is too old: no shrink check
        self.assertEqual(out[-1], 1)                                     # still gray (needs 1 s inside to clear)
        self.assertAlmostEqual(cb.size_ref, math.sqrt(0.3 * 0.5) * 0.80, places=9)


class Watch(unittest.TestCase):
    """The whole engine, Python and C side by side."""

    def _check(self, eng):
        self.assertEqual(eng.mismatches[:3], [])

    def test_consistent_slight_clip_raises_gray_after_120s(self):
        d = calibrated_driver(segs=[clip_seg(130, "right", 0.04)], fps=FPS)
        eng, outs = dual(d.frames())
        self._check(eng)
        aim = events(outs, "CAMERA_AIM")
        self.assertEqual(len(aim), 1)
        self.assertEqual(aim[0].detail, "frame")
        self.assertTrue(aim[0].audible)
        # the band is gray from the third clipped frame; the watch first drains the 40 s of good warm-up time it does not keep
        # (good_s only), so the raise is 120 s of bad time after the band turned gray
        t_gray = next(o.t for o in outs if o.clip_band == 1)
        self.assertAlmostEqual(aim[0].t - t_gray, 120.0, delta=0.15)
        self.assertEqual(outs[-1].aim_state, 2)
        self.assertEqual(outs[-1].aim_level, 1)
        self.assertEqual(outs[-1].status, E.ST_LIMITED)
        self.assertTrue(all(o.aim_level == 0 for o in outs if o.aim_state != 2))
        # the gaze is still used in the gray band (no gaze gate there): no limited monitoring
        self.assertEqual(events(outs, "MONITORING_LIMITED"), [])

    def test_fully_inside_at_the_edge_is_never_bad(self):
        # the old frame ramp called a box this close to the edge bad placement; inside the frame nothing is flagged now
        d = calibrated_driver(segs=[clip_seg(130, "right", -0.005), clip_seg(130, "top", -0.005)], fps=FPS)
        eng, outs = dual(d.frames())
        self._check(eng)
        self.assertEqual(events(outs, "CAMERA_AIM"), [])
        self.assertEqual(outs[-1].aim_state, 1)
        self.assertEqual({o.clip_band for o in outs}, {0})

    def test_brief_clips_do_not_raise(self):
        segs = []
        for _ in range(6):
            segs += [clip_seg(20, "left", 0.10), Seg(30)]
        d = calibrated_driver(segs=segs, fps=FPS)
        eng, outs = dual(d.frames())
        self._check(eng)
        self.assertEqual(events(outs, "CAMERA_AIM"), [])
        self.assertTrue(any(o.clip_band == 2 for o in outs))

    def test_levels(self):
        cases = {
            "gray": ([clip_seg(130, "bottom", 0.20)], 1),
            "yellow, gaze gated": ([gated_seg(130, "left", 0.10)], 2),
            "yellow, head cut too, moving with a live phone": ([gated_seg(130, "right", 0.15, head_cut=True, speed_kmh=40.0, phone_live=1.0)], 2),
            "red": ([gated_seg(130, "right", 0.30, head_cut=True)], 3),
            "red top": ([gated_seg(130, "top", 0.45, head_cut=True)], 3),
            "40 % gray, 60 % yellow": ([clip_seg(50, "right", 0.04), gated_seg(80, "right", 0.12)], 2),
            "60 % gray, 40 % red: neither yellow nor red reaches half": ([clip_seg(80, "right", 0.04), gated_seg(50, "right", 0.30, head_cut=True)], 1),
            "30 % gray, 70 % red": ([clip_seg(40, "right", 0.04), gated_seg(90, "right", 0.30, head_cut=True)], 3),
        }
        for name, (segs, want) in cases.items():
            with self.subTest(name):
                d = calibrated_driver(segs=segs, fps=FPS)
                eng, outs = dual(d.frames())
                self._check(eng)
                aim = events(outs, "CAMERA_AIM")
                self.assertEqual(len(aim), 1)
                self.assertEqual(aim[0].detail, "frame")
                self.assertEqual(outs[-1].aim_level, want)

    def test_placement_not_clipping_is_yellow(self):
        # too small (IOD 30 px), and a camera 45 deg off the driver's resting head (learned as the head centre, so the
        # head-pose gate is open)
        for name, seg, dkw, detail in (("too small", Seg(130, iod_px=30.0), {}, "size"),
                                       ("steep angle", Seg(130), dict(centre_offset=(45.0, -6.0)), "angle")):
            with self.subTest(name):
                d = calibrated_driver(segs=[seg], fps=FPS, warm_s=5, **dkw)
                eng, outs = dual(d.frames())
                self._check(eng)
                aim = events(outs, "CAMERA_AIM")
                self.assertEqual([e.detail for e in aim], [detail])
                self.assertEqual(outs[-1].aim_level, 2)
                self.assertEqual({o.clip_band for o in outs}, {0})

    def test_face_out_of_view_is_red_only_when_moving(self):
        mv = dict(speed_kmh=40.0, phone_live=1.0)
        d = calibrated_driver(segs=[Seg(130, face=False, **mv)], fps=FPS, **mv)
        eng, outs = dual(d.frames())
        self._check(eng)
        self.assertEqual([e.detail for e in events(outs, "CAMERA_AIM")], ["no_face"])
        self.assertEqual(outs[-1].aim_level, 3)
        self.assertEqual(outs[-1].clip_band, -1)
        for name, ctx in (("no live phone", dict(speed_kmh=40.0, phone_live=0.0)), ("stopped", dict(speed_kmh=5.0, phone_live=1.0)),
                          ("speed unknown", dict())):
            with self.subTest(name):
                d = calibrated_driver(segs=[Seg(130, face=False, **ctx)], fps=FPS, **ctx)
                eng, outs = dual(d.frames())
                self._check(eng)
                self.assertEqual(events(outs, "CAMERA_AIM"), [])
                self.assertTrue(all(o.aim_level == 0 for o in outs))

    def test_clip_needs_the_speed_gate_but_not_the_head_gate(self):
        # parked (a known speed under 20 km/h): leaning out of the picture is not a camera to re-aim
        d = calibrated_driver(segs=[clip_seg(130, "left", 0.10, speed_kmh=5.0)], fps=FPS, speed_kmh=5.0)
        eng, outs = dual(d.frames())
        self._check(eng)
        self.assertEqual(events(outs, "CAMERA_AIM"), [])
        # the head turned 30 deg (past aim.watch_head_deg) while clipped: still counted
        d = calibrated_driver(segs=[clip_seg(130, "left", 0.10, head_yaw=30.0, yaw=30.0)], fps=FPS)
        eng, outs = dual(d.frames())
        self._check(eng)
        self.assertEqual(len(events(outs, "CAMERA_AIM")), 1)

    def test_level_follows_while_raised_and_clears_with_the_flag(self):
        d = calibrated_driver(segs=[clip_seg(125, "right", 0.04), gated_seg(130, "right", 0.30, head_cut=True), Seg(130)], fps=FPS)
        eng, outs = dual(d.frames())
        self._check(eng)
        self.assertEqual(len(events(outs, "CAMERA_AIM")), 1)
        levels = [o.aim_level for o in outs if o.aim_state == 2]
        self.assertEqual(levels[0], 1)
        self.assertIn(3, levels)
        self.assertEqual(levels, sorted(levels))                       # gray, then red as red fills the bucket
        self.assertEqual(outs[-1].aim_state, 1)                        # 120 s placed well: the flag clears
        self.assertEqual(outs[-1].aim_level, 0)
        # good frames while raised keep the level (every share scales with bad_s)
        t_red = max(o.t for o in outs if o.aim_level == 3)
        self.assertGreater(t_red, outs[-1].t - 130.0 + 100.0)

    def test_level_hysteresis(self):
        """At the 120 s cap a new level's share grows as 1 - exp(-x / 120): yellow takes over at share 0.55 (about 96 s),
        not 0.50 (83 s), and gray comes back when yellow's share falls under 0.45 (about 24 s), not 0.50 (11 s)."""
        w = AimWatch(AIM)
        t, dt = 0.0, 0.1

        def run(dur, band):
            nonlocal t
            lv = []
            for _ in range(round(dur / dt)):
                t += dt
                w.step(t, dt, True, 1.0, 0, False, band, True)
                lv.append((t, w.level))
            return lv

        run(125.0, 1)
        self.assertEqual((w.state, w.level), (2, 1))
        t0 = t
        up = next(tt for tt, lv in run(110.0, 2) if lv == 2) - t0
        self.assertAlmostEqual(up, 120.0 * math.log(1 / 0.45), delta=0.5)
        t0 = t
        down = next(tt for tt, lv in run(40.0, 1) if lv == 1) - t0
        share = 1.0 - math.exp(-110.0 / 120.0)
        self.assertAlmostEqual(down, 120.0 * math.log(share / 0.45), delta=0.5)

    def test_level_hysteresis_in_both_engines(self):
        d = calibrated_driver(segs=[clip_seg(125, "right", 0.04), clip_seg(110, "right", 0.10), clip_seg(40, "right", 0.025)], fps=FPS)   # 0.025: under the gaze cut-off less the margin
        eng, outs = dual(d.frames())
        self._check(eng)
        lv = [o.aim_level for o in outs if o.aim_state == 2]
        self.assertEqual([k for i, k in enumerate(lv) if i == 0 or k != lv[i - 1]], [1, 2, 1])   # one step up, one down

    def test_recalibration_resets_band_and_level(self):
        d = calibrated_driver(segs=[gated_seg(130, "right", 0.30, head_cut=True)], fps=FPS)
        eng, outs = dual(d.frames())
        self.assertEqual(outs[-1].aim_level, 3)
        eng.force_recalibration(outs[-1].t + 0.05)
        f, c = Driver(fps=FPS, segs=[Seg(1.0)]).frames(t0=outs[-1].t)[0]
        o = eng.step(f, c)
        self._check(eng)
        self.assertEqual((o.aim_state, o.aim_level, o.clip_band), (0, 0, 0))


class GazeGatedFrames(unittest.TestCase):
    """Frames past the vision board's gaze cut-off: bit 10 set, gaze and eye bits clear, lids clear (and past the head cut-off
    head_R and head pitch clear too)."""

    def _check(self, eng):
        self.assertEqual(eng.mismatches[:3], [])

    def test_no_stale_gaze_no_closure_sample_no_on_road_credit(self):
        d = calibrated_driver(segs=[Seg(5), gated_seg(6, "left", 0.10), Seg(3)], fps=FPS)
        eng, outs = dual(d.frames())
        self._check(eng)
        t0 = d.segs[0].dur_s + 5.0
        gated = [o for o in outs if t0 + 0.3 < o.t <= t0 + 6.0]
        self.assertTrue(all(o.level == "head" for o in gated))               # no gaze held over from the frames before
        self.assertTrue(all(math.isnan(o.dev_yaw) for o in gated))
        # no lid sample: the closure logic gets nothing; a blink closing on the last frame before is bridged for at most
        # drowsy.gap_bridge_s (1 s) and then reset, as for any frame without eye data
        self.assertTrue(all(o.eyes_closed != 0 for o in gated))
        self.assertTrue(all(o.eyes_closed == -1 for o in gated if o.t > t0 + 1.05))
        self.assertTrue(all(o.offroad is None for o in gated))               # the head on the road gives no on-road credit
        self.assertTrue(all(o.offroad is False for o in outs[-10:]))

    def test_head_turned_away_still_counts_off_road(self):
        d = calibrated_driver(segs=[Seg(5), gated_seg(6, "left", 0.10, head_yaw=45.0)], fps=FPS)
        eng, outs = dual(d.frames())
        self._check(eng)
        self.assertTrue(any(o.offroad is True for o in outs[-30:]))
        self.assertEqual(len(events(outs, "LONG_GLANCE")), 1)

    def test_a_critical_does_not_clear_on_gated_frames(self):
        # a microsleep critical, then the face slides past the gaze cut-off with the head on the road: no open eyes are seen
        # on the road, so the critical keeps sounding; the same head-only frames of a face fully in view clear it (head-only
        # fallback, unchanged)
        for name, seg, clears in (("gated", gated_seg(4, "right", 0.10), False),
                                  ("head-only in view", Seg(4, eyes_ok=(False, False)), True)):
            with self.subTest(name):
                d = calibrated_driver(segs=[Seg(5), Seg(1.6, closed=True), seg], fps=FPS)
                eng, outs = dual(d.frames())
                self._check(eng)
                self.assertEqual(len(events(outs, "MICROSLEEP")), 1)
                self.assertEqual(outs[-1].sound == E.SOUND_CRITICAL, not clears)

    def test_gated_frames_with_head_pose_are_watched_by_band(self):
        """The vision board's build (DPV_CLIP_HEAD_GATE 0): gated frames keep head_R, so the runtime tracks the face at
        level head (STATUS monitoring, not no face). The watch counts them by band: CAMERA_AIM detail frame, level 2 (yellow);
        the head on the road opens no off-road episode and no glance warning."""
        mv = dict(speed_kmh=40.0, phone_live=1.0)
        d = calibrated_driver(segs=[gated_seg(130, "right", 0.10, **mv)], fps=FPS, **mv)
        eng, outs = dual(d.frames())
        self._check(eng)
        late = outs[-100:]
        self.assertTrue(all(o.level == "head" and o.status != E.ST_NO_FACE for o in late))
        self.assertTrue(all(o.offroad is None for o in late))
        self.assertEqual([e.detail for e in events(outs, "CAMERA_AIM")], ["frame"])
        self.assertEqual(events(outs, "LONG_GLANCE") + events(outs, "VATS"), [])
        self.assertEqual((outs[-1].aim_level, outs[-1].clip_band), (2, 2))

    def test_head_cut_frames_count_by_band_not_as_no_face(self):
        # a vision board built with DPV_CLIP_HEAD_GATE 1 (head_R and pitch cleared too)
        mv = dict(speed_kmh=40.0, phone_live=1.0)
        d = calibrated_driver(segs=[gated_seg(130, "left", 0.15, head_cut=True, **mv)], fps=FPS, **mv)
        eng, outs = dual(d.frames())
        self._check(eng)
        self.assertTrue(all(o.status == E.ST_NO_FACE for o in outs[-100:]))   # the runtime cannot track it: no face
        aim = events(outs, "CAMERA_AIM")
        self.assertEqual([e.detail for e in aim], ["frame"])                  # but the watch counts the clipped face
        self.assertEqual(outs[-1].aim_level, 2)
        self.assertEqual(outs[-1].clip_band, 2)


if __name__ == "__main__":
    unittest.main()
