"""Unreadable-eye downward fallback (docs/THRESHOLDS.md, "Downward glances"; config drowsy.look_down_unreadable).

A face frame with no readable eye whose eyes are open by the EAR closure detector (no closure episode open) counts as
off-road "down" when the last readable gaze, at most drowsy.look_down_max_age_s (2 s) old, was below the gaze down boundary.
The run lasts until a readable gaze returns. A closure that starts inside the run is a look-down closure (MICROSLEEP and
SLEEP suspended, the 6 s eyes-closed UNRESPONSIVE not). Blinks and closures are closure episodes, so they never start the
run; a closure the microsleep / sleep path owns (one that began with no recent downward look) is never turned into "down".

Every case runs the Python and the C engines side by side (DualEngine) at 8, 12, 16 and 30 fps; they must agree on every
frame. Synthetic streams (tests/engine4_synth.py): gaze pitch -25 model deg where readable (beyond the 13.62 boundary),
head pitch -15 head deg (inside the 30 deg head boundary).
"""
from __future__ import annotations

import dataclasses
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dms_engine_c as DC  # noqa: E402
from dms import config as C  # noqa: E402
from engine4_synth import Seg, calibrated_driver, events, run  # noqa: E402

RATES = (8.0, 12.0, 16.0, 30.0)
WARM_S = 45.0
EPS = 1e-6
DARK = (False, False)
DOWN = dict(pitch=-25.0, head_pitch=-15.0)


def _stream(fps, segs, ear_override=None):
    """ear_override: (t_from, t_to, ear) sets the lid and r_drowsy values of the frames in that span (lowered lids)."""
    d = calibrated_driver(warm_s=WARM_S, fps=fps, segs=segs + [Seg(4.0)], blink_every_s=1e9)
    st = d.frames()
    if ear_override is not None:
        a, b, ear = ear_override
        st = [(dataclasses.replace(fr, lid=(ear, ear), r_drowsy=ear) if a < fr.t <= b else fr, ctx) for fr, ctx in st]
    return st


def _run(st, cfg=None):
    eng = DC.DualEngine(cfg)
    outs = run(eng, st)
    return eng, outs


class UnreadableDown(unittest.TestCase):
    def _assert_parity(self, eng):
        self.assertEqual(eng.mismatches, [], "Python and C engines differ")

    def test_probe_case_b_caught(self):
        """Readable down 1 s, then 5 s eyes open but unreadable: LONG_GLANCE (down) at 1.5 s (+1 frame, F1): the readable
        part is 94 true deg down (the down curve's floor) and the unreadable run takes curve_down_far_s."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(1.0, **DOWN), Seg(5.0, eyes_ok=DARK, **DOWN)])
                eng, outs = _run(st)
                self._assert_parity(eng)
                lg = events(outs, "LONG_GLANCE")
                self.assertTrue(lg, "no LONG_GLANCE")
                self.assertEqual(lg[0].detail, "down")
                t0 = min(fr.t for fr, _ in st if fr.t > WARM_S + EPS)
                late = lg[0].t - (t0 + 1.5)
                self.assertGreaterEqual(late, -EPS)
                self.assertLessEqual(late, 1.0 / fps + EPS)
                # every unreadable frame of the run is off-road 'down'
                run_out = [o for o in outs if WARM_S + 1.0 + EPS < o.t <= WARM_S + 6.0 - EPS]
                self.assertTrue(all(o.offroad is True and o.zone == "down" for o in run_out))

    def test_look_down_deg_sets_the_cue_alone(self):
        """drowsy.look_down_deg gives the look-down cue its own limit (null = the gaze down boundary). With the cue limit at
        30 model deg, a readable gaze at -25 is still off-road 'down' for the decision layer, but no longer a look-down cue, so
        the unreadable-eye run never starts: the unreadable frames after it are not judged 'down' by the fallback. Python and C
        agree on every frame."""
        base = C.load()
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(1.0, **DOWN), Seg(5.0, eyes_ok=DARK, **DOWN)])
                cfg = C.load()
                cfg["drowsy"]["look_down_deg"] = 30.0
                eng, outs = _run(st, cfg)
                self._assert_parity(eng)
                run_out = [o for o in outs if WARM_S + 2.0 + EPS < o.t <= WARM_S + 6.0 - EPS]
                self.assertTrue(run_out)
                self.assertFalse(any(o.offroad is True and o.zone == "down" for o in run_out))
                readable = [o for o in outs if WARM_S + 0.5 < o.t <= WARM_S + 1.0 - EPS]
                self.assertTrue(any(o.offroad is True and o.zone == "down" for o in readable))
                eng0, outs0 = _run(st, base)   # null: the gaze down boundary, as before
                self._assert_parity(eng0)
                self.assertTrue(all(o.offroad is True and o.zone == "down"
                                    for o in outs0 if WARM_S + 2.0 + EPS < o.t <= WARM_S + 6.0 - EPS))

    def test_lowered_lids_caught(self):
        """The same with the lids lowered over the iris (EAR 0.20 of an open 0.30: relative closure 0.33, under close_on 0.45)."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(1.0, **DOWN), Seg(5.0, eyes_ok=DARK, **DOWN)], (WARM_S + 1.0 + EPS, WARM_S + 6.0 + EPS, 0.20))
                eng, outs = _run(st)
                self._assert_parity(eng)
                lg = events(outs, "LONG_GLANCE")
                self.assertTrue(lg and lg[0].detail == "down", "no LONG_GLANCE down")
                self.assertFalse(events(outs, "MICROSLEEP") or events(outs, "SLEEP"))

    def test_switch_off_is_todays_behaviour(self):
        cfg = C.load()
        cfg["drowsy"]["look_down_unreadable"] = False
        st = _stream(12.0, [Seg(1.0, **DOWN), Seg(5.0, eyes_ok=DARK, **DOWN)])
        eng, outs = _run(st, cfg)
        self._assert_parity(eng)
        self.assertFalse(events(outs, "LONG_GLANCE"))

    def test_ends_on_readable_onroad_gaze(self):
        """Down 0.5 s, unreadable 0.5 s (under the 1.5 s limit), then a readable on-road gaze: off-road ends on that very
        frame; no warning."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(0.5, **DOWN), Seg(0.5, eyes_ok=DARK, **DOWN), Seg(4.0)])
                eng, outs = _run(st)
                self._assert_parity(eng)
                t_back = min(fr.t for fr, _ in st if fr.t > WARM_S + 1.0 + EPS)
                o_back = next(o for o in outs if o.t >= t_back - EPS)
                self.assertIs(o_back.offroad, False)
                o_before = [o for o in outs if WARM_S + 0.5 + EPS < o.t < t_back - EPS]
                self.assertTrue(all(o.offroad is True for o in o_before))
                self.assertFalse(events(outs, "LONG_GLANCE"))

    def test_not_after_two_seconds(self):
        """The run must start within 2 s of the readable downward gaze: after 2.5 s of frames with no eye data at all
        (face found, gaze missing, no EAR) an unreadable-open stretch is on the road, as today."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(1.0, **DOWN), Seg(2.5, face=False), Seg(4.0, eyes_ok=DARK, **DOWN)])
                eng, outs = _run(st)
                self._assert_parity(eng)
                late = [o for o in outs if WARM_S + 3.5 + 0.5 < o.t <= WARM_S + 7.5 - EPS]
                self.assertTrue(all(o.offroad is not True for o in late))

    def test_onroad_driver_unreadable_stays_onroad(self):
        """Last readable gaze on the road: unreadable-open eyes are on the road (head inside its boundary)."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(6.0, eyes_ok=DARK)])
                eng, outs = _run(st)
                self._assert_parity(eng)
                self.assertFalse(events(outs, "LONG_GLANCE"))

    def test_blink_does_not_start_it(self):
        """A blink is a closure episode: an on-road driver who blinks and then has unreadable eyes stays on the road, and a
        blink frame never makes the run start (the run starts only on a frame with no closure episode open)."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(0.3, closed=True), Seg(5.0, eyes_ok=DARK)])
                eng, outs = _run(st)
                self._assert_parity(eng)
                self.assertFalse(events(outs, "LONG_GLANCE"))
                self.assertTrue(all(o.offroad is not True for o in outs if o.t > WARM_S))

    def test_sleep_owned_closure_not_down(self):
        """A closure that began with the gaze on the road belongs to the microsleep / sleep path: it stays MICROSLEEP and
        SLEEP, and the unreadable-open frames after it do not become 'down'."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(4.0, closed=True), Seg(4.0, eyes_ok=DARK)])
                eng, outs = _run(st)
                self._assert_parity(eng)
                self.assertTrue(events(outs, "MICROSLEEP") and events(outs, "SLEEP"))
                self.assertFalse(events(outs, "LONG_GLANCE"))

    def test_closure_inside_run_is_lookdown(self):
        """Down 1 s, unreadable-open 2.5 s, then the eyes close for 4 s (more than 2 s after the last readable gaze): the
        closure belongs to the look-down run, so MICROSLEEP / SLEEP stay suspended, the glance goes on as 'down', and the
        6 s eyes-closed UNRESPONSIVE is not suspended (it needs 6 s of closure; here the distraction path escalates)."""
        for fps in RATES:
            with self.subTest(fps=fps):
                st = _stream(fps, [Seg(1.0, **DOWN), Seg(2.5, eyes_ok=DARK, **DOWN), Seg(4.0, closed=True, **DOWN)])
                eng, outs = _run(st)
                self._assert_parity(eng)
                self.assertFalse(events(outs, "MICROSLEEP") or events(outs, "SLEEP"))
                lg = events(outs, "LONG_GLANCE")
                self.assertTrue(lg and lg[0].detail == "down")
                un = [e for e in events(outs, "UNRESPONSIVE") if e.detail == "no_return"]
                self.assertTrue(un)


if __name__ == "__main__":
    unittest.main()
