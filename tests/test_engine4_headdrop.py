"""Look-down or eye closure: the calibration-free head-drop cue (config drowsy.head_drop_*; docs/ENGINE.md, docs/THRESHOLDS.md
"Look-down or closure").

The raw head pitch of each face frame (from head_R, camera frame) is sampled every head_drop_sample_s; its reference is the
median of the samples taken head_drop_hist_s to head_drop_lag_s before the frame. A head-drop run starts on a frame whose head
pitch is head_drop_deg or more below the reference, while no closure episode is open or the open one is at most
head_drop_young_s old. A closure that begins inside a run, or whose run starts while it is young, is a look-down closure:
no MICROSLEEP or SLEEP, left out of PERCLOS, and 'down' for the distraction rules when no gaze is readable; the 6 s
eyes-closed UNRESPONSIVE still fires. A head that drops later in a closure is a nod and changes nothing. The cue needs no
calibration (it works at a known speed of 0, where the centre is never learned).

Every scenario runs the Python and the C engines side by side (DualEngine) and requires identical outputs on every frame,
at 8, 13.6 and 30 fps, and at 13.6 fps with every fifth frame lost (a 1-frame gap).
"""
from __future__ import annotations

import dataclasses
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dms_engine_c as DC  # noqa: E402
from engine4_synth import EAR_OPEN, Seg, calibrated_driver, events, run  # noqa: E402

from dms import config as C  # noqa: E402
from dms import geometry as G  # noqa: E402
from dms.frame import F_GAZE  # noqa: E402

WARM_S = 45.0
EPS = 1e-6
SHUT = 0.12            # a lowered lid: relative closure 0.6 against the 0.30 open level
RUNS = ((8.0, 0), (13.6, 0), (30.0, 0), (13.6, 5))     # (fps, lose every n-th frame; 0 = none)


def product():
    return C.load()


def today():
    """The configuration without the head-drop cue and the open-eye gaze rule (head_drop_deg and look_down_open_z null): the
    behaviour before them."""
    c = C.load()
    c["drowsy"]["head_drop_deg"] = None
    c["drowsy"]["look_down_open_z"] = None
    return c


def stream(fps, script, dur_s, speed_kmh=math.nan, lose_every=0, warm_s=WARM_S):
    """A calibrated driver (warm_s of road), then dur_s seconds shaped by script(tau) -> dict(head_pitch, pitch, ear, readable),
    tau = seconds since the end of the warm-up. Head and gaze pitch are deviations (head deg / model deg) from the attentive
    centre; ear is both lids and r_drowsy; readable False clears the gaze flag. Blinks off after the warm-up."""
    d = calibrated_driver(warm_s=warm_s, fps=fps, segs=[Seg(dur_s, blinks=False, speed_kmh=speed_kmh)], speed_kmh=speed_kmh,
                          blink_every_s=1e9)
    c0 = G.offset_dir(np.asarray(d.centre, float), *d.centre_offset)
    out = []
    k = 0
    for fr, ctx in d.frames():
        k += 1
        if lose_every and k % lose_every == 0 and fr.t > warm_s:
            continue
        tau = fr.t - warm_s
        if tau > EPS:
            s = script(tau)
            h = G.offset_dir(c0, 0.0, s.get("head_pitch", 0.0))
            R = G.q_of(h).T
            g = G.offset_dir(c0, 0.0, s.get("pitch", 0.0))
            ear = s.get("ear", EAR_OPEN)
            fl = fr.flags | F_GAZE if s.get("readable", True) else fr.flags & ~F_GAZE
            fr = dataclasses.replace(fr, flags=fl, gaze=tuple(g), head_R=tuple(R.ravel()), lid=(ear, ear), r_drowsy=ear)
        out.append((fr, ctx))
    return out


def ramp(tau, t0, t1, a, b):
    """a before t0, b after t1, linear between."""
    if tau <= t0:
        return a
    if tau >= t1:
        return b
    return a + (b - a) * (tau - t0) / (t1 - t0)


def go(st, cfg):
    eng = DC.DualEngine(cfg)
    outs = run(eng, st)
    return eng, outs


def types(outs, *names):
    return [e for e in events(outs) if e.type in names]


class _Scenario(unittest.TestCase):
    def _parity(self, eng):
        self.assertEqual(eng.mismatches[:3], [], "Python and C engines differ")
        self.assertEqual(eng.c.overflows, 0)

    def _each(self, script, dur_s, cfgs=None, speed_kmh=math.nan):
        """Yield (fps, lose, outputs per configuration name) for every rate, with parity checked."""
        cfgs = cfgs or {"product": product()}
        for fps, lose in RUNS:
            st = stream(fps, script, dur_s, speed_kmh, lose)
            res = {}
            for name, cfg in cfgs.items():
                eng, outs = go(st, cfg)
                self._parity(eng)
                res[name] = outs
            yield fps, lose, res


class HeadDrop(_Scenario):
    def test_look_down_then_lids_no_microsleep(self):
        """Head and gaze go down over 0.5 s (head -25 deg, gaze -6 model deg: under the 8 deg look-down cue limit, so the
        calibrated look-down cue stays quiet), the lids follow 0.3 s later and stay lowered 5 s with the gaze still read.
        Without the cue: MICROSLEEP and SLEEP. With it: neither. (The gaze is outside the 4.86 deg down boundary, so the look
        is a downward glance for the distraction rules: its no-return escalation may come; no closure UNRESPONSIVE.)"""
        def sc(tau):
            return dict(head_pitch=ramp(tau, 1.0, 1.5, 0.0, -25.0), pitch=ramp(tau, 1.0, 1.5, 0.0, -6.0),
                        ear=ramp(tau, 1.3, 1.6, EAR_OPEN, SHUT) if tau < 6.6 else EAR_OPEN)
        for fps, lose, r in self._each(sc, 9.0, {"product": product(), "today": today()}):
            with self.subTest(fps=fps, lose=lose):
                self.assertTrue(types(r["today"], "MICROSLEEP"), "the stress case must alert without the cue")
                self.assertFalse(types(r["product"], "MICROSLEEP", "SLEEP"))
                self.assertFalse([e for e in types(r["product"], "UNRESPONSIVE") if e.detail != "no_return"])

    def test_long_look_down_still_warns_at_its_limit(self):
        """A 6 s look down with lowered lids and the gaze unreadable (the lids cover the iris): no MICROSLEEP / SLEEP, but
        the closure is 'down' for the distraction rules, so LONG_GLANCE (down) comes at the 3.5 s unknown-speed limit."""
        def sc(tau):
            down = 1.0 < tau < 7.0
            return dict(head_pitch=ramp(tau, 1.0, 1.4, 0.0, -25.0) if tau < 7.0 else 0.0,
                        ear=SHUT if 1.2 < tau < 6.9 else EAR_OPEN, readable=not (1.2 < tau < 6.9), pitch=-6.0 if down else 0.0)
        for fps, lose, r in self._each(sc, 10.0):
            with self.subTest(fps=fps, lose=lose):
                o = r["product"]
                self.assertFalse(types(o, "MICROSLEEP", "SLEEP"))
                lg = types(o, "LONG_GLANCE")
                self.assertTrue(lg, "no LONG_GLANCE")
                self.assertEqual(lg[0].detail, "down")
                self.assertLess(lg[0].t, WARM_S + 1.2 + 3.5 + 0.5)

    def test_head_drop_with_the_lids_is_suspended(self):
        """The head drops 25 deg on the same frame as the lids (a fast look at the lap): suspended."""
        def sc(tau):
            on = 1.0 < tau < 4.5
            return dict(head_pitch=-25.0 if on else 0.0, ear=SHUT if on else EAR_OPEN, readable=not on)
        for fps, lose, r in self._each(sc, 6.0, {"product": product(), "today": today()}):
            with self.subTest(fps=fps, lose=lose):
                self.assertTrue(types(r["today"], "MICROSLEEP"))
                self.assertFalse(types(r["product"], "MICROSLEEP", "SLEEP"))

    def test_head_drop_just_after_the_lids_is_suspended(self):
        """The head reaches the drop 0.2 s after the lids (inside head_drop_young_s): suspended from the closure's onset."""
        def sc(tau):
            return dict(head_pitch=-25.0 if 1.2 < tau < 4.5 else 0.0, ear=SHUT if 1.0 < tau < 4.5 else EAR_OPEN,
                        readable=not (1.0 < tau < 4.5))
        for fps, lose, r in self._each(sc, 6.0):
            with self.subTest(fps=fps, lose=lose):
                self.assertFalse(types(r["product"], "MICROSLEEP", "SLEEP"))

    def test_fast_closure_with_still_head_is_unchanged(self):
        """Eyes shut 4 s, head still: MICROSLEEP at 1.5 s and SLEEP at 3.0 s, event for event as without the cue."""
        def sc(tau):
            on = 1.0 < tau < 5.0
            return dict(ear=0.08 if on else EAR_OPEN, readable=not on)
        for fps, lose, r in self._each(sc, 7.0, {"product": product(), "today": today()}):
            with self.subTest(fps=fps, lose=lose):
                p = [(e.type, round(e.t, 6), round(e.t_start, 6), round(e.value, 6)) for e in types(r["product"], "MICROSLEEP", "SLEEP")]
                q = [(e.type, round(e.t, 6), round(e.t_start, 6), round(e.value, 6)) for e in types(r["today"], "MICROSLEEP", "SLEEP")]
                self.assertEqual(p, q)
                self.assertEqual([x[0] for x in p], ["MICROSLEEP", "SLEEP"])
                ms, sl = types(r["product"], "MICROSLEEP")[0], types(r["product"], "SLEEP")[0]
                self.assertAlmostEqual(ms.value, 1.5, delta=1.0 / fps + EPS)
                self.assertAlmostEqual(sl.value, 3.0, delta=1.0 / fps + EPS)

    def test_nod_after_closure_still_alerts(self):
        """Eyes shut, the head nods down 25 deg 0.8 s later (sleep): MICROSLEEP and SLEEP as with a still head."""
        def sc(tau):
            on = 1.0 < tau < 5.0
            return dict(ear=0.08 if on else EAR_OPEN, readable=not on, head_pitch=ramp(tau, 1.8, 2.1, 0.0, -25.0) if on else 0.0)
        for fps, lose, r in self._each(sc, 7.0, {"product": product(), "today": today()}):
            with self.subTest(fps=fps, lose=lose):
                p = [(e.type, round(e.t, 6)) for e in types(r["product"], "MICROSLEEP", "SLEEP")]
                q = [(e.type, round(e.t, 6)) for e in types(r["today"], "MICROSLEEP", "SLEEP")]
                self.assertEqual(p, q)
                self.assertEqual([x[0] for x in p], ["MICROSLEEP", "SLEEP"])

    def test_reclosure_after_a_nod_still_alerts(self):
        """Eyes shut 2 s with a nod at 0.8 s, open 0.3 s with the head still down, shut again 2 s: the second closure is no
        look-down (the drop happened with the eyes shut), so it alerts MICROSLEEP again."""
        def sc(tau):
            shut = 1.0 < tau < 3.0 or 3.3 < tau < 5.3
            return dict(ear=0.08 if shut else EAR_OPEN, readable=not shut, head_pitch=ramp(tau, 1.8, 2.1, 0.0, -25.0) if tau < 5.3 else 0.0)
        for fps, lose, r in self._each(sc, 7.0):
            with self.subTest(fps=fps, lose=lose):
                ms = types(r["product"], "MICROSLEEP")
                self.assertEqual(len(ms), 2, [(e.type, e.t) for e in events(r["product"])])
                self.assertGreater(ms[1].t, WARM_S + 3.3)

    def test_look_down_before_calibration_is_suspended(self):
        """At a known speed of 0 the attentive centre is never learned (no calibrated cue can fire), the closure alerts are
        armed after 30 s of eye data: a head drop with the lids is still suspended; a still-head closure still alerts."""
        def sc(tau):
            look = 1.0 < tau < 4.5
            shut = 8.0 < tau < 11.5
            return dict(head_pitch=-25.0 if look else 0.0, ear=SHUT if (look or shut) else EAR_OPEN, readable=not (look or shut))
        for fps, lose, r in self._each(sc, 13.0, speed_kmh=0.0):
            with self.subTest(fps=fps, lose=lose):
                o = r["product"]
                self.assertFalse(any(x.calibrated for x in o))
                self.assertTrue(any(x.drowsy_armed for x in o))
                ms = types(o, "MICROSLEEP")
                self.assertEqual(len(ms), 1)
                self.assertGreater(ms[0].t, WARM_S + 8.0)

    def test_unresponsive_still_fires_in_a_look_down(self):
        """Lids lowered 7 s in a look-down closure: no MICROSLEEP / SLEEP, the eyes-closed UNRESPONSIVE at 6.0 s."""
        def sc(tau):
            on = 1.0 < tau < 8.0
            return dict(head_pitch=-25.0 if on else 0.0, ear=SHUT if on else EAR_OPEN, readable=not on)
        for fps, lose, r in self._each(sc, 9.0):
            with self.subTest(fps=fps, lose=lose):
                o = r["product"]
                self.assertFalse(types(o, "MICROSLEEP", "SLEEP"))
                u = [e for e in types(o, "UNRESPONSIVE") if e.detail == "eyes_closed"]
                self.assertEqual(len(u), 1)
                self.assertAlmostEqual(u[0].value, 6.0, delta=1.0 / fps + EPS)

    def test_head_back_up_ends_the_run(self):
        """A look down without lid change (2 s), the head back up, then a closure 1 s later: MICROSLEEP as usual."""
        def sc(tau):
            shut = 4.0 < tau < 6.5
            return dict(head_pitch=-25.0 if 1.0 < tau < 3.0 else 0.0, ear=0.08 if shut else EAR_OPEN, readable=not shut)
        for fps, lose, r in self._each(sc, 8.0):
            with self.subTest(fps=fps, lose=lose):
                self.assertEqual(len(types(r["product"], "MICROSLEEP")), 1)

    def test_run_has_a_time_limit(self):
        """Uncalibrated (speed 0), head down 14 deg and held there: a closure head_drop_max_s after the drop alerts again."""
        mx = product()["drowsy"]["head_drop_max_s"]

        def sc(tau):
            shut = 2.0 + mx < tau < 4.5 + mx
            return dict(head_pitch=-14.0 if tau > 1.0 else 0.0, ear=0.08 if shut else EAR_OPEN, readable=not shut)
        for fps, lose, r in self._each(sc, mx + 6.0, speed_kmh=0.0):
            with self.subTest(fps=fps, lose=lose):
                self.assertEqual(len(types(r["product"], "MICROSLEEP")), 1)

    def test_one_eye_closed_is_no_closure(self):
        """One lid shut, the other open (a wink held 3 s): the mean EAR is 0.19, relative closure 0.37, under close_on."""
        def sc(tau):
            return dict()
        for fps, lose in RUNS:
            with self.subTest(fps=fps, lose=lose):
                st = stream(fps, sc, 5.0, lose_every=lose)
                st = [(dataclasses.replace(fr, lid=(0.08, EAR_OPEN), r_drowsy=0.19) if WARM_S + 1.0 < fr.t < WARM_S + 4.0 else fr, ctx)
                      for fr, ctx in st]
                eng, outs = go(st, product())
                self._parity(eng)
                self.assertFalse(types(outs, "MICROSLEEP", "SLEEP", "UNRESPONSIVE"))
                self.assertFalse(any(o.eyes_closed == 1 for o in outs if o.t > WARM_S))

    def test_single_frame_dip_is_a_blink(self):
        """One frame of shut lids: a blink, no closure alert; the head-drop cue changes nothing."""
        for fps, lose in RUNS:
            with self.subTest(fps=fps, lose=lose):
                st = stream(fps, lambda tau: dict(), 3.0, lose_every=lose)
                k = next(i for i, (fr, _) in enumerate(st) if fr.t > WARM_S + 1.0)
                fr, ctx = st[k]
                st[k] = (dataclasses.replace(fr, lid=(0.08, 0.08), r_drowsy=0.08, flags=fr.flags & ~F_GAZE), ctx)
                eng, outs = go(st, product())
                self._parity(eng)
                self.assertFalse(types(outs, "MICROSLEEP", "SLEEP", "UNRESPONSIVE"))
                self.assertEqual(sum(1 for o in outs if o.t > WARM_S and o.eyes_closed == 1), 1)

    def test_look_down_closure_left_out_of_perclos(self):
        """Repeated 3 s look-down closures (head and lids together) over 60 s add nothing to PERCLOS; the same closures with
        a still head do."""
        def mk(head):
            def sc(tau):
                ph = tau % 8.0
                on = 1.0 < ph < 4.0
                return dict(head_pitch=-25.0 if (on and head) else 0.0, ear=SHUT if on else EAR_OPEN, readable=not on)
            return sc
        st_h = stream(13.6, mk(True), 62.0)
        st_s = stream(13.6, mk(False), 62.0)
        eng_h, oh = go(st_h, product())
        eng_s, os_ = go(st_s, product())
        self._parity(eng_h)
        self._parity(eng_s)
        ph = [o.perclos for o in oh if o.t > WARM_S + 61.0 and math.isfinite(o.perclos)]
        ps = [o.perclos for o in os_ if o.t > WARM_S + 61.0 and math.isfinite(o.perclos)]
        self.assertTrue(ph and ps)
        self.assertLess(max(ph), 0.05)
        self.assertGreater(min(ps), 0.3)

    def test_quarter_turn_forgets_the_run(self):
        """The head drops 25 deg (a run starts), then the mount quarter-turn (orient_k change) forgets the run and the head
        samples; a closure 0.5 s later with the head still down is no look-down closure and alerts. Without the turn the
        same closure is suspended."""
        def sc(tau):
            shut = 1.5 < tau < 4.5
            return dict(head_pitch=-25.0 if tau > 0.5 else 0.0, ear=0.08 if shut else EAR_OPEN, readable=not shut)
        st = stream(13.6, sc, 6.0)
        turned = [(dataclasses.replace(fr, orient_k=1) if fr.t > WARM_S + 1.0 else fr, ctx) for fr, ctx in st]
        eng, outs = go(turned, product())
        self._parity(eng)
        self.assertTrue(types(outs, "MICROSLEEP"))
        eng, outs = go(st, product())
        self._parity(eng)
        self.assertFalse(types(outs, "MICROSLEEP", "SLEEP"))

    def test_switch_off_is_todays_behaviour(self):
        """head_drop_deg null: the look-down case alerts as before (the cue's own switch)."""
        def sc(tau):
            on = 1.0 < tau < 4.5
            return dict(head_pitch=-25.0 if on else 0.0, ear=SHUT if on else EAR_OPEN, readable=not on)
        st = stream(13.6, sc, 6.0)
        eng, outs = go(st, today())
        self._parity(eng)
        self.assertTrue(types(outs, "MICROSLEEP"))


class OpenEyeGaze(_Scenario):
    """drowsy.look_down_open_z: the calibrated look-down cue takes its gaze only from frames read with open eyes (relative
    closure under 0.3), because a gaze read through closing lids reads low."""

    def test_gaze_read_through_closing_lids_does_not_suspend(self):
        """The lids sink to a relative closure of 0.37 for 0.3 s while the gaze reads 10 model deg down, then shut 4 s with the
        head still: without the rule the closure is a look-down closure (no MICROSLEEP); with it, MICROSLEEP and SLEEP."""
        def sc(tau):
            sinking = 1.0 < tau <= 1.3
            shut = 1.3 < tau < 5.3
            return dict(pitch=-10.0 if sinking else 0.0, ear=0.19 if sinking else 0.08 if shut else EAR_OPEN, readable=not shut)
        for fps, lose, r in self._each(sc, 7.0, {"product": product(), "today": today()}):
            with self.subTest(fps=fps, lose=lose):
                self.assertFalse(types(r["today"], "MICROSLEEP", "SLEEP"))
                self.assertEqual([e.type for e in types(r["product"], "MICROSLEEP", "SLEEP")], ["MICROSLEEP", "SLEEP"])

    def test_gaze_read_with_open_eyes_still_suspends(self):
        """The gaze reads 10 model deg down with the eyes open for 0.5 s, then the lids shut 4 s (head still): a look-down
        closure as before."""
        def sc(tau):
            down = 1.0 < tau <= 1.5
            shut = 1.5 < tau < 5.5
            return dict(pitch=-10.0 if (down or shut) else 0.0, ear=0.08 if shut else EAR_OPEN, readable=not shut)
        for fps, lose, r in self._each(sc, 7.0):
            with self.subTest(fps=fps, lose=lose):
                self.assertFalse(types(r["product"], "MICROSLEEP", "SLEEP"))


if __name__ == "__main__":
    unittest.main()
