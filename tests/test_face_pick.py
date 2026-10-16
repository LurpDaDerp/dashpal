"""Driver-first re-acquisition (glue/mp_glue.c mp_pick_face / mp_face_ref_live, used by pipeline.cc and the HIL host's
hil_host_detect): when the detector acquires a face, a candidate both farther than quality.other_face_box frame widths
from where the pipeline last tracked the face it kept and narrower than (1 - other_face_iod_ratio) x its width is
another face (a passenger) for other_face_accept_s; the best other candidate is picked, and when only such faces are
found the best is reported but not tracked (keep 0).  A Python mirror of the rule asserts the same picks.  Skipped
without a C compiler."""

from __future__ import annotations

import ctypes
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

W = 320          # the board's frame width (APP_FRAME_W)
BOX, RATIO, ACCEPT = 0.15, 0.4, 30.0


class Roi(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_double), ("cy", ctypes.c_double), ("w", ctypes.c_double), ("h", ctypes.c_double),
                ("rotation", ctypes.c_double)]


class Ref(ctypes.Structure):
    _fields_ = [("valid", ctypes.c_int), ("cx", ctypes.c_double), ("cy", ctypes.c_double), ("w", ctypes.c_double),
                ("t", ctypes.c_double)]


def py_live(ref, t: float, accept_s: float = ACCEPT) -> bool:
    if ref is None or not math.isfinite(t) or not math.isfinite(ref[3]):
        return False
    return 0.0 <= t - ref[3] <= accept_s


def py_pick(cands, ref, live: bool, box: float = BOX, ratio: float = RATIO, width: int = W):
    """The Python mirror: cands [(cx, cy, w, score)], ref (cx, cy, w, t)."""
    if not cands:
        return -1, 1
    best_any, best_ok = 0, -1
    for i, (cx, cy, w, s) in enumerate(cands):
        if s > cands[best_any][3]:
            best_any = i
        other = (live and ref[2] > 0 and math.hypot(cx - ref[0], cy - ref[1]) / width > box and w / ref[2] < 1.0 - ratio)
        if not other and (best_ok < 0 or s > cands[best_ok][3]):
            best_ok = i
    return (best_ok, 1) if best_ok >= 0 else (best_any, 0)


class FacePick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hil_twin import build_host_lib
            cls.lib = ctypes.CDLL(str(build_host_lib()))
        except Exception as exc:  # noqa: BLE001 - no compiler / cmake here
            raise unittest.SkipTest(f"libhil_host unavailable: {exc}")
        cls.lib.mp_pick_face.argtypes = [ctypes.POINTER(Roi), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(Ref),
                                         ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        cls.lib.mp_pick_face.restype = ctypes.c_int
        cls.lib.mp_face_ref_live.argtypes = [ctypes.POINTER(Ref), ctypes.c_double, ctypes.c_double]
        cls.lib.mp_face_ref_live.restype = ctypes.c_int

    def pick(self, cands, ref, t: float):
        n = len(cands)
        rois = (Roi * max(1, n))(*[Roi(cx, cy, w, w, 0.0) for cx, cy, w, _ in cands])
        scores = (ctypes.c_float * max(1, n))(*[s for *_, s in cands])
        r = Ref(1, *ref) if ref is not None else Ref(0, 0.0, 0.0, 0.0, 0.0)
        live = self.lib.mp_face_ref_live(ctypes.byref(r), t, ACCEPT)
        keep = ctypes.c_int(-1)
        i = self.lib.mp_pick_face(rois, scores, n, ctypes.byref(r), live, BOX, RATIO, W, ctypes.byref(keep))
        want_live = py_live(ref, t)
        self.assertEqual(bool(live), want_live)
        self.assertEqual((i, keep.value), py_pick(cands, ref, want_live))          # the mirror agrees
        return i, keep.value

    DRIVER = (160.0, 120.0, 100.0)                      # the ROI centre and width where the driver was tracked
    REF = (160.0, 120.0, 100.0, 10.0)                   # ... at t = 10 s
    PASSENGER = (160.0 + 0.3 * W, 110.0, 50.0)          # 0.3 frame widths away, half the width

    def test_a_no_ref_takes_the_highest_score(self):
        self.assertEqual(self.pick([(*self.DRIVER, 0.7), (*self.PASSENGER, 0.9)], None, 12.0), (1, 1))

    def test_b_the_driver_beats_a_higher_scoring_passenger(self):
        self.assertEqual(self.pick([(*self.PASSENGER, 0.95), (*self.DRIVER, 0.6)], self.REF, 12.0), (1, 1))

    def test_c_only_the_passenger_is_reported_not_kept(self):
        self.assertEqual(self.pick([(*self.PASSENGER, 0.95)], self.REF, 12.0), (0, 0))
        self.assertEqual(self.pick([(*self.PASSENGER, 0.8), (self.PASSENGER[0] + 20, 100.0, 45.0, 0.9)], self.REF, 12.0), (1, 0))

    def test_d_a_ref_older_than_accept_s_is_stale(self):
        self.assertEqual(self.pick([(*self.PASSENGER, 0.95)], self.REF, 10.0 + ACCEPT + 0.01), (0, 1))
        self.assertEqual(self.pick([(*self.PASSENGER, 0.95)], self.REF, 10.0 + ACCEPT), (0, 0))   # exactly accept_s: live

    def test_e_a_larger_face_far_away_is_kept(self):
        self.assertEqual(self.pick([(160.0 + 0.3 * W, 120.0, 150.0, 0.9)], self.REF, 12.0), (0, 1))

    def test_f_a_turned_head_in_place_is_kept(self):
        self.assertEqual(self.pick([(165.0, 121.0, 50.0, 0.9)], self.REF, 12.0), (0, 1))

    def test_g_a_camera_bump_is_kept(self):
        self.assertEqual(self.pick([(160.0 + 0.2 * W, 120.0, 90.0, 0.9)], self.REF, 12.0), (0, 1))

    def test_h_not_live_takes_the_highest_score(self):
        rois = (Roi * 2)(Roi(*self.PASSENGER, 50.0, 0.0), Roi(*self.DRIVER, 100.0, 0.0))
        scores = (ctypes.c_float * 2)(0.95, 0.6)
        r = Ref(1, *self.REF)
        keep = ctypes.c_int(-1)
        self.assertEqual(self.lib.mp_pick_face(rois, scores, 2, ctypes.byref(r), 0, BOX, RATIO, W, ctypes.byref(keep)), 0)
        self.assertEqual(keep.value, 1)

    def test_i_a_clock_that_went_back_makes_the_ref_stale(self):
        self.assertEqual(self.pick([(*self.PASSENGER, 0.95)], self.REF, 9.0), (0, 1))
        self.assertEqual(self.pick([(*self.PASSENGER, 0.95)], self.REF, math.nan), (0, 1))   # the bench: no time

    def test_ties_keep_the_first_and_none_gives_minus_one(self):
        self.assertEqual(self.pick([(*self.DRIVER, 0.8), (165.0, 120.0, 98.0, 0.8)], self.REF, 12.0), (0, 1))
        self.assertEqual(self.pick([], self.REF, 12.0), (-1, 1))

    def test_both_conditions_are_needed(self):
        """Far but as wide (a bump), or narrow but in place (a turned head): kept; only far AND narrow is another face."""
        self.assertEqual(self.pick([(160.0 + 0.16 * W, 120.0, 61.0, 0.9)], self.REF, 12.0), (0, 1))   # 0.61 x: not narrower
        self.assertEqual(self.pick([(160.0 + 0.16 * W, 120.0, 59.0, 0.9)], self.REF, 12.0), (0, 0))
        self.assertEqual(self.pick([(160.0 + 0.14 * W, 120.0, 40.0, 0.9)], self.REF, 12.0), (0, 1))   # 0.14 W: not farther


class PipelineSource(unittest.TestCase):
    """pipeline.cc keeps the reference and applies keep exactly as the twin does (text pins)."""

    def test_pipeline_applies_the_pick(self):
        src = (ROOT / "firmware/xiao_esp32s3_sense/main/pipeline.cc").read_text(encoding="utf-8")
        self.assertIn("mp_pick_face(rois, scores, n, &s_ref, ref_live, s_rule_box, s_rule_ratio, img->width, keep);", src)
        self.assertIn("const int ref_live = mp_face_ref_live(&s_ref, t, s_rule_accept_s);", src)
        body = src[src.index('extern "C" int pipeline_process('):]
        nokeep = body[body.index("if (!keep) {"):]
        self.assertLess(nokeep.index("s_have_prev = 0;"), nokeep.index("return 0;"))
        self.assertLess(body.index("if (!keep) {"), body.index("set_ref(&roi, t);"))
        reset = src[src.index('extern "C" void pipeline_reset(void)'):]
        self.assertIn("s_ref.valid = 0;", reset[:reset.index("}")])
        main = (ROOT / "firmware/xiao_esp32s3_sense/main/main.cpp").read_text(encoding="utf-8")
        self.assertIn("pipeline_process(f->fb, f->t, &f->res)", main)
        self.assertIn("pipeline_process(rf, NAN, &r)", main)
        # the rule's numbers are set once at boot, before the pipeline task exists (the only writer)
        at = main.index("pipeline_set_face_rule(s_settings.engine.quality.other_face_box, s_settings.engine.quality.other_face_iod_ratio,")
        self.assertLess(at, main.index("xTaskCreateStaticPinnedToCore(pipeline_task"))
        self.assertEqual(main.count("pipeline_set_face_rule("), 1)
        twin = (ROOT / "tools/hil_twin.py").read_text(encoding="utf-8")
        self.assertIn('self.pipe.process(frame, float(info["t"]))', twin)
        self.assertIn("self.ref = (roi.cx, roi.cy, roi.w, t)", twin)


if __name__ == "__main__":
    unittest.main()
