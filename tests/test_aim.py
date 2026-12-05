"""The setup's aim score (dms/legacy/aim.py and its C twin, the frozen dms_aim.c, docs/AIM_LIMITS.md): the worked table, monotonic ramps,
the hint's priority, NaN and no face, the mirrored swap, C parity on random inputs and on real Look Both Ways landmark
boxes, and the aim.* settings in both engines."""

from __future__ import annotations

import ctypes
import json
import math
import random
import sys
import unittest
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dms.legacy.aim import (AIM_HINTS, HINT_CAM_HIGH, HINT_CAM_LEFT, HINT_CAM_LOW, HINT_CAM_RIGHT, HINT_EDGE_BOTTOM, HINT_EDGE_LEFT,  # noqa: E402
                     HINT_EDGE_RIGHT, HINT_EDGE_TOP, HINT_GOOD, HINT_NO_FACE, HINT_TILTED, HINT_TOO_CLOSE, HINT_TOO_DARK,
                     HINT_TOO_FAR, AimInput, aim_box, aim_placement, aim_score)
from dms.legacy.config import AimConfig, DmsConfig  # noqa: E402
from dms_core_host import build_library, config_struct  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CFG = AimConfig()


def box(cx: float, cy: float, iod: float, l: float = 0.78, r: float = 0.84, u: float = 0.58, d: float = 1.31):
    """A landmark box around the eye midpoint (cx, cy), with the face's own extent in IODs (a frontal LBW face)."""
    return cx - l * iod, cx + r * iod, cy - u * iod, cy + d * iod


def inp(b, iod, yaw, pitch, roll=0.0, luma=45.0, mirrored=False, face=True) -> AimInput:
    return AimInput(face=face, x0=b[0], x1=b[1], y0=b[2], y1=b[3], aspect=0.75, iod=iod, yaw=yaw, pitch=pitch, roll=roll, luma=luma,
                    mirrored=mirrored)


# docs/AIM_LIMITS.md "Worked values": (case, input, score, hint)
TABLE = [
    ("centred, 650 mm, frontal", inp(box(0.50, 0.375, 0.105), 0.105, 1.0, 5.0), 1.0, HINT_GOOD),
    ("no face", AimInput(face=False), 0.0, HINT_NO_FACE),
    ("eye midpoint at x 0.80", inp(box(0.80, 0.375, 0.120), 0.120, 1.0, 5.0), 1.0, HINT_GOOD),
    ("eye midpoint at x 0.86", inp(box(0.86, 0.375, 0.125), 0.125, 1.0, 5.0), 0.5091, HINT_EDGE_RIGHT),
    ("landmark box touches the right edge", inp((0.776, 1.0, 0.30, 0.55), 0.132, 1.0, 5.0), 0.0, HINT_EDGE_RIGHT),
    ("eyes high", inp(box(0.50, 0.58 * 0.11 + 0.2 * 0.11, 0.11), 0.11, 1.0, 5.0), 0.5, HINT_EDGE_TOP),
    ("chin 0.10 IOD below the bottom edge", inp((0.40, 0.60, 0.40, 0.75 + 0.1 * 0.11), 0.11, 1.0, 5.0), 0.3333, HINT_EDGE_BOTTOM),
    ("very close, iod 0.26: still fits", inp(box(0.50, 0.375, 0.26), 0.26, 1.0, 5.0), 1.0, HINT_GOOD),
    ("too close, iod 0.33: no aim fits", inp(box(0.50, 0.375, 0.33), 0.33, 1.0, 5.0), 0.0879, HINT_TOO_CLOSE),
    ("iod 0.081", inp(box(0.50, 0.375, 0.081), 0.081, 1.0, 5.0), 0.5, HINT_TOO_FAR),
    ("iod 0.070", inp(box(0.50, 0.375, 0.070), 0.070, 1.0, 5.0), 0.0, HINT_TOO_FAR),
    ("camera 30 deg to the driver's right", inp(box(0.50, 0.375, 0.095), 0.095, 30.0, 5.0), 1.0, HINT_GOOD),
    ("camera 40 deg to the driver's right", inp(box(0.50, 0.375, 0.086), 0.086, 40.0, 4.0), 0.5, HINT_CAM_RIGHT),
    ("camera 40 deg to the driver's left", inp(box(0.50, 0.375, 0.090), 0.090, -40.0, 4.0), 0.5, HINT_CAM_LEFT),
    ("camera high", inp(box(0.50, 0.375, 0.105), 0.105, 1.0, -27.5), 0.5, HINT_CAM_HIGH),
    ("camera low", inp(box(0.50, 0.375, 0.105), 0.105, 1.0, 25.0), 0.5, HINT_CAM_LOW),
    ("yaw 40 and pitch -27.5", inp(box(0.50, 0.375, 0.105), 0.105, 40.0, -27.5), 0.25, HINT_CAM_RIGHT),
    ("roll 45", inp(box(0.50, 0.375, 0.105), 0.105, 1.0, 5.0, roll=45.0), 0.5, HINT_TILTED),
    ("face luma 25", inp(box(0.50, 0.375, 0.105), 0.105, 1.0, 5.0, luma=25.0), 0.5, HINT_TOO_DARK),
]


class AimIn(ctypes.Structure):
    _fields_ = [("face", ctypes.c_int)] + [(n, ctypes.c_double) for n in
                                           ("x0", "x1", "y0", "y1", "aspect", "iod", "yaw", "pitch", "roll", "luma")] + [
        ("mirrored", ctypes.c_int)]


class AimOut(ctypes.Structure):
    _fields_ = [("score", ctypes.c_double), ("hint", ctypes.c_int)] + [(n, ctypes.c_double) for n in
                                                                        ("s_frame", "s_size", "s_angle", "s_roll", "s_light")] + [
        ("fully_in_frame", ctypes.c_int)]


_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(str(build_library()))
        L.dms_config_sizeof.restype = ctypes.c_size_t
        L.dms_config_set.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
        L.dms_config_set.restype = ctypes.c_int
        L.dms_config_validate.argtypes = [ctypes.c_void_p]
        L.dms_config_validate.restype = ctypes.c_char_p
        L.dms_aim_box.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        L.dms_aim_score.argtypes = [ctypes.POINTER(AimIn), ctypes.c_void_p, ctypes.POINTER(AimOut)]
        L.dms_aim_placement.argtypes = [ctypes.POINTER(AimIn), ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
                                        ctypes.POINTER(ctypes.c_int)]
        _LIB = L
    return _LIB


def c_score(i: AimInput, cbuf) -> AimOut:
    ci = AimIn(int(i.face), i.x0, i.x1, i.y0, i.y1, i.aspect, i.iod, i.yaw, i.pitch, i.roll, i.luma, int(i.mirrored))
    out = AimOut()
    lib().dms_aim_score(ctypes.byref(ci), cbuf, ctypes.byref(out))
    return out


class Reference(unittest.TestCase):
    def test_reference_table(self):
        self.assertEqual(len(TABLE), 19)
        for name, i, score, hint in TABLE:
            r = aim_score(i, CFG)
            self.assertAlmostEqual(r.score, score, delta=1e-4, msg=name)
            self.assertEqual(AIM_HINTS[r.hint], AIM_HINTS[hint], name)

    def test_mirrored_swaps_the_camera_sides_only(self):
        for name, i, score, hint in TABLE:
            r = aim_score(replace(i, mirrored=True), CFG)
            want = {HINT_CAM_RIGHT: HINT_CAM_LEFT, HINT_CAM_LEFT: HINT_CAM_RIGHT}.get(hint, hint)
            self.assertEqual((AIM_HINTS[r.hint], round(r.score, 4)), (AIM_HINTS[want], round(score, 4)), name)

    def test_fully_in_frame_and_good(self):
        r = aim_score(TABLE[0][1], CFG)
        self.assertTrue(r.fully_in_frame)
        self.assertFalse(aim_score(TABLE[4][1], CFG).fully_in_frame)              # the box touches the right edge
        g = aim_score(inp(box(0.5, 0.375, 0.105), 0.105, 34.0, 5.0), CFG)         # s_yaw 0.8: not good, hint the angle
        self.assertAlmostEqual(g.score, 0.8)
        self.assertEqual(g.hint, HINT_CAM_RIGHT)

    def test_ramps_monotonic_and_continuous(self):
        """Each input swept from its good value toward a bad edge (the others at the centred case): the score never rises,
        and no step is larger than the steepest ramp allows."""
        base = TABLE[0][1]
        n = 400
        sweeps = {
            "yaw": (lambda v: replace(base, yaw=v), 0.0, 70.0, 1 / 20),
            "yaw_neg": (lambda v: replace(base, yaw=v), 0.0, -70.0, 1 / 20),
            "pitch_up": (lambda v: replace(base, pitch=v), 0.0, 40.0, 1 / 10),
            "pitch_down": (lambda v: replace(base, pitch=v), 0.0, -45.0, 1 / 15),
            "roll": (lambda v: replace(base, roll=v), 0.0, 70.0, 1 / 20),
            "luma": (lambda v: replace(base, luma=v), 45.0, 10.0, 1 / 10),
            "iod": (lambda v: inp(box(0.5, 0.375, v), v, 1.0, 5.0), 0.105, 0.06, 1 / 0.018),
            "right": (lambda v: inp(box(v, 0.375, 0.105), 0.105, 1.0, 5.0), 0.5, 1.0, 1 / (0.55 * 0.105)),
            "left": (lambda v: inp(box(v, 0.375, 0.105), 0.105, 1.0, 5.0), 0.5, 0.0, 1 / (0.55 * 0.105)),
            "up": (lambda v: inp(box(0.5, v, 0.105), 0.105, 1.0, 5.0), 0.375, 0.0, 1 / (0.40 * 0.105)),
            "down": (lambda v: inp(box(0.5, v, 0.105), 0.105, 1.0, 5.0), 0.375, 0.75, 1 / (0.30 * 0.105)),
        }
        for name, (make, a, b, slope) in sweeps.items():
            prev = None
            step = abs(b - a) / n
            for k in range(n + 1):
                s = aim_score(make(a + (b - a) * k / n), CFG).score
                if prev is not None:
                    self.assertLessEqual(s, prev + 1e-12, f"{name} rose at step {k}")
                    self.assertLessEqual(prev - s, slope * step + 1e-9, f"{name} jumped at step {k}")
                prev = s
            self.assertLess(prev, 0.6, name)

    def test_hint_priority(self):
        """Equal parts resolve in the order light, frame, size, angle, roll; the frame gives TOO_CLOSE before a side."""
        b = box(0.5, 0.375, 0.105)
        both = inp(b, 0.105, 40.0, 5.0, roll=45.0, luma=25.0)                     # light, angle and roll all 0.5
        self.assertEqual(aim_score(both, CFG).hint, HINT_TOO_DARK)
        self.assertEqual(aim_score(replace(both, luma=45.0), CFG).hint, HINT_CAM_RIGHT)
        self.assertEqual(aim_score(replace(both, luma=45.0, yaw=1.0), CFG).hint, HINT_TILTED)
        exact = replace(CFG, iod_bad=0.0625, iod_good=0.125)                      # binary-exact ends: size exactly 0.5
        small = inp(box(0.5, 0.375, 0.09375), 0.09375, 40.0, 5.0)                 # size 0.5, angle 0.5
        self.assertEqual(aim_score(small, exact).hint, HINT_TOO_FAR)
        x = 0.55 * 0.105 * 0.5                                                   # left margin 0.275 IOD: frame 0.5
        edge = inp((x, x + 0.18, 0.30, 0.50), 0.105, 40.0, 5.0)
        self.assertEqual(aim_score(edge, CFG).hint, HINT_EDGE_LEFT)               # frame before angle
        wide = inp((0.0, 1.0, 0.1, 0.5), 0.105, 1.0, 5.0)                         # wider than the picture allows
        self.assertEqual(aim_score(wide, CFG).hint, HINT_TOO_CLOSE)
        tall = inp((0.4, 0.6, 0.0, 0.75), 0.105, 1.0, 5.0)
        self.assertEqual(aim_score(tall, CFG).hint, HINT_TOO_CLOSE)
        corner = inp((0.0, 0.2, 0.0, 0.2), 0.105, 1.0, 5.0)                       # left and top both 0: left first
        self.assertEqual(aim_score(corner, CFG).hint, HINT_EDGE_LEFT)

    def test_nan_and_no_face(self):
        b = box(0.5, 0.375, 0.105)
        good = inp(b, 0.105, 1.0, 5.0)
        for f in ("x0", "x1", "y0", "y1", "yaw", "pitch", "iod"):
            r = aim_score(replace(good, **{f: math.nan}), CFG)
            self.assertEqual((r.score, r.hint), (0.0, HINT_NO_FACE), f)
        for iod in (0.0, -0.1):
            self.assertEqual(aim_score(replace(good, iod=iod), CFG).hint, HINT_NO_FACE)
        self.assertEqual(aim_score(replace(good, face=False), CFG).hint, HINT_NO_FACE)
        r = aim_score(replace(good, roll=math.nan, luma=math.nan), CFG)
        self.assertEqual((r.score, r.hint, r.s_roll, r.s_light), (1.0, HINT_GOOD, 1.0, 1.0))

    def test_placement_is_the_score_without_the_light(self):
        """aim_placement: the lowest of frame, size, angle and roll (the aim watch's input: a dark cabin is not fixed by
        moving the camera) and which of them it is, the earlier on a tie."""
        for name, i, _, hint in TABLE:
            r = aim_score(i, CFG)
            place, limit = aim_placement(i, CFG)
            if hint == HINT_NO_FACE:
                self.assertTrue(math.isnan(place), name)
                self.assertEqual(limit, -1, name)
                continue
            parts = (r.s_frame, r.s_size, r.s_angle, r.s_roll)
            self.assertEqual(place, min(parts), name)
            self.assertEqual(limit, parts.index(min(parts)), name)
        dark = inp(box(0.5, 0.375, 0.105), 0.105, 1.0, 5.0, luma=10.0)
        self.assertEqual(aim_score(dark, CFG).score, 0.0)
        self.assertEqual(aim_placement(dark, CFG), (1.0, 0))                      # all parts 1: the frame, first
        self.assertEqual(aim_placement(TABLE[12][1], CFG), (0.5, 2))              # camera 40 deg right: the angle
        self.assertEqual(aim_placement(TABLE[17][1], CFG), (0.5, 3))              # roll 45: the roll

    def test_aim_box(self):
        lm = np.zeros((478, 3), dtype=np.float32)
        lm[:, 0] = np.linspace(0.3, 0.6, 478)
        lm[:, 1] = np.linspace(0.2, 0.8, 478)
        self.assertEqual(aim_box(lm, 640, 480), (float(np.float32(0.3)), float(np.float32(0.6)),
                                                 float(np.float32(0.2)) * 0.75, float(np.float32(0.8)) * 0.75))
        lm[7, 1] = np.nan
        self.assertTrue(all(math.isnan(v) for v in aim_box(lm, 640, 480)))


def random_input(rng: random.Random) -> AimInput:
    def maybe_nan(v, p=0.03):
        return math.nan if rng.random() < p else v
    iod = rng.choice([rng.uniform(0.03, 0.4), rng.choice([0.072, 0.09, 0.0, -0.01])])
    cx, cy = rng.uniform(-0.1, 1.1), rng.uniform(-0.1, 0.85)
    b = box(cx, cy, iod if iod > 0 else 0.1, *(rng.uniform(0.5, 1.0) for _ in range(2)), rng.uniform(0.4, 0.8), rng.uniform(1.0, 1.6))
    return AimInput(face=rng.random() > 0.03, x0=maybe_nan(b[0]), x1=maybe_nan(b[1]), y0=maybe_nan(b[2]), y1=maybe_nan(b[3]),
                    aspect=rng.choice([0.75, 0.75, 0.5625]), iod=maybe_nan(iod),
                    yaw=maybe_nan(rng.choice([rng.uniform(-80, 80), rng.choice([30.0, -30.0, 50.0, 0.0])])),
                    pitch=maybe_nan(rng.choice([rng.uniform(-50, 45), rng.choice([20.0, -20.0, 30.0, -35.0])])),
                    roll=maybe_nan(rng.uniform(-80, 80), 0.1), luma=maybe_nan(rng.uniform(0, 80), 0.1),
                    mirrored=rng.random() < 0.5)


class CParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cbuf = config_struct(lib(), DmsConfig())

    def test_table_and_random_inputs(self):
        rng = random.Random(20261017)
        cases = [t[1] for t in TABLE] + [random_input(rng) for _ in range(20_000)]
        hints = set()
        for i in cases:
            py, c = aim_score(i, CFG), c_score(i, self.cbuf)
            self.assertLessEqual(abs(py.score - c.score), 1e-12, i)
            self.assertEqual(py.hint, c.hint, i)
            self.assertEqual(int(py.fully_in_frame), c.fully_in_frame, i)
            for f in ("s_frame", "s_size", "s_angle", "s_roll", "s_light"):
                self.assertLessEqual(abs(getattr(py, f) - getattr(c, f)), 1e-12, (f, i))
            hints.add(py.hint)
            place, limit = aim_placement(i, CFG)
            ci = AimIn(int(i.face), i.x0, i.x1, i.y0, i.y1, i.aspect, i.iod, i.yaw, i.pitch, i.roll, i.luma, int(i.mirrored))
            cp, cl = ctypes.c_double(), ctypes.c_int()
            lib().dms_aim_placement(ctypes.byref(ci), self.cbuf, ctypes.byref(cp), ctypes.byref(cl))
            self.assertEqual(cl.value, limit, i)
            self.assertTrue((math.isnan(place) and math.isnan(cp.value)) or abs(place - cp.value) <= 1e-12, i)
        self.assertEqual(hints, set(range(14)))                                  # every hint exercised

    def test_box_on_lbw_frames(self):
        path = DATA / "lbw_frames_200.npz"
        if not path.is_file():
            self.skipTest("tests/data/lbw_frames_200.npz (the Look Both Ways frames, not in the repository) is missing")
        z = np.load(path)["landmarks"]
        box4 = (ctypes.c_double * 4)()
        for k in range(len(z)):
            lm = np.ascontiguousarray(z[k], dtype=np.float32)
            for w, h in ((800, 800), (640, 480)):
                lib().dms_aim_box(lm.ctypes.data, w, h, box4)
                py = aim_box(lm, w, h)
                for a, b in zip(py, box4):
                    self.assertLessEqual(abs(a - b), 1e-6)
        lib().dms_aim_box(None, 640, 480, box4)
        self.assertTrue(all(math.isnan(v) for v in box4))


class SweepCells(unittest.TestCase):
    """tests/data/aim_cells.json (the measured placements of docs/AIM_LIMITS.md, made by the 3.x tool aim_eval.py) scored at
    their resting pose with the default limits"""

    @staticmethod
    def score_cell(c: dict):
        r = c["rest"]
        f = lambda k: math.nan if r[k] is None else float(r[k])  # noqa: E731
        return aim_score(AimInput(face=bool(r["face"]), x0=f("x0"), x1=f("x1"), y0=f("y0"), y1=f("y1"), aspect=float(r["aspect"]),
                                  iod=f("iod"), yaw=f("yaw"), pitch=f("pitch"), roll=f("roll"), luma=f("luma")), AimConfig())

    def test_sweep_cells(self):
        cells = json.loads((DATA / "aim_cells.json").read_text(encoding="utf-8"))["cells"]
        scored = [(c, self.score_cell(c).score) for c in cells]
        self.assertGreaterEqual(len(cells), 300)
        unreliable = [s for c, s in scored if c["class"] == "unreliable"]
        self.assertTrue(unreliable)
        self.assertLess(max(unreliable), 0.60)                                      # no unreliable placement looks good

        def core(c) -> bool:
            r = c["rest"]
            if c["set"] == 0:                                                       # the camera's angle, 650 mm, centred
                return abs(c["az"]) <= 30 and -20 <= c["el"] <= 10
            if c["set"] in (2, 4):                                                  # distance, centred
                return 300 <= c["dist"] <= 725
            if c["set"] == 6:                                                       # roll
                return abs(c["roll_place"]) <= 35
            if c["set"] in (8, 9, 10, 11) and r["face"] and r["iod"]:               # edges: every margin at its good end
                i = r["iod"]
                return (r["x0"] / i >= 0.55 and (1 - r["x1"]) / i >= 0.55 and r["y0"] / i >= 0.40
                        and (r["aspect"] - r["y1"]) / i >= 0.10)
            return False
        cores = [(c, s) for c, s in scored if core(c)]
        self.assertGreaterEqual(len(cores), 60)
        for c, s in cores:
            self.assertGreaterEqual(s, 0.90, (c["set_name"], c["az"], c["el"], c["dist"], c["offx"], c["offy"]))
        reliable = [s for c, s in scored if c["class"] == "reliable"]
        self.assertGreaterEqual(np.mean(np.array(reliable) >= 0.90), 0.70)


class Config(unittest.TestCase):
    def test_config_keys(self):
        """Every aim.* key exists in both engines with the same default and is settable at run time."""
        cfg = DmsConfig()
        names = [f.name for f in fields(AimConfig)]
        self.assertEqual(len(names), 24)
        cbuf = config_struct(lib(), cfg)
        for n in names:
            self.assertEqual(lib().dms_config_set(cbuf, f"aim.{n}".encode(), getattr(cfg.aim, n)), 0, n)
        self.assertEqual(lib().dms_config_set(cbuf, b"aim.nope", 1.0), -1)
        # a changed key changes the C score as it does the Python one
        changed = DmsConfig()
        changed.set("aim.yaw_good_deg", 45.0)
        changed.set("aim.yaw_bad_deg", 60.0)
        cb = config_struct(lib(), changed)
        i = inp(box(0.5, 0.375, 0.105), 0.105, 40.0, 5.0)
        self.assertEqual(aim_score(i, changed.aim).score, 1.0)
        self.assertEqual(c_score(i, cb).score, 1.0)
        self.assertEqual(c_score(i, config_struct(lib(), DmsConfig())).score, 0.5)

    def test_validation_in_both_engines(self):
        self.assertIsNone(lib().dms_config_validate(config_struct(lib(), DmsConfig())))
        for key, value in (("aim.side_good_iod", 0.0), ("aim.yaw_bad_deg", 30.0), ("aim.pitch_down_good_deg", 25.0),
                           ("aim.good_score", 0.0), ("aim.good_score", 1.5), ("aim.luma_good", 20.0)):
            cfg = DmsConfig()
            cfg.set(key, value)
            with self.assertRaises(ValueError, msg=key):
                cfg.validate()
            msg = lib().dms_config_validate(config_struct(lib(), cfg))
            self.assertIsNotNone(msg, key)
            self.assertTrue(msg.startswith(b"aim:"), (key, msg))

    def test_watch_and_eye_settings_in_both_engines(self):
        """The aim watch's aim.watch_* and the eye-centred calibration's calibration.eyes_* keys: their defaults, set at
        run time in both engines, and the same checks in both validations."""
        cfg = DmsConfig()
        want = {"aim.watch_bad_score": 0.50, "aim.watch_ok_score": 0.60, "aim.watch_head_deg": 15.0, "aim.watch_raise_s": 120.0,
                "aim.watch_clear_s": 120.0, "calibration.eyes_weight": 1.0, "calibration.eyes_centred_x": 0.05,
                "calibration.eyes_centred_y": 0.05, "calibration.eyes_ref_x": -0.0013, "calibration.eyes_ref_x_deg": -0.0056,
                "calibration.eyes_ref_y": -0.0943, "calibration.eyes_ref_y_deg": 0.0090, "calibration.eyes_min_samples": 10, "calibration.eyes_min_share": 0.25,
                "calibration.eyes_agree_deg": 4.0}
        cbuf = config_struct(lib(), cfg)
        for key, value in want.items():
            sec, name = key.split(".")
            self.assertEqual(getattr(getattr(cfg, sec), name), value, key)
            self.assertEqual(lib().dms_config_set(cbuf, key.encode(), value), 0, key)
        for key, value in (("aim.watch_bad_score", 0.7), ("aim.watch_ok_score", 1.5), ("aim.watch_raise_s", 0.0),
                           ("aim.watch_clear_s", -1.0), ("aim.watch_head_deg", 0.0), ("calibration.eyes_weight", 0.5),
                           ("calibration.eyes_centred_x", 0.0), ("calibration.eyes_centred_y", 0.6),
                           ("calibration.eyes_min_share", 1.5), ("calibration.eyes_min_samples", 2),
                           ("calibration.eyes_agree_deg", 0.0)):
            bad = DmsConfig()
            bad.set(key, value)
            with self.assertRaises(ValueError, msg=key):
                bad.validate()
            msg = lib().dms_config_validate(config_struct(lib(), bad))
            self.assertIsNotNone(msg, key)
            self.assertTrue(msg.startswith(key.split(".")[0].encode() + b":"), (key, msg))


if __name__ == "__main__":
    unittest.main()
