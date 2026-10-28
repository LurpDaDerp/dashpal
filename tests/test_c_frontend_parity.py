"""C front end (dms_frontend.c, dms_geometry.c) vs dms/features.py extract() on real Look Both
Ways landmarks.  The C cloud is float32 and the Python one float64, so the records agree to a
tolerance, not bit for bit; the engines themselves are compared on identical records by
tests/test_c_core_parity.py."""

from __future__ import annotations

import ctypes
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dms.config import DmsConfig  # noqa: E402
from dms.face_geometry import SIGNATURE_LEN  # noqa: E402
from dms.features import SCALAR_FIELDS, extract  # noqa: E402
from test_c_parity import build_library  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


NEW_FIELDS = ("iris_x", "iris_y", "aim_place")


class Input(ctypes.Structure):
    _fields_ = ([("t", ctypes.c_double), ("face", ctypes.c_int)]
                + [(n, ctypes.c_double) for n in SCALAR_FIELDS[2:SCALAR_FIELDS.index("sharpness") + 1]]
                + [("sig", ctypes.c_double * SIGNATURE_LEN)]
                + [(n, ctypes.c_double) for n in SCALAR_FIELDS[SCALAR_FIELDS.index("sharpness") + 1:]])


def config_struct(lib, cfg: DmsConfig):
    buf = ctypes.create_string_buffer(lib.dms_config_sizeof())
    lib.dms_config_defaults(buf)
    for key, value in cfg.numeric_items():
        lib.dms_config_set(buf, key.encode(), ctypes.c_double(value))
    return buf


class TestFrontendParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = lib = ctypes.CDLL(str(build_library()))
        lib.dms_config_sizeof.restype = ctypes.c_size_t
        lib.dms_input_sizeof.restype = ctypes.c_size_t
        lib.dms_frontend_sizeof.restype = ctypes.c_size_t
        lib.dms_config_set.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
        lib.dms_frontend_process.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        assert lib.dms_input_sizeof() == ctypes.sizeof(Input)

    def test_lbw_frames(self):
        lib = self.lib
        cfg = DmsConfig()
        cfg.front_end.focal_scale = 1.1614
        cbuf = config_struct(lib, cfg)
        fe = ctypes.create_string_buffer(lib.dms_frontend_sizeof())
        lib.dms_frontend_init(fe, None, cbuf, None)
        z = np.load(DATA / "lbw_frames_200.npz")
        worst: dict[str, float] = {}
        limits: list = []
        n = 0
        for k in range(len(z["landmarks"])):
            lm = z["landmarks"][k].astype(np.float32)
            gaze = z["gaze"][k].astype(np.float32)
            py = extract(0.2 * k, lm.astype(np.float64), 800, 800, gaze.astype(np.float64), det_score=1.0)
            if not py.face:
                continue
            out = Input()
            lib.dms_frontend_process(fe, ctypes.c_double(0.2 * k), lm.ctypes.data, 800, 800, ctypes.c_double(1.0), 0,
                                     gaze.ctypes.data, None, ctypes.byref(out))
            self.assertEqual(out.face, 1)
            n += 1
            for name in SCALAR_FIELDS:
                if name in ("t", "face", "speed_kmh", "yaw_rate_dps", "local_min", "brightness", "sharpness", "gaze_age",
                            "aim_limit"):
                    continue
                a, b = getattr(py, name), getattr(out, name)
                if math.isnan(a) and math.isnan(b):
                    continue
                if name in NEW_FIELDS:
                    self.assertEqual(math.isnan(a), math.isnan(b), name)
                worst[name] = max(worst.get(name, 0.0), abs(a - b))
            # the part that limits the placement: the same, unless the Python parts tie within the float32 cloud's noise
            if py.aim_limit != out.aim_limit:
                limits.append((k, py.aim_limit, out.aim_limit))
            for i in range(SIGNATURE_LEN):
                worst["sig"] = max(worst.get("sig", 0.0), abs(py.sig[i] - out.sig[i]))
        self.assertGreater(n, 150)
        self.assertEqual(limits, [])
        tol = {"gaze_yaw": 1e-3, "gaze_pitch": 1e-3, "head_yaw": 0.02, "head_pitch": 0.02, "head_roll": 0.02, "sig": 0.05,
               "in_frame": 1e-9, "det_score": 1e-12}
        report = ", ".join(f"{k} {v:.2e}" for k, v in sorted(worst.items()))
        print(f"\nfront-end parity on {n} LBW frames, max |Python - C|: {report}")
        for name, v in worst.items():
            self.assertLessEqual(v, tol.get(name, 1e-4), name)

    def _frontend(self, cfg: DmsConfig):
        fe = ctypes.create_string_buffer(self.lib.dms_frontend_sizeof())
        self.lib.dms_frontend_init(fe, None, config_struct(self.lib, cfg), None)
        return fe

    def test_scene_luma_is_never_copied_from_the_context(self):
        """The whole-frame luma is set by the caller after the front end: a context holding 0 or 50 still gives NaN,
        with and without a face (a zeroed context must read "unknown", never "dark")."""
        lib = self.lib
        cfg = DmsConfig()
        cfg.front_end.focal_scale = 1.1614
        fe = self._frontend(cfg)
        lm = np.load(DATA / "lbw_frames_200.npz")["landmarks"][0].astype(np.float32)
        for value in (0.0, 50.0):
            ctx = Input()
            ctx.scene_luma = value
            ctx.phone_live = 1.0
            for landmarks in (lm.ctypes.data, None):
                out = Input()
                lib.dms_frontend_process(fe, ctypes.c_double(1.0), landmarks, 800, 800, ctypes.c_double(1.0), 0, None,
                                         ctypes.byref(ctx), ctypes.byref(out))
                self.assertTrue(math.isnan(out.scene_luma), (value, landmarks is not None))
                self.assertEqual(out.phone_live, 1.0)                 # the rest of the context is copied

    def test_pupils_and_placement_are_never_copied_from_the_context(self):
        """iris_x / iris_y / aim_place / aim_limit are the face's own: a context holding values gives NaN with no face
        (aim_limit -1: the placement measured, no face, as the Python front end), and a face's own values with one."""
        lib = self.lib
        cfg = DmsConfig()
        cfg.front_end.focal_scale = 1.1614
        fe = self._frontend(cfg)
        lm = np.load(DATA / "lbw_frames_200.npz")["landmarks"][0].astype(np.float32)
        ctx = Input()
        ctx.iris_x = ctx.iris_y = ctx.aim_place = ctx.aim_limit = 0.0
        out = Input()
        lib.dms_frontend_process(fe, ctypes.c_double(1.0), None, 800, 800, ctypes.c_double(1.0), 0, None, ctypes.byref(ctx),
                                 ctypes.byref(out))
        for name in ("iris_x", "iris_y", "aim_place"):
            self.assertTrue(math.isnan(getattr(out, name)), name)
        self.assertEqual(out.aim_limit, -1.0)
        self.assertEqual(out.aim_limit, extract(1.0, None, 800, 800).aim_limit)
        lib.dms_frontend_process(fe, ctypes.c_double(1.0), lm.ctypes.data, 800, 800, ctypes.c_double(1.0), 0, None,
                                 ctypes.byref(ctx), ctypes.byref(out))
        py = extract(1.0, lm.astype(np.float64), 800, 800)
        self.assertAlmostEqual(out.aim_place, py.aim_place, places=4)
        self.assertEqual(out.aim_limit, py.aim_limit)
        self.assertAlmostEqual(out.iris_x, py.iris_x, places=4)

    def test_a_zeroed_context_still_gives_face_lost(self):
        """A dms_input_t context built with memset(0), only the speed (60 km/h) and phone_live set, through the front
        end and the C core: the face in view 20 s, then gone 10 s at speed gives an audible FACE_LOST at 4 s - the
        zeroed scene_luma never reads as too dark to judge (with 0 it would: a steady face facing the road, lost in a
        picture below quality.blind_luma_lo with no cause, holds the absence)."""
        lib = self.lib
        lib.dms_core_sizeof.restype = ctypes.c_size_t
        lib.dms_core_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.dms_core_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        from test_c_core_parity import EVENT_TYPES, Output
        cfg = DmsConfig()
        cfg.front_end.focal_scale = 1.1614
        fe = self._frontend(cfg)
        core = ctypes.create_string_buffer(lib.dms_core_sizeof())
        self.assertEqual(lib.dms_core_init(core, config_struct(lib, cfg)), 0)
        z = np.load(DATA / "lbw_frames_200.npz")
        lms, gazes = z["landmarks"].astype(np.float32), z["gaze"].astype(np.float32)
        ctx = Input()                                                   # all zero, as memset
        ctx.speed_kmh, ctx.phone_live = 60.0, 1.0
        found = []
        for k in range(150):
            t = 0.2 * k
            face = k < 100
            lm, gz = lms[0], gazes[0]                                   # one steady frame: no turn, no cause
            inp, out = Input(), Output()
            lib.dms_frontend_process(fe, ctypes.c_double(t), lm.ctypes.data if face else None, 800, 800, ctypes.c_double(1.0),
                                     0, gz.ctypes.data if face else None, ctypes.byref(ctx), ctypes.byref(inp))
            self.assertTrue(math.isnan(inp.scene_luma))
            lib.dms_core_step(core, ctypes.byref(inp), ctypes.byref(out))
            for i in range(out.n_events):
                if EVENT_TYPES[out.events[i].type].value == "FACE_LOST":
                    found.append((out.events[i].t, out.events[i].audible))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][1], 1)
        self.assertAlmostEqual(found[0][0] - 20.0, 4.0, delta=0.25)


if __name__ == "__main__":
    unittest.main()
