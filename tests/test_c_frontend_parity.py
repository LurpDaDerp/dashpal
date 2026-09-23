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
                if name in ("t", "face", "speed_kmh", "yaw_rate_dps", "local_min", "brightness", "sharpness", "gaze_age"):
                    continue
                a, b = getattr(py, name), getattr(out, name)
                if math.isnan(a) and math.isnan(b):
                    continue
                worst[name] = max(worst.get(name, 0.0), abs(a - b))
            for i in range(SIGNATURE_LEN):
                worst["sig"] = max(worst.get("sig", 0.0), abs(py.sig[i] - out.sig[i]))
        self.assertGreater(n, 150)
        tol = {"gaze_yaw": 1e-3, "gaze_pitch": 1e-3, "head_yaw": 0.02, "head_pitch": 0.02, "head_roll": 0.02, "sig": 0.05,
               "in_frame": 1e-9, "det_score": 1e-12}
        report = ", ".join(f"{k} {v:.2e}" for k, v in sorted(worst.items()))
        print(f"\nfront-end parity on {n} LBW frames, max |Python - C|: {report}")
        for name, v in worst.items():
            self.assertLessEqual(v, tol.get(name, 1e-4), name)


if __name__ == "__main__":
    unittest.main()
