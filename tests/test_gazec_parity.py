"""Parity of the compact C gaze network (firmware/components/dms_core/src/gazec.c) with the
PyTorch checkpoint it was exported from: tools/gen_gaze_compact.py writes the blob and, next to
it, the PyTorch outputs on 200 real LBW landmark sets (``gazec_weights.parity.npz``)."""

from __future__ import annotations

import ctypes
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_c_parity import angular_deg, build_library  # noqa: E402

BLOB = ROOT / "firmware/xiao_esp32s3_sense/models/gazec_weights.bin"
FIXTURE = BLOB.with_suffix(".parity.npz")


class GazecParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BLOB.is_file() or not FIXTURE.is_file():
            raise unittest.SkipTest("no compact gaze blob / parity fixture (tools/gen_gaze_compact.py)")
        lib = ctypes.CDLL(str(build_library()))
        lib.gazec_workspace_bytes.restype = ctypes.c_size_t
        lib.gazec_workspace_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.gazec_sizeof.restype = ctypes.c_size_t
        lib.gazec_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        lib.gazec_run.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_float)] * 5
        lib.gazec_mac_count.restype = ctypes.c_uint32
        lib.gazec_mac_count.argtypes = [ctypes.c_void_p]
        cls.lib = lib
        cls.blob = ctypes.create_string_buffer(BLOB.read_bytes())
        n = len(cls.blob.raw)
        ws = lib.gazec_workspace_bytes(cls.blob, n)
        assert ws > 0
        cls.ws = ctypes.create_string_buffer(ws)
        cls.net = ctypes.create_string_buffer(lib.gazec_sizeof())
        rc = lib.gazec_init(cls.net, cls.blob, n, cls.ws, ws)
        assert rc == 0, rc
        with np.load(FIXTURE) as z:
            cls.fx = {k: z[k] for k in z.files}

    def run_c(self, i: int, validity: bool = True):
        f = self.fx
        fp = ctypes.POINTER(ctypes.c_float)
        cloud = np.ascontiguousarray(f["cloud"][i], dtype=np.float32)
        ctx = np.ascontiguousarray(f["context"][i], dtype=np.float32)
        val = np.ascontiguousarray(f["validity"][i], dtype=np.float32)
        gaze = np.zeros(3, np.float32)
        rot = np.zeros(9, np.float32)
        rc = self.lib.gazec_run(self.net, cloud.ctypes.data_as(fp), ctx.ctypes.data_as(fp), val.ctypes.data_as(fp) if validity else None,
                                gaze.ctypes.data_as(fp), rot.ctypes.data_as(fp))
        self.assertEqual(rc, 0)
        return gaze.astype(np.float64), rot.reshape(3, 3).astype(np.float64)

    def test_gaze_matches_pytorch(self):
        n = len(self.fx["gaze"])
        out = np.array([self.run_c(i)[0] for i in range(n)])
        err = angular_deg(out, self.fx["gaze"])
        print(f"\ngazec vs PyTorch over {n} LBW frames: max {err.max():.5f} deg, mean {err.mean():.6f} deg")
        self.assertLess(float(err.max()), 0.01)

    def test_rotation_matches_pytorch(self):
        rots = np.array([self.run_c(i)[1] for i in range(len(self.fx["rotation"]))])
        self.assertLess(float(np.abs(rots - self.fx["rotation"]).max()), 1e-4)

    def test_timing_host(self):
        t0 = time.perf_counter()
        for i in range(50):
            self.run_c(i % len(self.fx["gaze"]))
        ms = (time.perf_counter() - t0) / 50 * 1e3
        print(f"\ngazec host: {ms:.2f} ms per pass, {self.lib.gazec_mac_count(self.net) / 1e6:.2f} M MACs")


if __name__ == "__main__":
    unittest.main()
