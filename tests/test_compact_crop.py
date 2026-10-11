"""The firmware's compact-model crop / eye rectangles / projection (main/glue/mp_compact.c) must match
the Python reference dms/compact_pipeline.py that the training and evaluation tools use."""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from dms import compact_pipeline as cp  # noqa: E402
from test_c_parity import BUILD, HOST, _find_cmake  # noqa: E402

GLUE = ROOT / "firmware/xiao_esp32s3_sense/main/glue"


def build_mp_glue() -> Path:
    """Build (if missing or stale) and return libmp_glue.so (firmware/host target mp_glue), so this test does not
    depend on another test having built it first."""

    lib = BUILD / "libmp_glue.so"
    deps = [GLUE / "mp_glue.c", GLUE / "mp_compact.c", *GLUE.glob("*.h"), HOST / "CMakeLists.txt"]
    if lib.is_file() and lib.stat().st_mtime >= max(d.stat().st_mtime for d in deps):
        return lib
    BUILD.mkdir(parents=True, exist_ok=True)
    cmake = _find_cmake()
    if cmake:
        subprocess.run([cmake, "-S", str(HOST), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([cmake, "--build", str(BUILD), "--target", "mp_glue"], check=True, stdout=subprocess.DEVNULL)
    else:
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise unittest.SkipTest("no C compiler")
        subprocess.run([cc, "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fPIC", "-shared", f"-I{GLUE}",
                        str(GLUE / "mp_glue.c"), str(GLUE / "mp_compact.c"), "-lm", "-o", str(lib)], check=True)
    return lib


class Image(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("width", ctypes.c_int), ("height", ctypes.c_int), ("format", ctypes.c_int)]


class CRect(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_float), ("cy", ctypes.c_float), ("w", ctypes.c_float), ("h", ctypes.c_float),
                ("rotation", ctypes.c_float), ("flip", ctypes.c_int)]


def f32(x: float) -> float:
    return float(np.float32(x))


class CompactCropParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_mp_glue()))
        lib.mp_crop_compact.argtypes = [ctypes.POINTER(Image), ctypes.POINTER(CRect), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.mp_crop_compact_rows.argtypes = [ctypes.POINTER(Image), ctypes.POINTER(CRect), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                             ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.mp_eye_rects.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(CRect * 2)]
        lib.mp_project_points.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(CRect), ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        cls.lib = lib
        rng = np.random.default_rng(0)
        # a smooth random VGA frame (RGB565 big-endian bytes, as esp32-camera delivers)
        base = rng.integers(0, 256, (60, 80, 3)).astype(np.float64)
        import cv2

        rgb = cv2.resize(base, (640, 480), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)
        rgb = (rgb.astype(np.int32) + rng.integers(-12, 13, rgb.shape)).clip(0, 255).astype(np.uint8)
        v = ((rgb[..., 0].astype(np.uint16) & 0xF8) << 8) | ((rgb[..., 1].astype(np.uint16) & 0xFC) << 3) | (rgb[..., 2].astype(np.uint16) >> 3)
        cls.frame565 = np.ascontiguousarray(np.stack([(v >> 8).astype(np.uint8), (v & 0xFF).astype(np.uint8)], axis=-1))
        cls.frame_rgb = cp.rgb565_be_to_rgb(cls.frame565)
        cls.rng = rng

    def c_crop(self, r: cp.Rect, out_w: int, out_h: int, s2d: int) -> np.ndarray:
        img = Image(self.frame565.ctypes.data, 640, 480, 0)
        cr = CRect(r.cx, r.cy, r.w, r.h, r.rotation, int(r.flip))
        out = np.zeros((out_h // s2d) * (out_w // s2d) * s2d * s2d * 3, np.int8)
        rc = self.lib.mp_crop_compact(ctypes.byref(img), ctypes.byref(cr), out_w, out_h, s2d, out.ctypes.data)
        self.assertEqual(rc, 0)
        return out.reshape(1, out_h // s2d, out_w // s2d, s2d * s2d * 3)

    def test_crops_match(self):
        worst, mismatched, total = 0, 0, 0
        for k in range(40):
            side = float(self.rng.uniform(90, 380))
            out_w, out_h, s2d = (128, 128, 4) if k % 2 == 0 else (64, 32, 2)
            h = side if out_w == out_h else side / 2
            r = cp.Rect(f32(self.rng.uniform(-50, 690)), f32(self.rng.uniform(-50, 530)), f32(side), f32(h),
                        f32(self.rng.uniform(-0.6, 0.6)), bool(k % 3 == 0))
            ref = cp.space_to_depth_int8(cp.crop(self.frame_rgb, r, out_w, out_h), s2d)
            got = self.c_crop(r, out_w, out_h, s2d)
            d = np.abs(ref.astype(np.int32) - got.astype(np.int32))
            worst = max(worst, int(d.max()))
            mismatched += int((d > 0).sum())
            total += d.size
        print(f"\ncompact crop: max |C - Python| {worst} LSB, {mismatched} / {total} values differ")
        self.assertLessEqual(worst, 1)
        self.assertLess(mismatched / total, 1e-3)

    def test_row_ranges_make_the_whole_crop(self):
        """mp_crop_compact_rows: two row ranges (the firmware splits the face / detector crop between its two cores) give
        the whole crop byte for byte, at any split on the space-to-depth grid, also at the frame's edges."""
        img = Image(self.frame565.ctypes.data, 640, 480, 0)
        ws = (ctypes.c_uint8 * (5 * 256 * 4))()   # mp_crop_ws_t: 2 x 256 floats + 3 x 256 ints
        for k in range(30):
            side = float(self.rng.uniform(60, 700))
            out_w, out_h, s2d = ((96, 96, 2), (128, 128, 4), (64, 32, 2))[k % 3]
            r = CRect(f32(self.rng.uniform(-150, 790)), f32(self.rng.uniform(-150, 630)), f32(side),
                      f32(side if out_w == out_h else side / 2), f32(self.rng.uniform(-3.1, 3.1)), int(k % 2))
            n = (out_h // s2d) * (out_w // s2d) * s2d * s2d * 3
            whole = np.zeros(n, np.int8)
            self.assertEqual(self.lib.mp_crop_compact(ctypes.byref(img), ctypes.byref(r), out_w, out_h, s2d, whole.ctypes.data), 0)
            split = int(self.rng.integers(0, out_h // s2d + 1)) * s2d
            parts = np.full(n, 77, np.int8)
            for v0, v1 in ((split, out_h), (0, split)):
                self.assertEqual(self.lib.mp_crop_compact_rows(ctypes.byref(img), ctypes.byref(r), out_w, out_h, s2d, parts.ctypes.data,
                                                               ws, v0, v1), 0)
            self.assertTrue(np.array_equal(whole, parts), (k, split))
        self.assertEqual(self.lib.mp_crop_compact_rows(ctypes.byref(img), ctypes.byref(r), 96, 96, 2, whole.ctypes.data, ws, 10, 97), -1)

    def test_eye_rects_and_projection(self):
        lm = np.zeros((478, 3), np.float32)
        lm[:, :2] = self.rng.uniform(0.3, 0.7, (478, 2))
        lm[33, :2], lm[133, :2], lm[362, :2], lm[263, :2] = (0.40, 0.45), (0.46, 0.46), (0.54, 0.455), (0.61, 0.44)
        rects = (CRect * 2)()
        self.lib.mp_eye_rects(lm.ctypes.data, 640, 480, ctypes.byref(rects))
        ref = cp.eye_rects(lm.astype(np.float64), 640, 480)
        for c, p in zip(rects, ref):
            for name in ("cx", "cy", "w", "h", "rotation"):
                self.assertAlmostEqual(getattr(c, name), getattr(p, name), places=3)
            self.assertEqual(bool(c.flip), p.flip)
            pts = self.rng.uniform(0, 64, (21, 2)).astype(np.float32)
            out = np.zeros((21, 2), np.float32)
            self.lib.mp_project_points(pts.ctypes.data, 21, 2, ctypes.byref(c), 64, 32, 640, 480, out.ctypes.data, 2)
            want = cp.project_points(pts.astype(np.float64), cp.Rect(c.cx, c.cy, c.w, c.h, c.rotation, bool(c.flip)), 64, 32, 640, 480)
            self.assertLess(float(np.abs(out - want).max() * 640), 1e-3)


if __name__ == "__main__":
    unittest.main()
