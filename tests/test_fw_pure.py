"""Host tests of the firmware's camera image-quality statistics (image_quality.c) and KY-012 buzzer rhythms
(buzzer_pattern.c), loaded from ``firmware/host/build/libfw_pure.so`` with ctypes.

The library is (re)built on first use: the ``fw_pure`` CMake target when cmake is available
(the ESP-IDF tools' cmake is found automatically), otherwise plain ``cc``."""

from __future__ import annotations

import ctypes
import glob
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
FW_MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
SOURCES = ["image_quality.c", "buzzer_pattern.c"]


def _find_cmake() -> str | None:
    found = shutil.which("cmake")
    if found:
        return found
    candidates = sorted(glob.glob(str(Path.home() / ".espressif/tools/cmake/*/bin/cmake")))
    return candidates[-1] if candidates else None


def build_library() -> Path:
    lib = BUILD / "libfw_pure.so"
    deps = ([FW_MAIN / s for s in SOURCES] + [FW_MAIN / s.replace(".c", ".h") for s in SOURCES]
            + [FW_MAIN / "alerts.h", HOST / "CMakeLists.txt"])
    if lib.is_file() and lib.stat().st_mtime >= max(d.stat().st_mtime for d in deps):
        return lib
    BUILD.mkdir(parents=True, exist_ok=True)
    cmake = _find_cmake()
    if cmake:
        subprocess.run([cmake, "-S", str(HOST), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([cmake, "--build", str(BUILD), "--target", "fw_pure"], check=True, stdout=subprocess.DEVNULL)
    else:
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise unittest.SkipTest("no C compiler")
        subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", f"-I{FW_MAIN}",
                        *[str(FW_MAIN / s) for s in SOURCES], "-lm", "-o", str(lib)], check=True)
    return lib


F32 = ctypes.c_float
U32 = ctypes.c_uint32

# sound_t (alerts.h)
NONE, CHIME, WARNING, CRITICAL, SYSTEM, BOOT, TAG_ACK, TEST = range(8)
TICK = 10   # the alerts task's period, ms


class BuzzerPlayer(ctypes.Structure):
    _fields_ = [("sound", ctypes.c_int), ("loop", ctypes.c_int), ("step", U32), ("step_ms", U32), ("total_ms", U32),
                ("level", U32)]


class FwPure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_library()))
        lib.iq_luma_stats_rgb565.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_int, ctypes.c_int, ctypes.POINTER(F32), ctypes.POINTER(F32)]
        lib.iq_luma_stats_rgb565.restype = ctypes.c_int
        lib.buzzer_player_start.argtypes = [ctypes.POINTER(BuzzerPlayer), ctypes.c_int, ctypes.c_int]
        lib.buzzer_player_start.restype = None
        lib.buzzer_player_tick.argtypes = [ctypes.POINTER(BuzzerPlayer), U32]
        lib.buzzer_player_tick.restype = ctypes.c_int
        lib.buzzer_pattern_ms.argtypes = [ctypes.c_int]
        lib.buzzer_pattern_ms.restype = U32
        lib.buzzer_gpio_ok.argtypes = [ctypes.c_int]
        lib.buzzer_gpio_ok.restype = ctypes.c_int
        cls.lib = lib

    # --- KY-012 buzzer rhythms ----------------------------------------------------------------
    def play(self, sound: int, ms: int, loop: bool = False) -> tuple[np.ndarray, BuzzerPlayer]:
        """The buzzer level of every 10-ms tick of the alerts task."""
        p = BuzzerPlayer()
        self.lib.buzzer_player_start(ctypes.byref(p), sound, int(loop))
        return np.array([self.lib.buzzer_player_tick(ctypes.byref(p), TICK) for _ in range(ms // TICK)], bool), p

    @staticmethod
    def runs(levels: np.ndarray) -> list[tuple[bool, int]]:
        """(level, duration ms) runs."""
        out: list[tuple[bool, int]] = []
        for v in levels:
            if out and out[-1][0] == v:
                out[-1] = (v, out[-1][1] + TICK)
            else:
                out.append((bool(v), TICK))
        return out

    @staticmethod
    def onsets(levels: np.ndarray) -> int:
        return int(np.sum(levels[1:] & ~levels[:-1]) + (1 if len(levels) and levels[0] else 0))

    def test_one_shots_play_once_then_stop(self):
        expected = {CHIME: [(True, 150)], SYSTEM: [(True, 400)], TAG_ACK: [(True, 40), (False, 80), (True, 40)],
                    BOOT: [(True, 60), (False, 60), (True, 60), (False, 60), (True, 60)]}
        for sound, rhythm in expected.items():
            with self.subTest(sound=sound):
                total = self.lib.buzzer_pattern_ms(sound)
                self.assertEqual(total, sum(d for _, d in rhythm))
                levels, p = self.play(sound, total + 500)
                self.assertEqual(self.runs(levels), rhythm + [(False, 500)])
                self.assertEqual(p.sound, NONE)
        levels, p = self.play(NONE, 200)
        self.assertFalse(levels.any())

    def test_warning_is_a_double_beep_every_second(self):
        levels, p = self.play(WARNING, 10_000, loop=True)
        self.assertEqual(p.sound, WARNING)
        self.assertEqual(self.onsets(levels), 20)
        self.assertEqual(self.runs(levels)[:5], [(True, 150), (False, 100), (True, 150), (False, 600), (True, 150)])
        np.testing.assert_array_equal(levels[:100], levels[100:200])

    def test_critical_is_faster_than_warning_and_escalates(self):
        levels, p = self.play(CRITICAL, 12_000, loop=True)
        # each 2-s level beeps shorter and faster: 200/200, 150/100, 100/60, then 70/30 for good
        for t_s, (on, off) in zip((1, 3, 5, 7, 11), ((200, 200), (150, 100), (100, 60), (70, 30), (70, 30))):
            with self.subTest(t_s=t_s):
                seg = levels[t_s * 100:]
                start = int(np.argmax(seg[1:] & ~seg[:-1])) + 1          # the next beep onset
                self.assertEqual(self.runs(seg[start:])[:2], [(True, on), (False, off)])
        self.assertEqual(self.onsets(levels[:200]), 5)                   # 2.5 beeps per second ...
        self.assertEqual(int(np.sum(levels[1000:1200] & ~levels[999:1199])), 20)   # ... up to 10
        warning, _ = self.play(WARNING, 2_000, loop=True)
        self.assertGreater(self.onsets(levels[:200]), self.onsets(warning))   # tier 3 is more urgent than tier 2 from the start

    def test_wiring_test_covers_every_tier(self):
        total = self.lib.buzzer_pattern_ms(TEST)
        self.assertTrue(4000 <= total <= 5000, total)
        levels, p = self.play(TEST, total + 100)
        self.assertEqual(p.sound, NONE)
        self.assertEqual(self.onsets(levels), 1 + 4 + 2 + 10)
        self.assertFalse(levels[-10:].any())

    def test_buzzer_pins(self):
        allowed = {1, 2, 3, 4, 5, 6, 7, 8, 9, 44}           # XIAO header D0-D5, D7-D10
        for gpio in range(-1, 49):
            self.assertEqual(bool(self.lib.buzzer_gpio_ok(gpio)), gpio in allowed, gpio)

    # --- image quality ----------------------------------------------------------------------
    @staticmethod
    def rgb565_be(rgb: np.ndarray) -> np.ndarray:
        """uint8 HxWx3 -> big-endian RGB565 bytes HxWx2 (esp32-camera layout)."""
        r, g, b = (rgb[..., 0].astype(np.uint16), rgb[..., 1].astype(np.uint16), rgb[..., 2].astype(np.uint16))
        v = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
        return np.stack([(v >> 8).astype(np.uint8), (v & 0xFF).astype(np.uint8)], axis=-1)

    def stats(self, img: np.ndarray, box=None, step: int = 1):
        h, w = img.shape[:2]
        buf = np.ascontiguousarray(img)
        x0, y0, x1, y1 = box or (0, 0, w, h)
        mean, var = F32(), F32()
        n = self.lib.iq_luma_stats_rgb565(buf.ctypes.data, w, h, x0, y0, x1, y1, step, ctypes.byref(mean), ctypes.byref(var))
        return n, mean.value, var.value

    def test_flat_white_black_colour(self):
        white = self.rgb565_be(np.full((48, 64, 3), 255, np.uint8))
        n, mean, var = self.stats(white)
        self.assertEqual(n, 48 * 64)
        self.assertAlmostEqual(mean, (77 * 248 + 150 * 252 + 29 * 248) >> 8, places=4)  # 250: no low-bit replication
        self.assertEqual(var, 0.0)
        _, mean, var = self.stats(self.rgb565_be(np.zeros((48, 64, 3), np.uint8)))
        self.assertEqual((mean, var), (0.0, 0.0))
        # a known colour, with the byte order spelled out: 0x7E0 (pure green) is stored 0x07 0xE0
        green = np.zeros((10, 10, 2), np.uint8)
        green[..., 0], green[..., 1] = 0x07, 0xE0
        _, mean, _ = self.stats(green)
        self.assertAlmostEqual(mean, (150 * 252) >> 8, places=4)                           # 147
        swapped = green[..., ::-1].copy()                                                    # little-endian would read blue-ish
        _, mean_sw, _ = self.stats(swapped)
        self.assertNotAlmostEqual(mean_sw, mean, places=0)
        rgb = np.zeros((10, 10, 3), np.uint8)
        rgb[...] = (200, 100, 50)
        _, mean, _ = self.stats(self.rgb565_be(rgb))
        r, g, b = 200 & 0xF8, 100 & 0xFC, 50 & 0xF8
        self.assertAlmostEqual(mean, (77 * r + 150 * g + 29 * b) >> 8, places=4)

    def test_checkerboard_and_blur(self):
        yy, xx = np.mgrid[0:40, 0:40]
        board = ((xx + yy) % 2 * 255).astype(np.uint8)
        img = self.rgb565_be(np.repeat(board[..., None], 3, axis=2))
        n, mean, var = self.stats(img)
        self.assertAlmostEqual(mean, 250 / 2, delta=0.5)
        # every interior Laplacian is +-4 * 250 with mean 0 -> variance (4 * 250)^2
        self.assertAlmostEqual(var, 1000.0 ** 2, delta=1.0)
        # a smooth ramp is nearly flat for the Laplacian: far below the checkerboard
        ramp = np.repeat(np.tile(np.linspace(0, 255, 40).astype(np.uint8), (40, 1))[..., None], 3, axis=2)
        _, _, var_ramp = self.stats(self.rgb565_be(ramp))
        self.assertLess(var_ramp, 50.0)

    def test_box_clamp_and_step(self):
        rgb = np.zeros((30, 40, 3), np.uint8)
        rgb[:, 20:] = 255                                           # right half white
        img = self.rgb565_be(rgb)
        n, mean, _ = self.stats(img, (20, -5, 100, 100))            # clamped to the white half
        self.assertEqual(n, 20 * 30)
        self.assertAlmostEqual(mean, 250.0, places=4)
        n, mean, _ = self.stats(img, (0, 0, 40, 30), step=2)
        self.assertEqual(n, 20 * 15)
        self.assertAlmostEqual(mean, 125.0, places=4)
        self.assertEqual(self.stats(img, (50, 0, 60, 10))[0], 0)   # outside the frame
        self.assertEqual(self.stats(img, (10, 10, 10, 20))[0], 0)  # empty box


if __name__ == "__main__":
    unittest.main()
