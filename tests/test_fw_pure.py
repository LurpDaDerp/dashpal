"""Host tests of the firmware's pure-C peripheral helpers (firmware/xiao_esp32s3_sense/main):
the NMEA parser (nmea.c), the IMU math (imu_math.c) and the image-quality statistics
(image_quality.c), loaded from ``firmware/host/build/libfw_pure.so`` with ctypes.

The library is (re)built on first use: the ``fw_pure`` CMake target when cmake is available
(the ESP-IDF tools' cmake is found automatically), otherwise plain ``cc``."""

from __future__ import annotations

import calendar
import ctypes
import glob
import math
import shutil
import subprocess
import unittest
from functools import reduce
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
FW_MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
SOURCES = ["nmea.c", "imu_math.c", "image_quality.c"]


def _find_cmake() -> str | None:
    found = shutil.which("cmake")
    if found:
        return found
    candidates = sorted(glob.glob(str(Path.home() / ".espressif/tools/cmake/*/bin/cmake")))
    return candidates[-1] if candidates else None


def build_library() -> Path:
    lib = BUILD / "libfw_pure.so"
    deps = [FW_MAIN / s for s in SOURCES] + [FW_MAIN / s.replace(".c", ".h") for s in SOURCES]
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


# --- ctypes mirrors (keep in sync with nmea.h / imu_math.h) ---------------------------------
I32, F32, F64 = ctypes.c_int32, ctypes.c_float, ctypes.c_double


class Utc(ctypes.Structure):
    _fields_ = [("has_date", I32), ("has_time", I32), ("year", I32), ("month", I32), ("day", I32),
                ("hour", I32), ("minute", I32), ("second", I32), ("millisecond", I32)]


class Fix(ctypes.Structure):
    _fields_ = [("valid", I32), ("speed_kmh", F32), ("course_deg", F32), ("has_course", I32), ("utc", Utc),
                ("sats", I32), ("hdop", F32), ("fix_quality", I32), ("lat_deg", F64), ("lon_deg", F64),
                ("has_position", I32), ("last_update_s", F64), ("last_valid_s", F64), ("last_sentence_s", F64),
                ("last_speed_s", F64), ("last_course_s", F64), ("last_time_s", F64), ("n_ok", ctypes.c_uint32), ("n_bad", ctypes.c_uint32)]


class Parser(ctypes.Structure):
    _fields_ = [("line", ctypes.c_char * 101), ("len", I32), ("fix", Fix)]


class ImuParams(ctypes.Structure):
    _fields_ = [(n, F32) for n in ("gravity_tau_s", "yaw_tau_s", "still_time_s", "still_accel_tol_g", "still_gyro_range_dps",
                                   "still_gyro_dev_dps", "bias_tau_s", "motion_accel_g", "motion_gyro_dps", "motion_hold_s")]


class Imu(ctypes.Structure):
    _fields_ = [("p", ImuParams), ("initialized", I32), ("gravity", F32 * 3), ("up", F32 * 3), ("bias", F32 * 3),
                ("bias_valid", I32), ("still_s", F32), ("win_min", F32 * 3), ("win_max", F32 * 3), ("win_sum", F32 * 3),
                ("win_n", I32), ("yaw_rate_raw_dps", F32), ("yaw_rate_dps", F32), ("moving", I32), ("since_motion_s", F32),
                ("speed_hint_kmh", F32)]


def nmea(body: str) -> str:
    """Wrap a sentence body with '$' and its checksum."""
    return "$%s*%02X" % (body, reduce(lambda a, c: a ^ ord(c), body, 0))


class FwPure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_library()))
        lib.nmea_init.argtypes = [ctypes.POINTER(Parser)]
        lib.nmea_feed.argtypes = [ctypes.POINTER(Parser), ctypes.c_char_p, ctypes.c_size_t, F64]
        lib.nmea_feed.restype = ctypes.c_int
        lib.nmea_parse_sentence.argtypes = [ctypes.POINTER(Fix), ctypes.c_char_p, F64]
        lib.nmea_parse_sentence.restype = ctypes.c_int
        lib.nmea_local_minutes.argtypes = [ctypes.POINTER(Utc), ctypes.c_int]
        lib.nmea_local_minutes.restype = ctypes.c_int
        lib.nmea_unix_seconds.argtypes = [ctypes.POINTER(Utc)]
        lib.nmea_unix_seconds.restype = ctypes.c_int64
        lib.imu_math_init.argtypes = [ctypes.POINTER(Imu), ctypes.POINTER(ImuParams)]
        lib.imu_math_update.argtypes = [ctypes.POINTER(Imu), F32 * 3, F32 * 3, F32]
        lib.imu_math_set_speed_hint.argtypes = [ctypes.POINTER(Imu), F32]
        lib.iq_luma_stats_rgb565.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_int, ctypes.c_int, ctypes.POINTER(F32), ctypes.POINTER(F32)]
        lib.iq_luma_stats_rgb565.restype = ctypes.c_int
        cls.lib = lib

    # --- NMEA -------------------------------------------------------------------------------
    def parser(self) -> Parser:
        p = Parser()
        self.lib.nmea_init(ctypes.byref(p))
        return p

    def feed(self, p: Parser, text: str, t: float = 1.0) -> int:
        b = text.encode()
        return self.lib.nmea_feed(ctypes.byref(p), b, len(b), t)

    def test_rmc_classic(self):
        p = self.parser()
        n = self.feed(p, "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A\r\n", 5.0)
        f = p.fix
        self.assertEqual(n, 1)
        self.assertEqual(f.valid, 1)
        self.assertAlmostEqual(f.speed_kmh, 22.4 * 1.852, places=3)
        self.assertEqual(f.has_course, 1)
        self.assertAlmostEqual(f.course_deg, 84.4, places=4)
        self.assertEqual((f.utc.year, f.utc.month, f.utc.day, f.utc.hour, f.utc.minute, f.utc.second), (1994, 3, 23, 12, 35, 19))
        self.assertAlmostEqual(f.lat_deg, 48 + 7.038 / 60, places=9)
        self.assertAlmostEqual(f.lon_deg, 11 + 31.0 / 60, places=9)
        self.assertEqual(f.last_valid_s, 5.0)
        self.assertEqual(f.last_time_s, 5.0)
        self.assertEqual(self.lib.nmea_unix_seconds(ctypes.byref(f.utc)), calendar.timegm((1994, 3, 23, 12, 35, 19)))

    def test_ublox_samples_gga_vtg(self):
        p = self.parser()
        stream = ("$GPRMC,083559.00,A,4717.11437,N,00833.91522,E,0.004,77.52,091202,,,A*57\r\n"
                  "$GPGGA,092725.00,4717.11399,N,00833.91590,E,1,08,1.01,499.6,M,48.0,M,,*5B\r\n"
                  "$GPVTG,77.52,T,,M,0.004,N,0.008,K,A*06\r\n")
        self.assertEqual(self.feed(p, stream), 3)
        f = p.fix
        self.assertEqual((f.fix_quality, f.sats), (1, 8))
        self.assertAlmostEqual(f.hdop, 1.01, places=5)
        self.assertAlmostEqual(f.speed_kmh, 0.008, places=6)    # VTG km/h field, not knots * 1.852
        self.assertAlmostEqual(f.course_deg, 77.52, places=4)
        self.assertEqual((f.utc.hour, f.utc.minute, f.utc.second, f.utc.millisecond), (9, 27, 25, 0))
        self.assertEqual((f.utc.year, f.utc.month, f.utc.day), (2002, 12, 9))

    def test_vtg_kmh_and_old_format(self):
        p = self.parser()
        self.feed(p, nmea("GNRMC,101010.00,A,4807.038,N,01131.000,E,1.0,10.0,010125,,,A") + "\r\n")
        self.feed(p, "$GPVTG,054.7,T,034.4,M,005.5,N,010.2,K*48\r\n")
        self.assertAlmostEqual(p.fix.speed_kmh, 10.2, places=4)
        self.assertAlmostEqual(p.fix.course_deg, 54.7, places=4)
        self.feed(p, nmea("GPVTG,100.0,90.0,20.0,37.0") + "\r\n")   # NMEA 2.0 without unit letters
        self.assertAlmostEqual(p.fix.speed_kmh, 37.0, places=4)
        self.assertAlmostEqual(p.fix.course_deg, 100.0, places=4)
        self.feed(p, nmea("GNVTG,,T,,M,,N,,K,N") + "\r\n")            # mode N: no fix
        self.assertEqual(p.fix.valid, 0)
        self.assertEqual(p.fix.speed_kmh, -1.0)

    def test_no_fix_rmc(self):
        p = self.parser()
        self.feed(p, nmea("GNRMC,120000.00,A,4807.038,N,01131.000,E,30.0,90.0,010125,,,A") + "\r\n")
        self.assertEqual(p.fix.valid, 1)
        self.assertEqual(self.feed(p, "$GPRMC,,V,,,,,,,,,,N*53\r\n", 2.0), 1)
        self.assertEqual(p.fix.valid, 0)
        self.assertEqual(p.fix.speed_kmh, -1.0)
        self.assertEqual(p.fix.has_course, 0)
        self.assertEqual(p.fix.last_sentence_s, 2.0)
        self.assertEqual(p.fix.last_valid_s, 1.0)
        # status A but mode indicator N = no fix too
        self.feed(p, nmea("GNRMC,120001.00,A,4807.038,N,01131.000,E,30.0,90.0,010125,,,N") + "\r\n")
        self.assertEqual(p.fix.valid, 0)
        # GGA quality 0
        p2 = self.parser()
        self.feed(p2, nmea("GPGGA,120000.00,,,,,0,00,99.99,,,,,,") + "\r\n")
        self.assertEqual((p2.fix.valid, p2.fix.fix_quality, p2.fix.sats), (0, 0, 0))

    def test_bad_checksum_and_noise(self):
        p = self.parser()
        good = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A"
        bad = good.replace("022.4", "023.4")
        self.assertEqual(self.feed(p, bad + "\r\n"), 0)
        self.assertEqual(p.fix.valid, 0)
        self.assertEqual(p.fix.n_bad, 1)
        self.assertEqual(self.lib.nmea_parse_sentence(ctypes.byref(p.fix), bad.encode(), 1.0), -1)
        self.assertEqual(self.lib.nmea_parse_sentence(ctypes.byref(p.fix), good[:-3].encode(), 1.0), -2)  # no checksum
        # binary junk, a truncated sentence restarted by '$', and a sentence split over many reads
        junk = b"\xb5\x62\x01\x07\x00\xff"
        self.lib.nmea_feed(ctypes.byref(p), junk, len(junk), 1.0)
        self.feed(p, "$GPGGA,1235")
        n = 0
        for ch in good + "\r\n":
            n += self.feed(p, ch)
        self.assertEqual(n, 1)
        self.assertEqual(p.fix.valid, 1)
        self.assertAlmostEqual(p.fix.speed_kmh, 22.4 * 1.852, places=3)
        # other checksum-valid sentence types count as NMEA traffic but change nothing
        self.assertEqual(self.feed(p, "$GPGSA,A,3,04,05,,09,12,,,24,,,,,2.5,1.3,2.1*39\r\n", 9.0), 1)
        self.assertEqual(p.fix.last_sentence_s, 9.0)

    def test_local_time_and_midnight(self):
        u = Utc(has_date=1, has_time=1, year=2025, month=12, day=31, hour=23, minute=30, second=5)
        self.assertEqual(self.lib.nmea_local_minutes(ctypes.byref(u), 60), 30)          # UTC+1 past midnight
        self.assertEqual(self.lib.nmea_local_minutes(ctypes.byref(u), 0), 23 * 60 + 30)
        u.hour, u.minute = 0, 15
        self.assertEqual(self.lib.nmea_local_minutes(ctypes.byref(u), -300), 19 * 60 + 15)  # UTC-5 the evening before
        self.assertEqual(self.lib.nmea_local_minutes(ctypes.byref(u), 330), 5 * 60 + 45)
        u.has_time = 0
        self.assertEqual(self.lib.nmea_local_minutes(ctypes.byref(u), 0), -1)
        for date in [(1970, 1, 1, 0, 0, 0), (2000, 2, 29, 12, 0, 0), (2024, 12, 31, 23, 59, 59), (2038, 1, 19, 3, 14, 8)]:
            v = Utc(1, 1, *date)
            self.assertEqual(self.lib.nmea_unix_seconds(ctypes.byref(v)), calendar.timegm(date + (0, 0, 0)))
        v = Utc(0, 1, 2025, 1, 1, 0, 0, 0)
        self.assertEqual(self.lib.nmea_unix_seconds(ctypes.byref(v)), -1)
        # GGA across midnight invalidates the (now stale) RMC date until the next RMC
        p = self.parser()
        self.feed(p, nmea("GNRMC,235959.00,A,4807.038,N,01131.000,E,1.0,10.0,311225,,,A") + "\r\n")
        self.assertEqual(p.fix.utc.has_date, 1)
        self.feed(p, nmea("GNGGA,000000.00,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,") + "\r\n")
        self.assertEqual((p.fix.utc.has_date, p.fix.utc.hour), (0, 0))

    # --- IMU --------------------------------------------------------------------------------
    def imu(self) -> Imu:
        m = Imu()
        self.lib.imu_math_init(ctypes.byref(m), None)
        return m

    def step(self, m: Imu, a, w, dt: float = 0.01) -> None:
        self.lib.imu_math_update(ctypes.byref(m), (F32 * 3)(*a), (F32 * 3)(*w), dt)

    @staticmethod
    def rotation(rng: np.random.Generator) -> np.ndarray:
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    def drive(self, m: Imu, R: np.ndarray, bias: np.ndarray, rng, seconds: float, yaw_dps: float, speed_ms: float = 0.0) -> None:
        """Vehicle world frame: z up.  A yaw rate about +z (CCW from above) is a LEFT turn; the
        sensor sees R @ world vectors plus its gyro bias and noise."""
        for _ in range(int(seconds / 0.01)):
            lat = math.radians(yaw_dps) * speed_ms / 9.81          # centripetal acceleration, g
            a_world = np.array([0.0, lat, 1.0])                    # +1 g up (specific force at rest)
            w_world = np.array([0.0, 0.0, yaw_dps])
            a = R @ a_world + rng.normal(0, 0.01, 3)
            w = R @ w_world + bias + rng.normal(0, 0.05, 3)
            self.step(m, a, w)

    def test_yaw_sign_arbitrary_mount(self):
        for seed in range(6):
            rng = np.random.default_rng(seed)
            R = self.rotation(rng)
            bias = rng.normal(0, 0.8, 3)
            m = self.imu()
            self.drive(m, R, bias, rng, 5.0, 0.0)                  # parked: learns the bias
            self.assertEqual(m.bias_valid, 1)
            self.assertLess(abs(m.yaw_rate_dps), 0.3)
            self.drive(m, R, bias, rng, 3.0, 12.0, speed_ms=10.0)  # left turn
            self.assertGreater(m.yaw_rate_dps, 11.0, f"seed {seed}")
            self.assertLess(m.yaw_rate_dps, 12.6, f"seed {seed}")
            self.assertEqual(m.moving, 1)
            self.drive(m, R, bias, rng, 3.0, -8.0, speed_ms=10.0)  # right turn
            self.assertLess(m.yaw_rate_dps, -7.2, f"seed {seed}")
            self.assertGreater(m.yaw_rate_dps, -8.6, f"seed {seed}")
            # the learned bias survived the curves (steady yaw rate is never taken as bias)
            np.testing.assert_allclose(np.array(m.bias), bias, atol=0.1)

    def test_gravity_convergence(self):
        m = self.imu()
        self.step(m, (0.6, 0.0, 0.8), (0, 0, 0))                    # first sample tilted (a bump)
        for _ in range(200):                                        # 2 s = one time constant
            self.step(m, (0.0, 0.0, 1.0), (0, 0, 0))
        g = np.array(m.gravity)
        self.assertAlmostEqual(g[0], 0.6 * math.exp(-1.0), delta=0.01)
        for _ in range(1000):                                       # 10 s more
            self.step(m, (0.0, 0.0, 1.0), (0, 0, 0))
        np.testing.assert_allclose(np.array(m.up), [0, 0, 1], atol=2e-3)

    def test_bias_estimation(self):
        rng = np.random.default_rng(7)
        bias = np.array([0.8, -0.5, 0.3])
        m = self.imu()
        for i in range(150):                                        # 1.5 s: not yet 2 s still
            self.step(m, (0, 0, 1) + rng.normal(0, 0.005, 3), bias + rng.normal(0, 0.05, 3))
        self.assertEqual(m.bias_valid, 0)
        for i in range(150):
            self.step(m, (0, 0, 1) + rng.normal(0, 0.005, 3), bias + rng.normal(0, 0.05, 3))
        self.assertEqual(m.bias_valid, 1)
        np.testing.assert_allclose(np.array(m.bias), bias, atol=0.05)
        self.assertLess(abs(m.yaw_rate_dps), 0.1)
        self.assertEqual(m.moving, 0)
        # a slow drift is tracked while still (tau 10 s)
        for i in range(3000):
            self.step(m, (0, 0, 1), bias + (0, 0, 0.5))
        self.assertAlmostEqual(m.bias[2], 0.8, delta=0.05)
        # with a GPS speed the bias is frozen even if the sensor looks still
        self.lib.imu_math_set_speed_hint(ctypes.byref(m), 50.0)
        for i in range(1000):
            self.step(m, (0, 0, 1), bias + (0, 0, 1.5))
        self.assertAlmostEqual(m.bias[2], 0.8, delta=0.05)
        self.assertAlmostEqual(m.yaw_rate_dps, 1.5 - 0.5, delta=0.1)

    def test_motion_detector(self):
        m = self.imu()
        for _ in range(300):
            self.step(m, (0, 0, 1), (0, 0, 0))
        self.assertEqual(m.moving, 0)
        self.step(m, (0.3, 0.0, 1.0), (0, 0, 0))                    # a bump
        self.assertEqual(m.moving, 1)
        for _ in range(100):
            self.step(m, (0, 0, 1), (0, 0, 0))
        self.assertEqual(m.moving, 1)                               # held for 2 s
        for _ in range(150):
            self.step(m, (0, 0, 1), (0, 0, 0))
        self.assertEqual(m.moving, 0)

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
