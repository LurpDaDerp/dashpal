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
SOURCES = ["image_quality.c", "buzzer_pattern.c", "alert_sounds.c", "bhv_preproc.c", "bhv_preproc_fast.c", "bhv_rule.c"]
CORE_INCLUDE = ROOT / "firmware/components/dms_core/include"


def _find_cmake() -> str | None:
    found = shutil.which("cmake")
    if found:
        return found
    candidates = sorted(glob.glob(str(Path.home() / ".espressif/tools/cmake/*/bin/cmake")))
    return candidates[-1] if candidates else None


def build_library() -> Path:
    lib = BUILD / "libfw_pure.so"
    deps = ([FW_MAIN / s for s in SOURCES] + [FW_MAIN / s.replace(".c", ".h") for s in SOURCES]
            + [FW_MAIN / "alerts.h", HOST / "CMakeLists.txt", CORE_INCLUDE / "dms_core.h", CORE_INCLUDE / "dms_config_gen.h"])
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
        subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", f"-I{FW_MAIN}", f"-I{CORE_INCLUDE}",
                        *[str(FW_MAIN / s) for s in SOURCES], "-lm", "-o", str(lib)], check=True)
    return lib


F32 = ctypes.c_float
U32 = ctypes.c_uint32

# sound_t (alerts.h)
(NONE, CHIME, WARNING, CRITICAL, SYSTEM, BOOT, TAG_ACK, TEST, DISTRACTION, DROWSY, DROWSY_CRITICAL, NO_FACE, UNSAFE,
 DISTRACTION_ONCE, DROWSY_ONCE, NO_FACE_ONCE, UNSAFE_ONCE, READY, TEST_TYPES) = range(19)
# alert_category_t (alert_sounds.h)
CAT_NONE, CAT_DISTRACTION, CAT_DROWSY, CAT_NO_FACE, CAT_UNSAFE, CAT_SYSTEM = range(6)


def event_types() -> dict[str, int]:
    """dms_event_type_t from the generated header: name -> value."""
    text = (CORE_INCLUDE / "dms_config_gen.h").read_text()
    end = text.index("} dms_event_type_t;")
    body = text[text.rindex("typedef enum {", 0, end):end]
    names = [line.strip().rstrip(",") for line in body.splitlines() if line.strip().startswith("DMS_EV_")]
    return {n[len("DMS_EV_"):]: i for i, n in enumerate(names)}


def event_tiers() -> list[int]:
    """DMS_EVENT_TIER from the generated source."""
    text = (ROOT / "firmware/components/dms_core/src/dms_config_gen.c").read_text()
    body = text[text.index("DMS_EVENT_TIER[DMS_EVENT_COUNT] = {"):]
    body = body[body.index("{") + 1:body.index("}")]
    return [int(x) for x in body.split(",") if x.strip()]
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
        lib.alerts_sound_is_continuous.argtypes = [ctypes.c_int]
        lib.alerts_sound_is_continuous.restype = ctypes.c_bool
        lib.alerts_sound_is_critical.argtypes = [ctypes.c_int]
        lib.alerts_sound_is_critical.restype = ctypes.c_bool
        lib.alert_category_of.argtypes = [ctypes.c_int]
        lib.alert_category_of.restype = ctypes.c_int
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

    # --- typed alert sounds (device.alert_sounds = 1) ---------------------------------------------
    def test_typed_continuous_rhythms(self):
        expected = {
            DISTRACTION: [(True, 100), (False, 100), (True, 100), (False, 1500)],
            DROWSY: [(True, 70), (False, 60)] * 3 + [(True, 70), (False, 500)],
            NO_FACE: [(True, 450), (False, 350)],
            UNSAFE: [(True, 100), (False, 100)] * 2 + [(True, 100), (False, 1500)],
        }
        for sound, period in expected.items():
            with self.subTest(sound=sound):
                total = sum(d for _, d in period)
                self.assertEqual(self.lib.buzzer_pattern_ms(sound), total)
                levels, p = self.play(sound, 3 * total, loop=True)
                self.assertEqual(p.sound, sound)
                self.assertEqual(self.runs(levels)[:2 * len(period)], period + period)
                self.assertTrue(self.lib.alerts_sound_is_continuous(sound))
                self.assertFalse(self.lib.alerts_sound_is_critical(sound))

    def test_typed_one_shots_stop_at_their_last_beep(self):
        expected = {
            DISTRACTION_ONCE: [(True, 100), (False, 100), (True, 100)],
            DROWSY_ONCE: [(True, 70), (False, 60)] * 3 + [(True, 70)],
            NO_FACE_ONCE: [(True, 450)],
            UNSAFE_ONCE: [(True, 100), (False, 100)] * 2 + [(True, 100)],
            READY: [(True, 80), (False, 80), (True, 80), (False, 80), (True, 400)],
        }
        for sound, rhythm in expected.items():
            with self.subTest(sound=sound):
                levels, p = self.play(sound, sum(d for _, d in rhythm) + 300)
                self.assertEqual(self.runs(levels), rhythm + [(False, 300)])
                self.assertEqual(p.sound, NONE)
                self.assertFalse(self.lib.alerts_sound_is_continuous(sound))

    def test_drowsy_critical_staccato_escalates(self):
        levels, p = self.play(DROWSY_CRITICAL, 12_000, loop=True)
        self.assertTrue(self.lib.alerts_sound_is_critical(DROWSY_CRITICAL))
        self.assertTrue(self.lib.alerts_sound_is_critical(CRITICAL))
        runs = self.runs(levels)
        self.assertEqual(runs[:8], [(True, 70), (False, 60)] * 3 + [(True, 70), (False, 500)])
        self.assertTrue(all(d == 70 for v, d in runs[:-1] if v))        # every beep stays a 70-ms staccato beep
        pauses = [d for v, d in runs[:-1] if not v and d != 60]
        self.assertEqual(pauses[0], 500)
        self.assertEqual(sorted(set(pauses), reverse=True), [500, 300, 150])
        tail = self.runs(levels[-200:])[1:-1]                            # last level: the pause is 60 ms too
        self.assertTrue(tail and all(d == (70 if v else 60) for v, d in tail), tail)
        self.assertGreater(self.onsets(levels[1000:1200]), self.onsets(levels[:200]))

    def test_typed_wiring_test_plays_every_type(self):
        total = self.lib.buzzer_pattern_ms(TEST_TYPES)
        levels, p = self.play(TEST_TYPES, total + 100)
        self.assertEqual(p.sound, NONE)
        self.assertEqual(self.onsets(levels), 2 * 2 + 2 * 4 + 3 + 2 * 3 + 3)
        self.assertLess(total, 15_000)

    def test_event_categories(self):
        ev = event_types()
        tiers = event_tiers()
        self.assertEqual(len(tiers), len(ev))
        cat = {name: self.lib.alert_category_of(v) for name, v in ev.items()}
        for name in ("LONG_GLANCE", "VATS", "GLANCE", "LOOK_BACK", "REPEATED_DISTRACTION"):
            self.assertEqual(cat[name], CAT_DISTRACTION, name)
        for name in ("MICROSLEEP", "SLEEP", "UNRESPONSIVE", "FATIGUE_DROWSY", "FATIGUE_SEVERE", "FATIGUE_EARLY", "YAWN", "HEAD_NOD"):
            self.assertEqual(cat[name], CAT_DROWSY, name)
        for name in ("FACE_LOST", "MONITORING_LIMITED"):
            self.assertEqual(cat[name], CAT_NO_FACE, name)
        self.assertEqual(cat["PHONE_PATTERN"], CAT_UNSAFE)
        self.assertEqual(cat["PHONE_HANDHELD"], CAT_UNSAFE)
        self.assertEqual(cat["CALIBRATED"], CAT_SYSTEM)
        for name, v in ev.items():   # every event that can sound has a rhythm of its own kind
            if tiers[v] >= 1:
                self.assertIn(cat[name], (CAT_DISTRACTION, CAT_DROWSY, CAT_NO_FACE, CAT_UNSAFE), name)

    def test_alert_sounds_select(self):
        """main.cpp's per-frame choice: the engine's tier sound -> the rhythm of the alert's kind."""
        from tests.test_c_core_parity import Output   # the ctypes mirror of dms_output_t
        lib = self.lib

        class State(ctypes.Structure):
            _fields_ = [("typed", ctypes.c_int), ("warn_type", ctypes.c_int), ("fatigue_until", ctypes.c_double),
                        ("ready_beep", ctypes.c_int)]

        lib.alert_sounds_init.argtypes = [ctypes.POINTER(State), ctypes.c_int]
        lib.alert_sounds_init.restype = None
        lib.alert_sounds_set_ready_beep.argtypes = [ctypes.POINTER(State), ctypes.c_int]
        lib.alert_sounds_set_ready_beep.restype = None
        lib.alert_sounds_select.argtypes = [ctypes.POINTER(State), ctypes.POINTER(Output), ctypes.c_double,
                                            ctypes.POINTER(ctypes.c_int), ctypes.c_int * 4]
        lib.alert_sounds_select.restype = ctypes.c_int
        ev = event_types()
        tiers = event_tiers()
        SND_NONE, SND_WARNING, SND_CRITICAL = 0, 2, 3      # DMS_SOUND_*

        def step(st, t, sound, chime=0, events=()):
            o = Output()
            o.t, o.sound, o.chime, o.n_events = t, sound, chime, len(events)
            for i, name in enumerate(events):
                o.events[i].type = ev[name]
                o.events[i].tier = tiers[ev[name]]
                o.events[i].audible = 1 if tiers[ev[name]] else 0
                o.events[i].t = t
            cont = ctypes.c_int(-1)
            once = (ctypes.c_int * 4)()
            n = lib.alert_sounds_select(ctypes.byref(st), ctypes.byref(o), 5.0, ctypes.byref(cont), once)
            return cont.value, list(once[:n])

        typed, tiers_mode = State(), State()
        lib.alert_sounds_init(ctypes.byref(typed), 1)
        lib.alert_sounds_init(ctypes.byref(tiers_mode), 0)
        # looking away: the tier-2 warning sounds the double pip until the eyes return
        self.assertEqual(step(typed, 1.0, SND_WARNING, events=["LONG_GLANCE"]), (DISTRACTION, []))
        self.assertEqual(step(typed, 1.1, SND_WARNING), (DISTRACTION, []))
        self.assertEqual(step(typed, 1.2, SND_NONE), (NONE, []))
        self.assertEqual(step(tiers_mode, 1.0, SND_WARNING, events=["LONG_GLANCE"]), (WARNING, []))
        # tracking lost: the slow pulse
        self.assertEqual(step(typed, 2.0, SND_WARNING, events=["FACE_LOST"]), (NO_FACE, []))
        self.assertEqual(step(typed, 2.5, SND_NONE), (NONE, []))
        # drowsy warning: the staccato for warning_beeps_s, and it wins over a distraction warning meanwhile
        self.assertEqual(step(typed, 3.0, SND_WARNING, events=["FATIGUE_DROWSY"]), (DROWSY, []))
        self.assertEqual(step(typed, 4.0, SND_WARNING, events=["VATS"]), (DROWSY, []))
        self.assertEqual(step(typed, 8.5, SND_WARNING), (DISTRACTION, []))   # the drowsy warning is over, VATS still holds
        self.assertEqual(step(typed, 9.0, SND_NONE), (NONE, []))
        # eyes closed: the escalating staccato (tiers: the critical beeping)
        self.assertEqual(step(typed, 10.0, SND_CRITICAL, events=["MICROSLEEP"]), (DROWSY_CRITICAL, []))
        self.assertEqual(step(tiers_mode, 10.0, SND_CRITICAL, events=["MICROSLEEP"]), (CRITICAL, []))
        # advisories: one set of the kind's rhythm (tiers: the chime)
        self.assertEqual(step(typed, 11.0, SND_NONE, chime=1, events=["PHONE_PATTERN"]), (NONE, [UNSAFE_ONCE]))
        self.assertEqual(step(typed, 12.0, SND_NONE, chime=1, events=["FATIGUE_EARLY"]), (NONE, [DROWSY_ONCE]))
        self.assertEqual(step(typed, 13.0, SND_NONE, chime=1, events=["MONITORING_LIMITED"]), (NONE, [NO_FACE_ONCE]))
        self.assertEqual(step(typed, 14.0, SND_NONE, chime=1, events=["REPEATED_DISTRACTION"]), (NONE, [DISTRACTION_ONCE]))
        self.assertEqual(step(tiers_mode, 11.0, SND_NONE, chime=1, events=["PHONE_PATTERN"]), (NONE, [CHIME]))
        self.assertEqual(step(typed, 11.5, SND_NONE, chime=1, events=["PHONE_HANDHELD"]), (NONE, [UNSAFE_ONCE]))
        self.assertEqual(step(tiers_mode, 11.5, SND_NONE, chime=1, events=["PHONE_HANDHELD"]), (NONE, [CHIME]))
        self.assertEqual(step(typed, 11.7, SND_NONE, chime=0, events=["PHONE_HANDHELD"]), (NONE, []))   # kept silent by the engine
        # an advisory the engine kept silent (no chime) stays silent
        self.assertEqual(step(typed, 15.0, SND_NONE, chime=0, events=["PHONE_PATTERN"]), (NONE, []))
        # calibration done: the detection-ready sound (tiers: the system beep)
        self.assertEqual(step(typed, 16.0, SND_NONE, events=["CALIBRATED"]), (NONE, [READY]))
        self.assertEqual(step(tiers_mode, 16.0, SND_NONE, events=["CALIBRATED"]), (NONE, [SYSTEM]))
        # alerts.calib_done_beep = 0: detection ready is silent in both modes; everything else unchanged
        self.assertEqual(typed.ready_beep, 1)                 # the default (dms/config.py AlertConfig.calib_done_beep)
        lib.alert_sounds_set_ready_beep(ctypes.byref(typed), 0)
        lib.alert_sounds_set_ready_beep(ctypes.byref(tiers_mode), 0)
        self.assertEqual(step(typed, 17.0, SND_NONE, events=["CALIBRATED"]), (NONE, []))
        self.assertEqual(step(tiers_mode, 17.0, SND_NONE, events=["CALIBRATED"]), (NONE, []))
        self.assertEqual(step(typed, 18.0, SND_NONE, chime=1, events=["CALIBRATED", "PHONE_PATTERN"]), (NONE, [UNSAFE_ONCE]))
        self.assertEqual(step(typed, 19.0, SND_WARNING, events=["CALIBRATED", "LONG_GLANCE"]), (DISTRACTION, []))
        lib.alert_sounds_set_ready_beep(ctypes.byref(typed), 1)
        self.assertEqual(step(typed, 20.0, SND_NONE, events=["CALIBRATED"]), (NONE, [READY]))

    def test_calib_done_beep_default_matches_engine(self):
        """The firmware's default (ready beep on) is the engine config's alerts.calib_done_beep default."""
        from dms.config import DmsConfig
        self.assertTrue(DmsConfig().alerts.calib_done_beep)
        gen = (ROOT / "firmware/components/dms_core/src/dms_config_gen.c").read_text()
        self.assertIn("cfg->alerts.calib_done_beep = 1.0;", gen)
        main = (ROOT / "firmware/xiao_esp32s3_sense/main/main.cpp").read_text()
        self.assertEqual(main.count("alert_sounds_set_ready_beep(&s_alert_sounds, s_settings.engine.alerts.calib_done_beep"),
                         main.count("alert_sounds_init(&s_alert_sounds"))   # every (re)init applies the flag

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


class BehaviorModelC(unittest.TestCase):
    """The phone-at-ear model's C on the device: the fast crop (bhv_preproc_fast.c, what the back end runs)
    writes exactly esp-behavior's reference tensor (bhv_preproc.c); the k-of-n rule (bhv_rule.c)."""

    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_library()))
        for fn in ("bhv_preprocess", "behavior_preprocess"):
            f = getattr(lib, fn)
            f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, F32, F32, F32, ctypes.c_void_p]
            f.restype = ctypes.c_int
        lib.bhv_rule_reset.argtypes = [ctypes.c_void_p]
        lib.bhv_rule_update.argtypes = [ctypes.c_void_p, ctypes.c_void_p, F32, ctypes.c_int, ctypes.c_int]
        lib.bhv_rule_update.restype = ctypes.c_int
        cls.lib = lib

    def test_fast_crop_is_the_reference(self):
        rng = np.random.default_rng(7)
        w, h = 640, 480
        for k in range(60):
            frame = np.ascontiguousarray(rng.integers(0, 256, (h, w, 2), dtype=np.uint8))
            if k < 40:   # a driver at the mount: the 1.6-ROI crop inside the frame
                cx, cy, side = rng.uniform(220, 420), rng.uniform(190, 290), rng.uniform(150, 280)
            else:        # near / over the edges (the reference's black border), tiny and degenerate ROIs
                cx, cy, side = rng.uniform(-50, 700), rng.uniform(-50, 530), rng.choice([4.0, 9.0, 60.0, 300.0, 600.0])
            a = np.zeros(96 * 96, np.int8)
            b = np.ones(96 * 96, np.int8)
            ra = self.lib.bhv_preprocess(frame.ctypes.data, w, h, cx, cy, side, a.ctypes.data)
            rb = self.lib.behavior_preprocess(frame.ctypes.data, w, h, cx, cy, side, b.ctypes.data)
            self.assertEqual(ra, rb, (cx, cy, side))
            if ra == 0:
                np.testing.assert_array_equal(a, b, err_msg=str((cx, cy, side)))

    def test_rule_k_of_n_cooldown_and_gap(self):
        L = self.lib

        class Cfg(ctypes.Structure):
            _fields_ = [("n", ctypes.c_int), ("k", ctypes.c_int), ("margin_q", ctypes.c_int), ("max_gap_s", F32), ("cooldown_s", F32)]

        cfg = Cfg(10, 5, 32, 3.0, 60.0)
        rule = ctypes.create_string_buffer(128)
        L.bhv_rule_reset(rule)
        t, fired = 0.0, []
        for i in range(12):                                    # 1.25 Hz, every other run a hit
            t += 0.8
            if L.bhv_rule_update(rule, ctypes.byref(cfg), t, 1, i % 2):
                fired.append(i)
        self.assertEqual(fired, [9])                           # the 5th hit within 10 runs
        for i in range(20):                                    # all hits: silent during the 60-s cooldown
            t += 0.8
            self.assertEqual(L.bhv_rule_update(rule, ctypes.byref(cfg), t, 1, 1), 0)
        t += 50.0                                              # past the cooldown, but a 50-s gap cleared the window
        self.assertEqual([L.bhv_rule_update(rule, ctypes.byref(cfg), t + 0.8 * i, 1, 1) for i in range(5)], [0, 0, 0, 0, 1])
        L.bhv_rule_reset(rule)
        for i in range(4):
            L.bhv_rule_update(rule, ctypes.byref(cfg), 0.8 * i, 1, 1)
        self.assertEqual(L.bhv_rule_update(rule, ctypes.byref(cfg), 3.2, 0, 0), 0)   # no face: the window clears
        self.assertEqual(L.bhv_rule_update(rule, ctypes.byref(cfg), 4.0, 1, 1), 0)


class TripLogColumns(unittest.TestCase):
    """main/trip_log.c writes every dms_input_t field the engine reads, under dms/features.py FIELDS'
    names and in their order, so a device features.csv replays through the Python engine
    (tools/replay_csv.py) with nothing missing."""

    def test_columns_match_engine_fields(self):
        import re
        from dms.features import FIELDS, SIGNATURE_LEN
        src = (ROOT / "firmware/xiao_esp32s3_sense/main/trip_log.c").read_text()
        header = re.search(r"FIELDS\[\]\s*=\s*\{(.*?)\};", src, re.S).group(1)
        self.assertEqual(re.findall(r'"([a-z_0-9]+)"', header), FIELDS)
        body = re.search(r"void trip_log_frame\(.*?\n\}", src, re.S).group(0)
        row = re.findall(r"in->([a-z_0-9]+)", body)[2:]   # after the rate gate's two in->t: the row's arguments in order
        expect = [f if not (f.startswith("sig") and f[3:].isdigit()) else "sig" for f in FIELDS]
        expect = [f for i, f in enumerate(expect) if f != "sig" or expect[i - 1] != "sig"]   # the sig loop: one in->sig
        self.assertEqual(row, expect)
        specs = len(re.findall(r"%[-+ 0#]*[0-9]*(?:\.[0-9]+)?[a-z]", body.split("storage_log_write")[0]))
        self.assertEqual(specs - 1 + SIGNATURE_LEN, len(FIELDS))   # the sig loop's one "%.6g" runs SIGNATURE_LEN times


if __name__ == "__main__":
    unittest.main()
