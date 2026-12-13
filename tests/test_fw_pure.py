"""Host tests of the firmware's buzzer rhythms (buzzer_pattern.c), passive-buzzer tones (buzzer_tones.c), alert-sound choice
(alert_sounds.c) and button sequences (button_seq.c), loaded from ``firmware/host/build/libfw_pure.so`` with ctypes.

The library is (re)built on first use: the ``fw_pure`` CMake target when cmake is available
(the ESP-IDF tools' cmake is found automatically), otherwise plain ``cc``."""

from __future__ import annotations

import ctypes
import glob
import re
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
FW_MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
SOURCES = ["buzzer_pattern.c", "buzzer_tones.c", "alert_sounds.c", "button_seq.c", "led_pattern.c", "pair_tick.c"]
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
(NONE, CHIME, WARNING, CRITICAL, SYSTEM, BOOT, TAG_ACK, TEST, DISTRACTION, DROWSY, DROWSY_CRITICAL, UNSAFE,
 DISTRACTION_ONCE, DROWSY_ONCE, CAMERA_AIM, UNSAFE_ONCE, READY, TEST_TYPES, IDENTIFY, PAIRED, VIEW,
 CONNECTED, PAIR_OPEN, POWER_ON, POWER_OFF, REFUSED, FORGET, PAIR_TICK, PAIR_EXIT, TEST_MODE, TEST_CALIB) = range(31)
# alert_category_t (alert_sounds.h)
CAT_NONE, CAT_DISTRACTION, CAT_DROWSY, CAT_CAMERA, CAT_UNSAFE, CAT_SYSTEM = range(6)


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
                ("level", U32), ("level_ms", U32)]


class ToneNote(ctypes.Structure):
    _fields_ = [("f0", ctypes.c_uint16), ("f1", ctypes.c_uint16), ("ms", ctypes.c_uint16)]


SOUND_COUNT = 31
TONE_MIN_HZ, TONE_MAX_HZ = 2000, 4000           # buzzer_tones.h: every tone inside 2.0-4.0 kHz (ARCHITECTURE.md section 9)
WARNING_STEP_MS, CRITICAL_STEP_MS = 4000, 2000  # BUZZER_WARNING_STEP_MS, BUZZER_CRITICAL_STEP_MS


class FwPure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_library()))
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
        lib.buzzer_tone_tick.argtypes = [ctypes.POINTER(BuzzerPlayer), U32]
        lib.buzzer_tone_tick.restype = U32
        for name in ("buzzer_tone_ms", "buzzer_tone_levels", "buzzer_tone_level_ms"):
            getattr(lib, name).argtypes = [ctypes.c_int]
            getattr(lib, name).restype = U32
        lib.buzzer_tone_notes.argtypes = [ctypes.c_int, U32, ctypes.POINTER(ToneNote), U32]
        lib.buzzer_tone_notes.restype = U32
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
                    BOOT: [(True, 60)],                                                  # one short blip: monitoring started
                    PAIRED: [(True, 150), (False, 80), (True, 150), (False, 80), (True, 300)],
                    VIEW: [(True, 80), (False, 120), (True, 80)],                        # a paired phone opened the camera view
                    IDENTIFY: ([(True, 60), (False, 40)] * 3 + [(True, 60), (False, 500)]) * 3 + [(True, 60), (False, 40)] * 3 + [(True, 60)]}
        self.assertEqual(sum(d for _, d in expected[IDENTIFY]), 2940)                    # ~3 s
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
        self.check_critical_escalation(levels)

    def check_critical_escalation(self, levels: np.ndarray) -> None:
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
            DROWSY: [(True, 80), (False, 100)] * 3 + [(True, 80), (False, 680)],   # four pips every 1.3 s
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
            DISTRACTION_ONCE: [(True, 100), (False, 250), (True, 100)],          # an advisory: the figure with wide gaps
            DROWSY_ONCE: [(True, 90), (False, 200)] * 3 + [(True, 90)],
            CAMERA_AIM: [(True, 200), (False, 200), (True, 200)],               # the camera needs re-aiming: once
            UNSAFE_ONCE: [(True, 100), (False, 250)] * 2 + [(True, 100)],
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
        self.assertEqual(self.onsets(levels), 2 * 2 + 2 * 4 + 2 + 2 * 3 + 3)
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
        for name in ("MONITORING_LIMITED", "CAMERA_AIM"):   # the camera cannot see the driver (well)
            self.assertEqual(cat[name], CAT_CAMERA, name)
        self.assertEqual(self.lib.alert_category_of(5), CAT_NONE)   # id 5 (FACE_LOST) reserved: never raised, no sound
        self.assertEqual(cat["PHONE_PATTERN"], CAT_UNSAFE)
        self.assertEqual(cat["PHONE_HANDHELD"], CAT_UNSAFE)
        self.assertEqual(cat["CALIBRATED"], CAT_SYSTEM)
        for name, v in ev.items():   # every event that can sound has a rhythm of its own kind
            if tiers[v] >= 1 and v != 5:
                self.assertIn(cat[name], (CAT_DISTRACTION, CAT_DROWSY, CAT_CAMERA, CAT_UNSAFE), name)

    def test_alert_sounds_select(self):
        """main.cpp's per-frame choice: the engine's tier sound -> the rhythm of the alert's kind."""
        from tests.dms_core_host import Output   # the ctypes mirror of dms_output_t
        lib = self.lib

        class State(ctypes.Structure):
            _fields_ = [("typed", ctypes.c_int), ("warn_type", ctypes.c_int), ("fatigue_until", ctypes.c_double),
                        ("ready_beep", ctypes.c_int), ("test_mode", ctypes.c_int), ("crit_on", ctypes.c_int),
                        ("crit_fast", ctypes.c_int)]

        lib.alert_sounds_init.argtypes = [ctypes.POINTER(State), ctypes.c_int, ctypes.c_int]
        lib.alert_sounds_init.restype = None
        lib.alert_sounds_set_ready_beep.argtypes = [ctypes.POINTER(State), ctypes.c_int]
        lib.alert_sounds_set_ready_beep.restype = None
        lib.alert_sounds_set_test_mode.argtypes = [ctypes.POINTER(State), ctypes.c_int]
        lib.alert_sounds_set_test_mode.restype = None
        lib.alert_sounds_select.argtypes = [ctypes.POINTER(State), ctypes.POINTER(Output), ctypes.c_double,
                                            ctypes.POINTER(ctypes.c_int), ctypes.c_int * 4]
        lib.alert_sounds_select.restype = ctypes.c_int
        ev = event_types()
        tiers = event_tiers()
        SND_NONE, SND_WARNING, SND_CRITICAL, SND_RESERVED = 0, 2, 3, 4     # DMS_SOUND_* (4: the removed no-face sound)

        def step(st, t, sound, chime=0, events=(), audible=None):
            o = Output()
            o.t, o.sound, o.chime, o.n_events = t, sound, chime, len(events)
            for i, name in enumerate(events):
                o.events[i].type = ev[name]
                o.events[i].tier = tiers[ev[name]]
                o.events[i].audible = (1 if tiers[ev[name]] else 0) if audible is None else audible
                o.events[i].t = t
            cont = ctypes.c_int(-1)
            once = (ctypes.c_int * 4)()
            n = lib.alert_sounds_select(ctypes.byref(st), ctypes.byref(o), 5.0, ctypes.byref(cont), once)
            return cont.value, list(once[:n])

        typed, tiers_mode = State(), State()
        lib.alert_sounds_init(ctypes.byref(typed), 1, 1)        # the ready beep on (alerts.calib_done_beep = 1)
        lib.alert_sounds_init(ctypes.byref(tiers_mode), 0, 1)
        self.assertEqual((typed.typed, typed.ready_beep, tiers_mode.typed, tiers_mode.ready_beep), (1, 1, 0, 1))
        # looking away: the tier-2 warning sounds the double pip until the eyes return
        self.assertEqual(step(typed, 1.0, SND_WARNING, events=["LONG_GLANCE"]), (DISTRACTION, []))
        self.assertEqual(step(typed, 1.1, SND_WARNING), (DISTRACTION, []))
        self.assertEqual(step(typed, 1.2, SND_NONE), (NONE, []))
        self.assertEqual(step(tiers_mode, 1.0, SND_WARNING, events=["LONG_GLANCE"]), (WARNING, []))
        # the reserved engine sound 4 (the removed no-face sound) plays nothing in either sound mode
        for st in (typed, tiers_mode):
            self.assertEqual(step(st, 2.0, SND_RESERVED), (NONE, []))
            self.assertEqual(step(st, 2.5, SND_NONE), (NONE, []))
        # the camera needs re-aiming: its soft falling pair once (tiers: the chime)
        self.assertEqual(step(typed, 2.6, SND_NONE, chime=1, events=["CAMERA_AIM"], audible=1), (NONE, [CAMERA_AIM]))
        self.assertEqual(step(tiers_mode, 2.6, SND_NONE, chime=1, events=["CAMERA_AIM"], audible=1), (NONE, [CHIME]))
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
        # the engine's log-only advisories and every tier-0 event never chime, even marked audible with the chime flag set
        for name in ("FATIGUE_EARLY", "MONITORING_LIMITED", "REPEATED_DISTRACTION", "CRITICAL_STAND_DOWN", "GLANCE", "NUISANCE_TAG"):
            for st in (typed, tiers_mode):
                with self.subTest(name=name, typed=st.typed):
                    self.assertEqual(step(st, 12.0, SND_NONE, chime=1, events=[name], audible=1), (NONE, []))
                    self.assertEqual(step(st, 12.0, SND_NONE, chime=1, events=[name], audible=0), (NONE, []))
        self.assertEqual(step(typed, 13.0, SND_NONE, chime=1, events=["FATIGUE_EARLY", "PHONE_PATTERN"], audible=1),
                         (NONE, [UNSAFE_ONCE]))                       # only the advisory that may sound chimes
        self.assertEqual(step(tiers_mode, 13.0, SND_NONE, chime=1, events=["MONITORING_LIMITED", "PHONE_PATTERN"], audible=1),
                         (NONE, [CHIME]))
        self.assertEqual(step(typed, 14.0, SND_NONE, chime=1), (NONE, []))   # a chime flag with no event to chime for
        self.assertEqual(step(tiers_mode, 11.0, SND_NONE, chime=1, events=["PHONE_PATTERN"]), (NONE, [CHIME]))
        self.assertEqual(step(typed, 11.5, SND_NONE, chime=1, events=["PHONE_HANDHELD"]), (NONE, [UNSAFE_ONCE]))
        self.assertEqual(step(tiers_mode, 11.5, SND_NONE, chime=1, events=["PHONE_HANDHELD"]), (NONE, [CHIME]))
        self.assertEqual(step(typed, 11.7, SND_NONE, chime=0, events=["PHONE_HANDHELD"]), (NONE, []))   # kept silent by the engine
        # an advisory the engine kept silent (no chime) stays silent
        self.assertEqual(step(typed, 15.0, SND_NONE, chime=0, events=["PHONE_PATTERN"]), (NONE, []))
        # calibration done: the detection-ready sound (tiers: the system beep)
        self.assertEqual(step(typed, 16.0, SND_NONE, events=["CALIBRATED"]), (NONE, [READY]))
        self.assertEqual(step(tiers_mode, 16.0, SND_NONE, events=["CALIBRATED"]), (NONE, [SYSTEM]))
        # alerts.calib_done_beep = 0 (the engine default, applied by main.cpp after every init): detection ready is
        # silent in both modes; everything else unchanged
        from dms.legacy.config import DmsConfig
        self.assertFalse(DmsConfig().alerts.calib_done_beep)
        lib.alert_sounds_set_ready_beep(ctypes.byref(typed), int(DmsConfig().alerts.calib_done_beep))
        lib.alert_sounds_set_ready_beep(ctypes.byref(tiers_mode), int(DmsConfig().alerts.calib_done_beep))
        self.assertEqual(step(typed, 17.0, SND_NONE, events=["CALIBRATED"]), (NONE, []))
        self.assertEqual(step(tiers_mode, 17.0, SND_NONE, events=["CALIBRATED"]), (NONE, []))
        self.assertEqual(step(typed, 18.0, SND_NONE, chime=1, events=["CALIBRATED", "PHONE_PATTERN"]), (NONE, [UNSAFE_ONCE]))
        self.assertEqual(step(typed, 19.0, SND_WARNING, events=["CALIBRATED", "LONG_GLANCE"]), (DISTRACTION, []))
        lib.alert_sounds_set_ready_beep(ctypes.byref(typed), 1)
        self.assertEqual(step(typed, 20.0, SND_NONE, events=["CALIBRATED"]), (NONE, [READY]))
        # init takes the flag from the config (main.cpp passes alerts.calib_done_beep): the default is silent
        fresh = State()
        lib.alert_sounds_init(ctypes.byref(fresh), 1, int(DmsConfig().alerts.calib_done_beep))
        self.assertEqual(fresh.ready_beep, 0)
        self.assertEqual(step(fresh, 21.0, SND_NONE, events=["CALIBRATED"]), (NONE, []))
        # test mode (five presses): every CALIBRATED plays the test sweep, in both sound modes, whatever calib_done_beep says
        self.assertEqual(fresh.test_mode, 0)
        for st, beep in ((fresh, 0), (typed, 1), (tiers_mode, 0), (tiers_mode, 1)):
            lib.alert_sounds_set_ready_beep(ctypes.byref(st), beep)
            lib.alert_sounds_set_test_mode(ctypes.byref(st), 1)
            self.assertEqual(step(st, 22.0, SND_NONE, events=["CALIBRATED"]), (NONE, [TEST_CALIB]))
        self.assertEqual(step(fresh, 23.0, SND_WARNING, events=["CALIBRATED", "LONG_GLANCE"]), (DISTRACTION, [TEST_CALIB]))
        self.assertEqual(step(fresh, 24.0, SND_NONE, events=["RECENTRED"]), (NONE, []))       # only the calibration
        lib.alert_sounds_set_test_mode(ctypes.byref(fresh), 0)
        self.assertEqual(step(fresh, 25.0, SND_NONE, events=["CALIBRATED"]), (NONE, []))

    def test_calib_done_beep_default_matches_engine(self):
        """The detection-ready beep is off by default (alerts.calib_done_beep = false: the phone app shows "ready"); the
        firmware passes the engine config's flag to every alert_sounds_init."""
        from dms.legacy.config import DmsConfig
        self.assertFalse(DmsConfig().alerts.calib_done_beep)
        gen = (ROOT / "firmware/components/dms_core/src/dms_config_gen.c").read_text()
        self.assertIn("cfg->alerts.calib_done_beep = 0.0;", gen)
        main = (ROOT / "firmware/xiao_esp32s3_sense/main/main.cpp").read_text()
        inits = re.findall(r"alert_sounds_init\(&s_alert_sounds, ([^;]*)\);", main)
        self.assertGreaterEqual(len(inits), 1)                               # the boot
        self.assertEqual(len(inits), main.count("alert_sounds_init("))
        for args in inits:                                                    # every (re)init applies the flag
            self.assertTrue(args.endswith("s_settings.engine.alerts.calib_done_beep != 0.0"), args)

    def test_buzzer_pins(self):
        # D0 (GPIO1) only: D1 (GPIO2) is the button, D2 (GPIO3) the status LED, D3 (GPIO4) the vision board's RESETN,
        # D4 / D5 (GPIO5 / 6) I2C, D6 / D7 (GPIO43 / 44) the UART link to the vision board, D8-D10 (GPIO7-9) SPI
        allowed = {1}
        for gpio in range(-1, 49):
            self.assertEqual(bool(self.lib.buzzer_gpio_ok(gpio)), gpio in allowed, gpio)

    # --- passive buzzer tones (CONFIG_DMS_BUZZER_PASSIVE) ------------------------------------------
    def tones(self, sound: int, ms: int, loop: bool = False) -> tuple[np.ndarray, BuzzerPlayer]:
        """The tone (Hz, 0 = silent) of every 10-ms tick of the alerts task."""
        p = BuzzerPlayer()
        self.lib.buzzer_player_start(ctypes.byref(p), sound, int(loop))
        return np.array([self.lib.buzzer_tone_tick(ctypes.byref(p), TICK) for _ in range(ms // TICK)], np.int64), p

    def notes(self, sound: int, level: int = 0) -> list[tuple[int, int, int]]:
        n = self.lib.buzzer_tone_notes(sound, level, None, 0)
        buf = (ToneNote * max(n, 1))()
        self.lib.buzzer_tone_notes(sound, level, buf, n)
        return [(t.f0, t.f1, t.ms) for t in buf[:n]]

    def pips(self, sound: int, level: int = 0) -> list[int]:
        """The start pitch of every sounding note of one pass."""
        return [f0 for f0, f1, _ in self.notes(sound, level) if f0 or f1]

    def centres(self, sound: int, level: int = 0) -> list[float]:
        """The mid pitch of every sounding note of one pass (a glide's centre)."""
        return [(f0 + f1) / 2 for f0, f1, _ in self.notes(sound, level) if f0 or f1]

    def test_passive_every_sound_has_tones(self):
        for sound in range(1, SOUND_COUNT):
            with self.subTest(sound=sound):
                total = self.lib.buzzer_tone_ms(sound)
                self.assertGreater(total, 0)
                for level in range(self.lib.buzzer_tone_levels(sound)):
                    for f0, f1, ms in self.notes(sound, level):
                        self.assertEqual(ms % TICK, 0)                       # whole alerts-task ticks
                        self.assertGreater(ms, 0)
                        for f in (f0, f1):
                            self.assertTrue(f == 0 or TONE_MIN_HZ <= f <= TONE_MAX_HZ, f)
                        self.assertEqual(f0 == 0, f1 == 0)                   # a rest, or a tone all along
                hz, p = self.tones(sound, 30_000)                            # one-shot: plays once, then stops
                if not self.lib.alerts_sound_is_continuous(sound):
                    self.assertEqual(p.sound, NONE)
                    self.assertTrue(hz[:10].any() or sound == NONE)
                    self.assertFalse(hz[-100:].any())
        hz, p = self.tones(NONE, 200)
        self.assertFalse(hz.any())
        self.assertEqual(self.lib.buzzer_tone_ms(SOUND_COUNT), 0)

    def test_passive_keeps_the_active_timing(self):
        """Pitch on top of the owner's rhythms: the on/off envelope of the tones IS the active buzzer's."""
        for sound in (CHIME, WARNING, SYSTEM, BOOT, TAG_ACK, TEST, DISTRACTION, DROWSY, DROWSY_CRITICAL, UNSAFE,
                      DISTRACTION_ONCE, DROWSY_ONCE, CAMERA_AIM, UNSAFE_ONCE, READY, IDENTIFY, PAIRED, VIEW):
            with self.subTest(sound=sound):
                loop = bool(self.lib.alerts_sound_is_continuous(sound))
                ms = 20_000 if loop else self.lib.buzzer_pattern_ms(sound) + 500
                active, _ = self.play(sound, ms, loop=loop)
                hz, _ = self.tones(sound, ms, loop=loop)
                np.testing.assert_array_equal(hz > 0, active)
                if not loop and sound != TEST:   # (the tier test's last tone pass keeps its 30-ms rest in the length)
                    self.assertEqual(self.lib.buzzer_tone_ms(sound), self.lib.buzzer_pattern_ms(sound))
        # tier 3 plays two tones per pass: the same beep lengths, gaps and escalation steps
        hz, _ = self.tones(CRITICAL, 12_000, loop=True)
        self.check_critical_escalation(hz > 0)

    def test_passive_tone_design(self):
        # looking away: two pips rising inside 2.0-2.5 kHz (firmware 3.6's 1900 / 2200 Hz scaled into the band: the same interval)
        dist = self.pips(DISTRACTION)
        self.assertEqual(len(dist), 2)
        self.assertTrue(2000 <= dist[0] < dist[1] <= 2500, dist)
        self.assertAlmostEqual(dist[1] / dist[0], 2200 / 1900, delta=0.002)
        # drowsy: four pips alternating high-low inside 2.5-2.8 kHz, below the eyes-closed sound (2.8-3.9 kHz)
        drowsy = self.pips(DROWSY)
        self.assertEqual(len(drowsy), 4)
        self.assertTrue(all(2500 <= f <= 2800 for f in drowsy), drowsy)
        self.assertTrue(drowsy[0] > drowsy[1] < drowsy[2] > drowsy[3], drowsy)
        # camera aim: a soft falling two-note figure, once, at the bottom of the band, below the urgent sounds (2.6-3.9 kHz);
        # firmware 3.6's 1760 / 1480 Hz scaled into 2.0-4.0 kHz (the same interval)
        ca = self.notes(CAMERA_AIM)
        self.assertEqual(ca, [(2378, 2378, 200), (0, 0, 200), (2000, 2000, 200)])
        self.assertAlmostEqual(2378 / 2000, 1760 / 1480, delta=0.002)
        self.assertEqual(self.lib.buzzer_tone_levels(CAMERA_AIM), 1)       # one level: it never escalates
        # unsafe behaviour: three descending pips
        unsafe = self.pips(UNSAFE)
        self.assertEqual(len(unsafe), 3)
        self.assertTrue(unsafe[0] > unsafe[1] > unsafe[2], unsafe)
        # detection ready: a rising major triad (4:5:6), boot an ascending arpeggio
        ready = self.pips(READY)
        self.assertEqual(len(ready), 3)
        self.assertAlmostEqual(ready[1] / ready[0], 5 / 4, delta=0.01)
        self.assertAlmostEqual(ready[2] / ready[0], 6 / 4, delta=0.01)
        boot = self.pips(BOOT)                                   # boot: one short rising two-note blip
        self.assertEqual(len(boot), 2)
        self.assertLess(boot[0], boot[1])
        self.assertEqual(self.lib.buzzer_tone_ms(BOOT), 60)
        # tier-1 chime: a falling two-note "ding-dong" in one 150-ms beep; camera view: two rising pips
        chime = self.pips(CHIME)
        self.assertEqual(len(chime), 2)
        self.assertGreater(chime[0], chime[1])
        view = self.pips(VIEW)
        self.assertEqual(len(view), 2)
        self.assertLess(view[0], view[1])
        # every sound uses at least two pitches
        for sound in range(1, SOUND_COUNT):
            with self.subTest(sound=sound):
                pitches = {f for f0, f1, _ in self.notes(sound) for f in (f0, f1) if f}
                self.assertGreaterEqual(len(pitches), 2, pitches)
        # identify: a rising four-note figure, four times; paired: a rising triad
        ident = self.pips(IDENTIFY)
        self.assertEqual(len(ident), 16)
        self.assertEqual(ident[:4], sorted(set(ident[:4])))
        self.assertEqual(ident, ident[:4] * 4)
        paired = self.pips(PAIRED)
        self.assertEqual(len(paired), 3)
        self.assertTrue(paired[0] < paired[1] < paired[2], paired)
        # button: two short rising ticks at the bottom of the band (firmware 3.6's 1400 / 1800 Hz scaled: the same interval)
        tick = self.pips(TAG_ACK)
        self.assertEqual(tick, [2000, 2571])
        self.assertAlmostEqual(tick[1] / tick[0], 1800 / 1400, delta=0.002)
        # eyes closed: a two-tone siren; tier 3 tones sit above the tier-2 ones
        crit = self.pips(DROWSY_CRITICAL)
        self.assertEqual(len(set(crit)), 2)
        self.assertGreaterEqual(max(crit) - min(crit), 400)
        mean = {s: np.mean(self.centres(s)) for s in (CAMERA_AIM, DISTRACTION, UNSAFE, DROWSY, DROWSY_CRITICAL)}
        self.assertLess(mean[CAMERA_AIM], mean[DISTRACTION])
        self.assertLess(mean[DISTRACTION], mean[DROWSY])
        self.assertLess(mean[DISTRACTION], mean[UNSAFE])
        self.assertLess(mean[DROWSY], np.mean(self.centres(DROWSY_CRITICAL, 3)))
        # every kind of alert has its own pitch contour
        kinds = (DISTRACTION, DROWSY, DROWSY_CRITICAL, CAMERA_AIM, UNSAFE, READY, BOOT, TAG_ACK, CHIME, WARNING, CRITICAL, SYSTEM, IDENTIFY,
                 PAIRED, VIEW, CONNECTED, PAIR_OPEN, POWER_ON, POWER_OFF, REFUSED, FORGET, PAIR_TICK, PAIR_EXIT, TEST_MODE,
                 TEST_CALIB)
        contours = [tuple(self.notes(s)) for s in kinds]
        self.assertEqual(len(set(contours)), len(kinds))
        # the pairing tick: soft and short (two 20-ms pips, 70 ms in all), the highest pair; the exit: a short falling pair
        self.assertEqual(self.lib.buzzer_tone_ms(PAIR_TICK), 70)
        self.assertEqual(self.lib.buzzer_pattern_ms(PAIR_TICK), 70)
        tick = self.pips(PAIR_TICK)
        self.assertEqual(len(tick), 2)
        self.assertLess(tick[0], tick[1])
        self.assertEqual(self.lib.buzzer_tone_ms(PAIR_EXIT), self.lib.buzzer_pattern_ms(PAIR_EXIT))
        self.assertLessEqual(self.lib.buzzer_tone_ms(PAIR_EXIT), 300)
        exit_c = self.centres(PAIR_EXIT)
        self.assertGreater(exit_c[0], exit_c[-1])
        # test mode on: five short pips climbing (one per press); test mode's calibration: one 500-ms sweep from low to high,
        # the whole band, no gap
        mode = self.pips(TEST_MODE)
        self.assertEqual(len(mode), 5)
        self.assertEqual(mode, sorted(set(mode)))
        self.assertEqual(self.lib.buzzer_tone_ms(TEST_MODE), self.lib.buzzer_pattern_ms(TEST_MODE))
        self.assertEqual(self.notes(TEST_CALIB), [(TONE_MIN_HZ, TONE_MAX_HZ, 500)])
        self.assertEqual(self.lib.buzzer_pattern_ms(TEST_CALIB), 500)
        for s in (TEST_MODE, TEST_CALIB):
            self.assertFalse(self.lib.alerts_sound_is_continuous(s))
        hz, _ = self.tones(TEST_CALIB, 700)                       # played: rising every tick, silent after 500 ms
        heard = [f for f in hz[:50]]
        self.assertTrue(all(b > a for a, b in zip(heard, heard[1:])), heard)
        self.assertFalse(hz[50:].any())

    def test_passive_warnings_rise_in_pitch_while_they_last(self):
        for sound in (DISTRACTION, DROWSY, UNSAFE):
            with self.subTest(sound=sound):
                self.assertEqual(self.lib.buzzer_tone_levels(sound), 3)
                self.assertEqual(self.lib.buzzer_tone_level_ms(sound), WARNING_STEP_MS)
                period = self.lib.buzzer_pattern_ms(sound)
                hz, _ = self.tones(sound, 30_000, loop=True)
                # the pitch of each pass (its first tick), the level latched when the pass starts
                starts = np.arange(0, len(hz) - period // TICK, period // TICK)
                first = [int(hz[i]) for i in starts]
                expected = [self.pips(sound, min(i * period // WARNING_STEP_MS, 2))[0] for i in range(len(starts))]
                self.assertEqual(first, expected)
                self.assertLess(np.mean(self.centres(sound, 0)), np.mean(self.centres(sound, 1)))
                self.assertLess(np.mean(self.centres(sound, 1)), np.mean(self.centres(sound, 2)))
                # the one-shot advisory is the first level, once
                once = {DISTRACTION: DISTRACTION_ONCE, DROWSY: DROWSY_ONCE, UNSAFE: UNSAFE_ONCE}[sound]
                self.assertEqual(self.lib.buzzer_tone_levels(once), 1)
                self.assertEqual(self.pips(once), self.pips(sound, 0))

    def test_passive_eyes_closed_escalates(self):
        self.assertEqual(self.lib.buzzer_tone_levels(DROWSY_CRITICAL), 4)
        self.assertEqual(self.lib.buzzer_tone_level_ms(DROWSY_CRITICAL), CRITICAL_STEP_MS)
        hz, _ = self.tones(DROWSY_CRITICAL, 12_000, loop=True)
        on = hz > 0
        self.assertGreater(self.onsets(on[1000:1200]), self.onsets(on[:200]))           # faster ...
        self.assertGreater(hz[1000:1200][on[1000:1200]].mean(), hz[:200][on[:200]].mean() + 200)   # ... and higher
        # levels 0-1: steady two-tone pips; levels 2-3: every pip a rising chirp
        for level in range(4):
            sounding = [(f0, f1) for f0, f1, _ in self.notes(DROWSY_CRITICAL, level) if f0]
            self.assertTrue(all((f1 > f0) == (level >= 2) for f0, f1 in sounding), (level, sounding))
        chirp = hz[1000:1200]
        runs = np.split(chirp, np.where(np.diff(chirp > 0))[0] + 1)
        tones = [r for r in runs if r[0] > 0 and len(r) == 7]
        self.assertTrue(tones and all(np.all(np.diff(r) > 0) for r in tones))           # rising inside each 70-ms chirp
        # the tier-sounds siren alternates two tones and climbs with every level
        for level in range(4):
            a, b = self.pips(CRITICAL, level)
            self.assertGreaterEqual(b - a, 400)
            if level:
                self.assertGreater(a, self.pips(CRITICAL, level - 1)[0])

    def test_passive_beep_test_plays_every_sound(self):
        test = self.notes(TEST_TYPES)

        def contains(part):
            return any(test[i:i + len(part)] == part for i in range(len(test) - len(part) + 1))

        for sound in (BOOT, DISTRACTION, DROWSY, CAMERA_AIM, UNSAFE, READY):
            with self.subTest(sound=sound):
                self.assertTrue(contains(self.notes(sound)[:-1] or self.notes(sound)))
        self.assertTrue(contains(self.notes(TAG_ACK)))
        for level in range(4):                                # the eyes-closed escalation, level by level
            self.assertTrue(contains(self.notes(DROWSY_CRITICAL, level)), level)
        for sound in (DISTRACTION, DROWSY, UNSAFE):           # and each escalating warning at its top level
            self.assertTrue(contains(self.notes(sound, 2)[:-1]), sound)
        total = self.lib.buzzer_tone_ms(TEST_TYPES)
        self.assertLess(total, 25_000)
        hz, p = self.tones(TEST_TYPES, total + 100)
        self.assertEqual(p.sound, NONE)
        self.assertFalse(hz[-10:].any())
        # the tier-sounds test: the active test rhythm with the tier tones
        tier = self.notes(TEST)
        for sound in (CHIME, WARNING):
            self.assertTrue(any(tier[i:i + len(self.notes(sound))] == self.notes(sound) for i in range(len(tier))), sound)
        self.assertEqual(set(self.pips(CRITICAL, 0)) | set(self.pips(CRITICAL, 3)) <= set(f for f, _, _ in tier), True)

    def test_passive_glide_is_linear(self):
        # the eyes-closed sound's last level: 70-ms chirps gliding 2800 -> 3900 Hz
        (f0, f1, ms), = set(n for n in self.notes(DROWSY_CRITICAL, 3) if n[0])
        hz, _ = self.tones(DROWSY_CRITICAL, 12_000, loop=True)
        tail = hz[1000:1200]
        runs = [r for r in np.split(tail, np.where(np.diff(tail > 0))[0] + 1) if r[0] > 0 and len(r) == ms // TICK]
        expected = [f0 + (f1 - f0) * t // ms for t in range(0, ms, TICK)]
        self.assertTrue(runs)
        for r in runs:
            self.assertEqual(r.tolist(), expected)

    def test_passive_buzzer_is_the_default(self):
        """One firmware: the passive buzzer's LEDC tones are always built in and device.buzzer_type defaults to passive."""
        fw = ROOT / "firmware/xiao_esp32s3_sense"
        # the only project option is the development build without the buzzer (DASHPAL_DEV_SILENT, default off)
        kconfig = (fw / "main/Kconfig.projbuild").read_text()
        self.assertEqual(re.findall(r"^\s*config\s+(\w+)", kconfig, flags=re.M), ["DASHPAL_DEV_SILENT"])
        self.assertRegex(kconfig, r"config DASHPAL_DEV_SILENT\s+bool [^\n]*\n\s+default n")
        self.assertNotIn("DASHPAL_DEV_SILENT", (fw / "sdkconfig.defaults").read_text())
        self.assertFalse((fw / "sdkconfig.buzzer_passive").exists())
        self.assertNotIn("DMS_BUZZER", (fw / "sdkconfig.defaults").read_text())
        alerts = (fw / "main/alerts.c").read_text()
        self.assertNotIn("APP_BUZZER_FW_PASSIVE", alerts)
        self.assertIn('#include "driver/ledc.h"', alerts)
        cfg = (fw / "main/app_config.h").read_text()
        self.assertNotIn('"camera_xiao.c"', (fw / "main/CMakeLists.txt").read_text())   # DashPal 4.0: no camera on the XIAO
        self.assertIn("#define APP_BUZZER_LEDC_TIMER 1", cfg)
        self.assertIn("#define APP_BUZZER_LEDC_CHANNEL 1", cfg)
        self.assertIn("#define APP_BUZZER_TYPE 1", cfg)


class BluetoothSounds(unittest.TestCase):
    """The Bluetooth sounds (identify, paired) and the mapping of the buzzer's continuous sound to its alert sound code
    (alert_sounds.c, docs/BLE_PROTOCOL.md section 3.1; code 6, the removed no-face alert, is reserved), the same in the
    tier and the typed modes, with the number of one-shots the buzzer plays."""

    @classmethod
    def setUpClass(cls) -> None:
        from tests.dms_core_host import Output
        cls.Output = Output
        lib = ctypes.CDLL(str(build_library()))

        class State(ctypes.Structure):
            _fields_ = [("typed", ctypes.c_int), ("warn_type", ctypes.c_int), ("fatigue_until", ctypes.c_double),
                        ("ready_beep", ctypes.c_int), ("test_mode", ctypes.c_int), ("crit_on", ctypes.c_int),
                        ("crit_fast", ctypes.c_int)]

        cls.State = State
        lib.alert_sounds_init.argtypes = [ctypes.POINTER(State), ctypes.c_int, ctypes.c_int]
        lib.alert_sounds_select.argtypes = [ctypes.POINTER(State), ctypes.POINTER(Output), ctypes.c_double,
                                            ctypes.POINTER(ctypes.c_int), ctypes.c_int * 4]
        lib.alert_sounds_select.restype = ctypes.c_int
        lib.alert_sounds_phone_cont.argtypes = [ctypes.POINTER(State), ctypes.POINTER(Output)]
        lib.alert_sounds_phone_cont.restype = ctypes.c_int
        lib.alert_sounds_test_sound.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.alert_sounds_test_sound.restype = ctypes.c_int
        lib.buzzer_pattern_ms.argtypes = [ctypes.c_int]
        lib.buzzer_pattern_ms.restype = U32
        lib.alerts_sound_is_continuous.argtypes = [ctypes.c_int]
        lib.alerts_sound_is_continuous.restype = ctypes.c_bool
        cls.lib = lib

    def test_identify_lasts_about_3s(self):
        self.assertTrue(2800 <= self.lib.buzzer_pattern_ms(IDENTIFY) <= 3500, self.lib.buzzer_pattern_ms(IDENTIFY))
        self.assertLess(self.lib.buzzer_pattern_ms(PAIRED), 1000)
        for s in (IDENTIFY, PAIRED, BOOT, VIEW):
            self.assertFalse(self.lib.alerts_sound_is_continuous(s))

    def step(self, st, t, sound, chime=0, events=()):
        ev, tiers = event_types(), event_tiers()
        o = self.Output()
        o.t, o.sound, o.chime, o.n_events = t, sound, chime, len(events)
        for i, name in enumerate(events):
            o.events[i].type = ev[name]
            o.events[i].tier = tiers[ev[name]]
            o.events[i].audible = 1 if tiers[ev[name]] else 0
            o.events[i].t = t
        cont = ctypes.c_int(-1)
        once = (ctypes.c_int * 4)()
        n = self.lib.alert_sounds_select(ctypes.byref(st), ctypes.byref(o), 5.0, ctypes.byref(cont), once)
        return self.lib.alert_sounds_phone_cont(ctypes.byref(st), ctypes.byref(o)), n

    def test_alert_sound_codes_are_the_same_in_both_modes(self):
        SND_NONE, SND_WARNING, SND_CRITICAL, SND_RESERVED = 0, 2, 3, 4   # 4: the removed no-face sound
        GLANCE_, DROWSY_, WAKE_ = 1, 2, 3
        script = [
            ((1.0, SND_WARNING, 0, ["LONG_GLANCE"]), (GLANCE_, 0)),
            ((1.1, SND_WARNING, 0, []), (GLANCE_, 0)),
            ((1.2, SND_NONE, 0, []), (0, 0)),
            ((1.5, SND_RESERVED, 0, []), (0, 0)),                      # reserved: no code (6 is never sent)
            ((1.6, SND_NONE, 1, ["CAMERA_AIM"]), (0, 1)),             # camera aim: one one-shot, no continuous code
            ((1.8, SND_NONE, 0, []), (0, 0)),
            ((2.0, SND_WARNING, 0, ["LONG_GLANCE"]), (GLANCE_, 0)),
            ((2.5, SND_WARNING, 0, ["VATS"]), (GLANCE_, 0)),
            ((2.9, SND_NONE, 0, []), (0, 0)),
            ((3.0, SND_WARNING, 0, ["FATIGUE_DROWSY"]), (DROWSY_, 0)),
            ((4.0, SND_WARNING, 0, ["VATS"]), (DROWSY_, 0)),          # the fatigue warning wins while it lasts
            ((8.5, SND_WARNING, 0, []), (GLANCE_, 0)),
            ((9.0, SND_NONE, 0, []), (0, 0)),
            ((10.0, SND_CRITICAL, 0, ["MICROSLEEP"]), (WAKE_, 0)),
            ((10.5, SND_CRITICAL, 0, ["UNRESPONSIVE"]), (WAKE_, 0)),
            ((11.0, SND_NONE, 1, ["PHONE_PATTERN"]), (0, 1)),
            ((11.5, SND_NONE, 1, ["PHONE_HANDHELD"]), (0, 1)),
            ((12.0, SND_NONE, 1, ["FATIGUE_EARLY"]), (0, 0)),          # log-only advisories never chime
            ((13.0, SND_NONE, 1, ["MONITORING_LIMITED"]), (0, 0)),
            ((13.5, SND_NONE, 1, ["REPEATED_DISTRACTION"]), (0, 0)),
            ((13.7, SND_NONE, 1, ["CRITICAL_STAND_DOWN"]), (0, 0)),
            ((14.0, SND_NONE, 0, ["PHONE_PATTERN"]), (0, 0)),          # kept silent by the engine: nothing
            ((16.0, SND_NONE, 0, ["CALIBRATED"]), (0, 1)),            # detection ready: a system sound, on the buzzer
        ]
        for typed in (0, 1):
            st = self.State()
            self.lib.alert_sounds_init(ctypes.byref(st), typed, 1)
            for (t, sound, chime, events), expect in script:
                with self.subTest(typed=typed, t=t):
                    self.assertEqual(self.step(st, t, sound, chime, events), expect)

    def test_test_sounds(self):
        for typed, expect in ((1, {1: DISTRACTION, 2: DROWSY, 3: DROWSY_CRITICAL, 4: UNSAFE_ONCE, 5: CHIME}),
                              (0, {1: WARNING, 2: WARNING, 3: CRITICAL, 4: CHIME, 5: CHIME})):
            for code in range(0, 7):
                with self.subTest(typed=typed, code=code):
                    self.assertEqual(self.lib.alert_sounds_test_sound(typed, code), expect.get(code, NONE))


class ButtonSequence(unittest.TestCase):
    """The button's gestures (button_seq.c, PROD_SPEC section 7) at the alerts task's 10-ms ticks."""
    DOUBLE, OFF_ARMED, OFF, WIPE, SINGLE, TEST = 1, 2, 3, 4, 5, 6

    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_library()))
        lib.button_seq_init.argtypes = [ctypes.c_void_p]
        lib.button_seq_update.argtypes = [ctypes.c_void_p, ctypes.c_int, U32]
        lib.button_seq_update.restype = ctypes.c_int
        cls.lib = lib

    def run_presses(self, presses, until, start=1000, released_first=True):
        """presses: (down_ms, up_ms) relative to start; the (time, event) list.  released_first: one released tick before
        start (the button idle at boot), else the first tick is the first level seen."""
        st = ctypes.create_string_buffer(64)
        self.lib.button_seq_init(st)
        if released_first:
            self.assertEqual(self.lib.button_seq_update(st, 0, (start - TICK) % 2 ** 32), 0)
        out = []
        for t in range(0, until, TICK):
            level = any(a <= t < b for a, b in presses)
            e = self.lib.button_seq_update(st, int(level), (start + t) % 2 ** 32)
            if e:
                out.append((t, e))
        return out

    def test_a_single_press_is_reported_when_its_sequence_ends(self):
        self.assertEqual(self.run_presses([(0, 150)], 3000), [(650, self.SINGLE)])      # 500 ms after the release, once
        self.assertEqual(self.run_presses([(0, 700)], 3000), [(1200, self.SINGLE)])     # a slow tap is still one
        self.assertEqual(self.run_presses([(0, 1500)], 4000), [])                       # a medium press: nothing
        self.assertEqual(self.run_presses([(0, 100), (300, 1500)], 4000), [])           # a tap ended by a medium press: nothing
        self.assertEqual(self.run_presses([(0, 100), (300, 4000)], 7000),               # a tap, then a hold: no single
                         [(3300, self.OFF_ARMED), (4000, self.OFF)])

    def test_a_double_press_opens_the_pairing_window(self):
        self.assertEqual(self.run_presses([(0, 100), (300, 400)], 3000), [(900, self.DOUBLE)])   # 500 ms after the release
        self.assertEqual(self.run_presses([(0, 100), (300, 400), (600, 700)], 3000), [(1200, self.DOUBLE)])   # more: once
        self.assertEqual(self.run_presses([(0, 700), (1100, 1800)], 4000), [(2300, self.DOUBLE)])   # slow taps still count

    @staticmethod
    def taps(n, gap=200, down=100):
        return [(k * (down + gap), k * (down + gap) + down) for k in range(n)]

    def test_five_presses_turn_on_test_mode(self):
        last = lambda n: self.taps(n)[-1][1]
        for n in (2, 3, 4):                                                     # 2-4 presses: the pairing window
            self.assertEqual(self.run_presses(self.taps(n), 4000), [(last(n) + 500, self.DOUBLE)], n)
        for n in (5, 6, 9):                                                     # 5 or more: test mode, once
            self.assertEqual(self.run_presses(self.taps(n), 6000), [(last(n) + 500, self.TEST)], n)
        self.assertEqual(self.run_presses(self.taps(5, gap=450), 6000), [(self.taps(5, gap=450)[-1][1] + 500, self.TEST)])
        # a gap of 500 ms or more splits them: a double press, then three presses (another double press)
        split = self.taps(2) + [(a + 1000, b + 1000) for a, b in self.taps(3)]
        self.assertEqual(self.run_presses(split, 4000), [(900, self.DOUBLE), (1000 + last(3) + 500, self.DOUBLE)])
        # a medium press among them ends the sequence; a hold after four taps turns off, never test mode
        self.assertEqual(self.run_presses(self.taps(4) + [(1200, 2400)], 5000), [])
        self.assertEqual(self.run_presses(self.taps(5)[:4] + [(1200, 5000)], 7000), [(4200, self.OFF_ARMED), (5000, self.OFF)])

    def test_presses_too_far_apart_are_two_single_presses(self):
        self.assertEqual(self.run_presses([(0, 100), (700, 800)], 3000), [(600, self.SINGLE), (1300, self.SINGLE)])   # 600-ms gap
        self.assertEqual(self.run_presses([(0, 900), (1100, 1200)], 3000), [(1700, self.SINGLE)])   # the first is not a tap

    def test_hold_3s_then_release_turns_off(self):
        self.assertEqual(self.run_presses([(0, 4000)], 6000), [(3000, self.OFF_ARMED), (4000, self.OFF)])
        self.assertEqual(self.run_presses([(0, 2900)], 5000), [])                        # let go before 3 s: nothing
        # taps before the hold count for nothing; no pairing window after it
        self.assertEqual(self.run_presses([(0, 100), (300, 4000)], 7000), [(3300, self.OFF_ARMED), (4000, self.OFF)])

    def test_hold_10s_forgets_every_phone_and_does_not_turn_off(self):
        self.assertEqual(self.run_presses([(0, 12000)], 14000), [(3000, self.OFF_ARMED), (10000, self.WIPE)])
        self.assertEqual(self.run_presses([(0, 30000)], 31000), [(3000, self.OFF_ARMED), (10000, self.WIPE)])   # once

    def test_a_press_down_at_boot_is_ignored_until_released(self):
        # the press that turned it on, held on: no turn-off, no wipe, whatever its length
        self.assertEqual(self.run_presses([(0, 12000)], 14000, released_first=False), [])
        # then the button works as usual
        self.assertEqual(self.run_presses([(0, 5000), (6000, 6100), (6300, 6400)], 8000, released_first=False),
                         [(6900, self.DOUBLE)])
        self.assertEqual(self.run_presses([(0, 5000), (6000, 6100)], 8000, released_first=False), [(6600, self.SINGLE)])

    def test_every_gesture_ends(self):
        """No stuck state: after any press pattern and a quiet second, a double press opens the window."""
        patterns = [[(0, 100)], [(0, 1500)], [(0, 4000)], [(0, 12000)], [(0, 100), (300, 400)], [(0, 100), (300, 4000)]]
        for presses in patterns:
            end = max(b for _, b in presses) + 1000
            got = self.run_presses(presses + [(end, end + 100), (end + 300, end + 400)], end + 2000)
            with self.subTest(presses=presses):
                self.assertEqual(got[-1], (end + 900, self.DOUBLE))

    def test_uptime_wrap(self):
        self.assertEqual(self.run_presses([(0, 100), (300, 400)], 2000, start=2 ** 32 - 500), [(900, self.DOUBLE)])
        self.assertEqual(self.run_presses([(0, 4000)], 5000, start=2 ** 32 - 2000), [(3000, self.OFF_ARMED), (4000, self.OFF)])


class SharedButtonLine(unittest.TestCase):
    """button_shared_update: D1 shares its line with a vision-board pin that reads low while that board is in reset."""

    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_library()))
        lib.button_shared_update.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.button_shared_update.restype = ctypes.c_int
        cls.lib = lib

    def run_levels(self, samples):
        st = ctypes.create_string_buffer(16)
        return [self.lib.button_shared_update(st, raw, rst) for raw, rst in samples]

    def test_a_reset_is_not_a_press(self):
        # a 100-ms reset pulse, the line low through it and for 180 ms after it (the vision board booting)
        samples = [(0, 0)] * 5 + [(1, 1)] * 10 + [(1, 0)] * 18 + [(0, 0)] * 5
        self.assertEqual(set(self.run_levels(samples)), {0})

    def test_presses_pass_when_no_reset(self):
        samples = [(0, 0), (1, 0), (1, 0), (0, 0), (1, 0)]
        self.assertEqual(self.run_levels(samples), [0, 1, 1, 0, 1])

    def test_a_press_after_the_line_was_let_go_counts_again(self):
        samples = [(1, 1)] * 3 + [(1, 0)] * 3 + [(0, 0)] + [(1, 0)] * 3
        self.assertEqual(self.run_levels(samples), [0] * 7 + [1] * 3)

    def test_a_hold_through_a_reset_reads_released(self):
        # held, a reset comes, still held after it: released from the reset on, until let go and pressed again (fail-safe:
        # a vision board that never lets the line go cannot hold the button down for the 10-s forget)
        samples = [(1, 0)] * 3 + [(1, 1)] * 3 + [(1, 0)] * 2000 + [(0, 0)] + [(1, 0)]
        out = self.run_levels(samples)
        self.assertEqual(out[:3], [1, 1, 1])
        self.assertEqual(set(out[3:-1]), {0})
        self.assertEqual(out[-1], 1)


class StatusLed(unittest.TestCase):
    """The status LED's patterns (led_pattern.c): brightness per mille over time."""
    (BOOT, NO_FACE, CALIBRATING, MONITORING, LIMITED, OVERHEAT, ALERT, SLEEP, ERROR, IDENTIFY, PAIRING, AIMING, PAIRED,
     OFF_ARMED, POWER_OFF, COUNT) = range(16)
    OFF_, DIM, MED, BRIGHT = 0, 25, 250, 1000

    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_library()))
        lib.led_level.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
        lib.led_level.restype = U32
        cls.lib = lib

    def levels(self, mode, ms=6000, left=None):
        return [self.lib.led_level(mode, t, (left - t) if left is not None else 0) for t in range(0, ms, TICK)]

    def test_the_requested_patterns(self):
        boot = self.levels(self.BOOT)
        self.assertEqual(set(boot), {self.OFF_, self.MED})                     # booting: slow blink, medium
        self.assertEqual(boot[:60].count(self.MED), 60)                        # 600 ms on, 600 off
        self.assertEqual(set(self.levels(self.MONITORING)), {self.DIM})        # monitoring well: solid dim
        for mode in (self.CALIBRATING, self.NO_FACE, self.LIMITED):            # every state on the road: the same steady dim
            self.assertEqual(set(self.levels(mode)), {self.DIM})
        alert = self.levels(self.ALERT, 1000)
        self.assertEqual(set(alert), {self.OFF_, self.BRIGHT})                 # alert: bright fast blink, 5 Hz
        self.assertEqual(sum(1 for a, b in zip(alert, alert[1:]) if b > a), 4)
        pairing = self.levels(self.PAIRING, 2000)                              # pairing: fading dim <-> bright
        self.assertEqual(min(pairing), self.DIM)
        self.assertEqual(max(pairing), self.BRIGHT)
        self.assertGreater(len(set(pairing)), 50)                              # a fade, not a blink
        paired = self.levels(self.PAIRED, 1000, left=640)                      # paired / connected: 4 fast bright blinks
        self.assertEqual(set(paired), {self.OFF_, self.BRIGHT})
        self.assertEqual(sum(1 for a, b in zip([0] + paired, paired) if b > a), 4)
        self.assertEqual(paired[64:], [0] * (len(paired) - 64))

    def test_every_mode_stays_in_range(self):
        for mode in range(self.COUNT + 1):
            with self.subTest(mode=mode):
                for t in (-5000, 0, 1, 999, 123456789, 2 ** 40):
                    for left in (-1, 0, 1, 400, 800, 5000):
                        self.assertLessEqual(self.lib.led_level(mode, t, left), self.BRIGHT)
        self.assertEqual(set(self.levels(self.SLEEP)), {0})
        self.assertEqual(set(self.levels(self.COUNT)), {0})

    def test_power_off_fades_out(self):
        fade = self.levels(self.POWER_OFF, 1000, left=800)
        self.assertEqual(fade[0], self.BRIGHT)
        self.assertTrue(all(b <= a for a, b in zip(fade, fade[1:])))
        self.assertEqual(fade[80:], [0] * (len(fade) - 80))
        self.assertEqual(set(self.levels(self.OFF_ARMED)), {0})   # dark at once: the 3-s hold reached


class TripLogColumns(unittest.TestCase):
    """main/trip_log.c writes every dms_input_t field the engine reads, under dms/legacy/features.py FIELDS'
    names and in their order, so a device features.csv replays through the Python engine
    (tools/replay_csv.py) with nothing missing."""

    def test_columns_match_engine_fields(self):
        import re
        from dms.legacy.features import FIELDS, SIGNATURE_LEN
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


class PairTick(unittest.TestCase):
    """The pairing window's tick (pair_tick.c, PROD_SPEC section 7): every 3 s while a window opened on purpose is open."""
    NONE, BOOT, BUTTON, CONSOLE, COMMAND = 0, 1, 2, 3, 4

    @classmethod
    def setUpClass(cls) -> None:
        lib = ctypes.CDLL(str(build_library()))
        lib.pair_tick_init.argtypes = [ctypes.c_void_p]
        lib.pair_tick_update.argtypes = [ctypes.c_void_p, U32, ctypes.c_int, ctypes.c_int, U32, ctypes.c_int, ctypes.c_int]
        lib.pair_tick_update.restype = ctypes.c_int
        cls.lib = lib

    def run_ticks(self, until, src=2, gen=lambda t: 1, open_=lambda t: True, hold=lambda t: False, busy=lambda t: False,
                  start=1000, step=100):
        st = ctypes.create_string_buffer(32)
        self.lib.pair_tick_init(st)
        out = []
        for t in range(0, until, step):
            if self.lib.pair_tick_update(st, (start + t) % 2 ** 32, int(open_(t)), src, gen(t), int(hold(t)), int(busy(t))):
                out.append(t)
        return out

    def test_every_3s_from_the_opening(self):
        for src in (self.BUTTON, self.CONSOLE, self.COMMAND):
            with self.subTest(src=src):
                self.assertEqual(self.run_ticks(10_000, src=src), [3000, 6000, 9000])

    def test_the_power_on_window_is_silent(self):
        self.assertEqual(self.run_ticks(20_000, src=self.BOOT), [])
        self.assertEqual(self.run_ticks(20_000, src=self.NONE), [])

    def test_stops_when_the_window_closes(self):
        self.assertEqual(self.run_ticks(20_000, open_=lambda t: t < 7000), [3000, 6000])

    def test_silent_while_a_setup_hold_is_live_then_a_full_period(self):
        self.assertEqual(self.run_ticks(15_000, hold=lambda t: 4000 <= t < 8000), [3000, 11_000, 14_000])

    def test_a_busy_buzzer_skips_that_tick(self):
        self.assertEqual(self.run_ticks(10_000, busy=lambda t: 2500 <= t < 3500), [6000, 9000])

    def test_a_reopen_starts_the_period_again(self):
        self.assertEqual(self.run_ticks(12_000, gen=lambda t: 1 if t < 5000 else 2), [3000, 8000, 11_000])

    def test_uptime_wrap(self):
        self.assertEqual(self.run_ticks(7000, start=2 ** 32 - 2000), [3000, 6000])
