"""The buzzer's sound design (docs/SOUNDS.md) on the host: the volume and its mapping to the PWM duty, the critical alerts'
floor, each sound's loudness class, the fades, the severity order of every sound by the measure docs/SOUNDS.md states
(pulses heard in the first 5 s, pulse spacing, pitch, drive level), every sound inside its slot, the console's audition
command, and the development build that never drives the pin.  The library is main/buzzer_tones.c, buzzer_pattern.c and
sound_log.c, built by tests/test_fw_sounds_log.py."""
from __future__ import annotations

import ctypes
import json
import math
import re
import unittest
from pathlib import Path

from tests.test_fw_sounds_log import NAMES, Note, build_lib, function_body

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
S = {n: i for i, n in enumerate(NAMES)}
TICK = 10
DEFAULT_VOLUME = 70                       # BUZZER_VOLUME_DEFAULT
NO_FLOOR = -99                            # BUZZER_NO_FLOOR
CRITICAL_STEP_MS, WARNING_STEP_MS = 2000, 4000


class Player(ctypes.Structure):
    _fields_ = [("sound", ctypes.c_int), ("loop", ctypes.c_int), ("step", ctypes.c_uint32), ("step_ms", ctypes.c_uint32),
                ("total_ms", ctypes.c_uint32), ("level", ctypes.c_uint32)]


def app_define(name: str) -> int:
    m = re.search(rf"#define {name} (\d+)", (MAIN / "app_config.h").read_text())
    assert m, name
    return int(m.group(1))


class SoundDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        L = build_lib()
        L.buzzer_volume_db.argtypes = [ctypes.c_int]
        L.buzzer_volume_db.restype = ctypes.c_int
        L.buzzer_duty_q16.argtypes = [ctypes.c_int]
        L.buzzer_duty_q16.restype = ctypes.c_uint32
        L.buzzer_tone_db.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_int]
        L.buzzer_tone_db.restype = ctypes.c_int
        for fn in ("buzzer_tone_gain_db", "buzzer_tone_floor_db", "buzzer_tone_soft"):
            getattr(L, fn).argtypes = [ctypes.c_int, ctypes.c_uint32]
            getattr(L, fn).restype = ctypes.c_int
        for fn in ("buzzer_tone_ms", "buzzer_tone_levels", "buzzer_tone_level_ms", "buzzer_pattern_ms"):
            getattr(L, fn).argtypes = [ctypes.c_int]
            getattr(L, fn).restype = ctypes.c_uint32
        L.buzzer_player_start.argtypes = [ctypes.POINTER(Player), ctypes.c_int, ctypes.c_int]
        L.buzzer_player_start.restype = None
        L.buzzer_tone_tick.argtypes = [ctypes.POINTER(Player), ctypes.c_uint32]
        L.buzzer_tone_tick.restype = ctypes.c_uint32
        L.buzzer_tone_tick_vol.argtypes = [ctypes.POINTER(Player), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.buzzer_tone_tick_vol.restype = ctypes.c_uint32
        L.alerts_sound_is_continuous.argtypes = [ctypes.c_int]
        L.alerts_sound_is_continuous.restype = ctypes.c_bool
        L.alerts_sound_is_critical.argtypes = [ctypes.c_int]
        L.alerts_sound_is_critical.restype = ctypes.c_bool
        L.sound_log_sound_find.argtypes = [ctypes.c_char_p]
        L.sound_log_sound_find.restype = ctypes.c_int
        L.sound_log_describe.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        L.sound_log_describe.restype = ctypes.c_size_t
        cls.L = L

    # --- helpers ---------------------------------------------------------------------------------------------------
    def notes(self, s: int, level: int = 0) -> list[tuple[int, int, int]]:
        buf = (Note * 256)()
        n = self.L.buzzer_tone_notes(s, level, buf, 256)
        return [(t.f0, t.f1, t.ms) for t in buf[:n]]

    def onsets(self, s: int, level: int, window_ms: int = 5000) -> list[int]:
        """Pulse onsets (ms) in the first window_ms of a sound held at one level (a one-shot: its single pass)."""
        notes = self.notes(s, level)
        if not self.L.alerts_sound_is_continuous(s):
            while notes and not notes[-1][0]:
                notes.pop()
        out, t, prev_on = [], 0, False
        while t < window_ms:
            for f0, _, ms in notes:
                if f0 and not prev_on and t < window_ms:
                    out.append(t)
                prev_on = bool(f0)
                t += ms
            if not self.L.alerts_sound_is_continuous(s):
                break
        return out

    def spacing(self, s: int, level: int = 0) -> float:
        """The closest onset-to-onset spacing of two pulses (the fastest pulse rate the sound has), ms."""
        o = self.onsets(s, level)
        return min((b - a for a, b in zip(o, o[1:])), default=math.inf)

    def played_ms(self, s: int) -> int:
        """How long a one-shot sounds: its pass up to its last sounding note."""
        notes = self.notes(s)
        while notes and not notes[-1][0]:
            notes.pop()
        return sum(ms for _, _, ms in notes)

    def pitch(self, s: int, level: int = 0) -> float:
        c = [(f0 + f1) / 2 for f0, f1, _ in self.notes(s, level) if f0]
        return sum(c) / len(c)

    def ticks_of(self, s: int, ms: int, volume: int, loop: bool = False, level: int = 0) -> list[tuple[int, int]]:
        """(Hz, dB) of every 10-ms tick."""
        p = Player()
        self.L.buzzer_player_start(ctypes.byref(p), s, int(loop))
        p.level = level
        db = ctypes.c_int()
        out = []
        for _ in range(ms // TICK):
            hz = self.L.buzzer_tone_tick_vol(ctypes.byref(p), TICK, volume, ctypes.byref(db))
            out.append((hz, db.value))
        return out

    # --- the volume and the duty -----------------------------------------------------------------------------------
    def test_volume_mapping(self):
        vdb = self.L.buzzer_volume_db
        self.assertEqual([vdb(v) for v in (100, 70, 50, 0)], [0, -6, -10, -20])
        self.assertEqual(vdb(-5), -20)
        self.assertEqual(vdb(250), 0)
        steps = [vdb(v) for v in range(0, 101)]
        self.assertEqual(steps, sorted(steps))                                 # louder with every step up
        src = (MAIN / "buzzer_tones.h").read_text()
        self.assertIn(f"#define BUZZER_VOLUME_DEFAULT {DEFAULT_VOLUME}", src)

    def test_duty_mapping(self):
        q = lambda db: self.L.buzzer_duty_q16(db) / 65536.0
        self.assertEqual(self.L.buzzer_duty_q16(0), 32768)                      # full drive: the 50 % wave
        self.assertAlmostEqual(q(-6), 1 / 6, delta=0.001)
        # levels between 0 and -6 dB are not used: rounded to 0 dB or to -6 dB
        self.assertEqual([self.L.buzzer_duty_q16(d) for d in (-1, -2)], [32768] * 2)
        self.assertEqual({self.L.buzzer_duty_q16(d) for d in (-3, -4, -5, -6)}, {self.L.buzzer_duty_q16(-6)})
        prev = None
        for db in range(-6, -41, -1):
            d = q(db)
            self.assertAlmostEqual(20 * math.log10(math.sin(math.pi * d)), db, delta=0.05)   # its fundamental
            if prev is not None:
                self.assertLess(d, prev)
                # at duty 1/6 and below the 1st, 2nd and 3rd harmonics all fall with the duty: a quieter level is
                # quieter on any buzzer, whichever harmonic its resonance favours
                for n in (1, 2, 3):
                    self.assertLess(abs(math.sin(n * math.pi * d)), abs(math.sin(n * math.pi * prev)) + 1e-12)
            prev = d
        self.assertEqual(self.L.buzzer_duty_q16(-90), self.L.buzzer_duty_q16(-40))
        # the 10-bit LEDC duty of the quietest note level is still a pulse
        self.assertGreaterEqual(round(q(-30) * 1024), 10)

    # --- loudness classes, floors, the default ---------------------------------------------------------------------
    def db(self, name: str, level: int = 0, volume: int = DEFAULT_VOLUME) -> int:
        return self.L.buzzer_tone_db(S[name], level, volume)

    def test_critical_floor(self):
        for name in ("CRITICAL", "DROWSY_CRITICAL"):
            s = S[name]
            self.assertTrue(self.L.alerts_sound_is_critical(s))
            self.assertEqual([self.L.buzzer_tone_floor_db(s, lv) for lv in range(4)], [-6, -6, 0, 0])
            for volume in range(0, 101):
                with self.subTest(name=name, volume=volume):
                    got = [self.L.buzzer_tone_db(s, lv, volume) for lv in range(4)]
                    self.assertEqual(got[2:], [0, 0])                            # full drive from the third level
                    self.assertTrue(all(g >= -6 for g in got))                   # never below the floor
                    self.assertEqual(got, sorted(got))                           # rising with the level
            self.assertEqual([self.L.buzzer_tone_db(s, lv, 0) for lv in range(4)], [-6, -6, 0, 0])
            self.assertEqual([self.L.buzzer_tone_db(s, lv, 100) for lv in range(4)], [0, 0, 0, 0])   # = the 50 % wave
            self.assertFalse(self.L.buzzer_tone_soft(s, 0))                      # hard edges

    def test_warning_floor(self):
        for name in ("DISTRACTION", "DROWSY", "UNSAFE", "WARNING"):
            s = S[name]
            self.assertEqual(self.L.buzzer_tone_levels(s), 3)
            self.assertEqual(self.L.buzzer_tone_level_ms(s), WARNING_STEP_MS)
            self.assertEqual([self.L.buzzer_tone_db(s, lv, 0) for lv in range(3)], [-12, -9, -6])
            self.assertEqual([self.L.buzzer_tone_db(s, lv, DEFAULT_VOLUME) for lv in range(3)], [-10, -8, -6])

    def test_per_sound_levels(self):
        expect_default = {   # dB re today's 50 % wave at the default volume
            "PAIR_TICK": -20, "BOOT": -14, "TAG_ACK": -14, "READY": -14, "SYSTEM": -14, "VIEW": -14, "CONNECTED": -14,
            "PAIR_OPEN": -14, "PAIR_EXIT": -14, "POWER_ON": -14, "POWER_OFF": -14,
            "IDENTIFY": -10, "PAIRED": -10, "REFUSED": -10, "FORGET": -10, "TEST_MODE": -10, "TEST_CALIB": -10,
            "CHIME": -12, "DISTRACTION_ONCE": -12, "DROWSY_ONCE": -12, "NO_FACE_ONCE": -12, "UNSAFE_ONCE": -12,
            "NO_FACE": -12,
        }
        for name, want in expect_default.items():
            with self.subTest(name=name):
                self.assertEqual(self.db(name), want)
                self.assertTrue(self.L.buzzer_tone_soft(S[name], 0))
        # every sound that is not a critical alert is at least 6 dB below today's drive at the default; the everyday
        # sounds (boot, the button's, the pairing tick, paired, the advisories) at least 10 dB below
        for i, name in enumerate(NAMES[1:], 1):
            if self.L.alerts_sound_is_critical(i) or name in ("TEST", "TEST_TYPES"):
                continue
            for lv in range(self.L.buzzer_tone_levels(i)):
                self.assertLessEqual(self.L.buzzer_tone_db(i, lv, DEFAULT_VOLUME), -6, (name, lv))
        for name in expect_default:
            self.assertLessEqual(self.db(name), -10, name)
        # the order of the classes holds at every volume
        order = ["PAIR_TICK", "BOOT", "CHIME", ("DISTRACTION", 0), ("DISTRACTION", 1), ("DISTRACTION", 2),
                 ("DROWSY_CRITICAL", 0), ("DROWSY_CRITICAL", 2)]
        for volume in range(0, 101, 5):
            got = [self.db(*(o if isinstance(o, tuple) else (o, 0)), volume=volume) for o in order]
            self.assertEqual(got, sorted(got), (volume, got))
        # the class gains (dB at volume 100): the pairing tick -14, system sounds -8, notices -4, advisories and the
        # no-face alert -6, warnings -4 / -2 / 0 by level, critical alerts 0
        g = self.L.buzzer_tone_gain_db
        self.assertEqual([g(S[n], 0) for n in ("PAIR_TICK", "BOOT", "PAIRED", "CHIME", "NO_FACE")], [-14, -8, -4, -6, -6])
        self.assertEqual([g(S["DROWSY"], lv) for lv in range(3)], [-4, -2, 0])
        self.assertEqual([g(S["CRITICAL"], lv) for lv in range(4)], [0, 0, 0, 0])
        self.assertEqual([self.L.buzzer_tone_floor_db(S[n], 0) for n in ("BOOT", "CHIME", "NO_FACE")], [NO_FLOOR] * 3)
        # the quietest a sound gets: BUZZER_DB_MIN (-30 dB) at volume 0
        self.assertEqual(self.db("PAIR_TICK", volume=0), -30)

    def test_fades(self):
        """Non-critical notes start and end a step lower when silence is on that side; no tick is louder than the note's
        steady level; critical alerts and full-drive notes do not fade."""
        # the advisory's first pip (100 ms) at the default volume: -12 dB, its first two ticks 12 and 5 dB lower, its last 8 lower
        ticks = self.ticks_of(S["DISTRACTION_ONCE"], 600, DEFAULT_VOLUME)
        first = [db for hz, db in ticks[:10]]
        self.assertEqual(first, [-24, -17, -12, -12, -12, -12, -12, -12, -12, -20])
        # a legato pair (the chime): one fade in at the start, one fade out at the end, none between
        chime = [db for hz, db in self.ticks_of(S["CHIME"], 200, DEFAULT_VOLUME) if hz]
        self.assertEqual(chime[:2], [-20, -12])
        self.assertEqual(chime[-1], -20)
        self.assertEqual(chime[2:-1], [-12] * (len(chime) - 3))
        for name in ("DROWSY_CRITICAL", "CRITICAL"):
            for volume in (0, DEFAULT_VOLUME, 100):
                dbs = {db for hz, db in self.ticks_of(S[name], 12000, volume, loop=True) if hz}
                self.assertTrue(dbs <= {-6, 0}, (name, volume, dbs))
        # a warning at full drive (volume 100, level 2) has no fade (a lower duty may not be quieter than the 50 % wave)
        top = [db for hz, db in self.ticks_of(S["DISTRACTION"], 1800, 100, loop=True, level=2) if hz]
        self.assertEqual(set(top), {0})
        # nothing ever louder than the sound's steady level, at any volume
        for i, name in enumerate(NAMES[1:], 1):
            if name in ("TEST", "TEST_TYPES"):
                continue
            for volume in (0, DEFAULT_VOLUME, 100):
                steady = self.L.buzzer_tone_db(i, 0, volume)
                loop = bool(self.L.alerts_sound_is_continuous(i))
                ms = self.L.buzzer_tone_ms(i) if loop else self.L.buzzer_tone_ms(i) + 100
                for hz, db in self.ticks_of(i, min(ms, 3000), volume, loop=loop):
                    if hz:
                        self.assertLessEqual(db, steady, (name, volume))
        # the plain player (buzzer_tone_tick) plays the same tones
        p, q = Player(), Player()
        self.L.buzzer_player_start(ctypes.byref(p), S["DROWSY_CRITICAL"], 1)
        self.L.buzzer_player_start(ctypes.byref(q), S["DROWSY_CRITICAL"], 1)
        db = ctypes.c_int()
        for _ in range(1200):
            self.assertEqual(self.L.buzzer_tone_tick(ctypes.byref(p), TICK),
                             self.L.buzzer_tone_tick_vol(ctypes.byref(q), TICK, DEFAULT_VOLUME, ctypes.byref(db)))

    # --- severity order --------------------------------------------------------------------------------------------
    def test_escalation_order(self):
        """Each severity step is at least as urgent as the one below by every measure of docs/SOUNDS.md: pulses heard in
        the first 5 s, pulse spacing inside a burst, pitch (within a kind) and drive level (at every volume)."""
        families = {   # advisory, warning (3 levels), critical (4 levels)
            "looking away": ("DISTRACTION_ONCE", "DISTRACTION", "DROWSY_CRITICAL"),
            "drowsy": ("DROWSY_ONCE", "DROWSY", "DROWSY_CRITICAL"),
            "phone use": ("UNSAFE_ONCE", "UNSAFE", "DROWSY_CRITICAL"),
            "tier sounds": ("CHIME", "WARNING", "CRITICAL"),
        }
        for fam, (adv, warn, crit) in families.items():
            steps = [(adv, 0)] + [(warn, lv) for lv in range(3)] + [(crit, lv) for lv in range(4)]
            with self.subTest(family=fam):
                p5 = [len(self.onsets(S[n], lv)) for n, lv in steps]
                self.assertEqual(p5, sorted(p5), p5)
                self.assertLess(p5[0], p5[1])                                     # advisory < warning
                self.assertLess(p5[3], p5[4])                                     # warning < critical
                sp = [self.spacing(S[n], lv) for n, lv in steps]
                self.assertEqual(sp[:4], sorted(sp[:4], reverse=True), sp)       # pulses closer together or as close
                period = [self.L.buzzer_tone_ms(S[crit]) if lv == 0 else sum(ms for _, _, ms in self.notes(S[crit], lv))
                          for lv in range(4)]
                self.assertEqual(period, sorted(period, reverse=True))          # the critical alert speeds up
                if fam != "tier sounds":                                          # same figure: pitch up the warning levels
                    pw = [self.pitch(S[warn], lv) for lv in range(3)]
                    self.assertEqual(pw, sorted(pw))
                    self.assertEqual(self.pitch(S[adv]), self.pitch(S[warn], 0))  # the advisory: the first pitches
                pc = [self.pitch(S[crit], lv) for lv in range(4)]
                self.assertEqual(pc, sorted(pc))
                for volume in range(0, 101, 10):
                    lv_db = [self.L.buzzer_tone_db(S[n], lv, volume) for n, lv in steps]
                    self.assertEqual(lv_db, sorted(lv_db), (volume, lv_db))
        # across kinds (typed sounds): every advisory pulses less than every warning, every warning less than any
        # critical level; and no lower-tier sound has closer pulses than the critical alert
        advisories = ["DISTRACTION_ONCE", "DROWSY_ONCE", "UNSAFE_ONCE", "NO_FACE_ONCE", "CHIME"]
        warnings = [(n, lv) for n in ("DISTRACTION", "DROWSY", "UNSAFE") for lv in range(3)]
        crits = [("DROWSY_CRITICAL", lv) for lv in range(4)]
        a = max(len(self.onsets(S[n], 0)) for n in advisories)
        w = [len(self.onsets(S[n], lv)) for n, lv in warnings]
        c = min(len(self.onsets(S[n], lv)) for n, lv in crits)
        self.assertLess(a, min(w))
        self.assertLess(max(w), c)
        self.assertGreater(min(self.spacing(S[n], lv) for n, lv in warnings + [(x, 0) for x in advisories]),
                           max(self.spacing(S[n], lv) for n, lv in crits))
        # drowsiness above distraction (Euro NCAP): the drowsy warning pulses more and sits higher than looking away
        self.assertGreater(len(self.onsets(S["DROWSY"], 0)), len(self.onsets(S["DISTRACTION"], 0)))
        self.assertGreater(self.pitch(S["DROWSY"]), self.pitch(S["DISTRACTION"]))
        # the no-face alert can last minutes: the sparsest continuous sound, and the lowest
        self.assertLess(len(self.onsets(S["NO_FACE"], 0)), min(w))
        self.assertLess(self.pitch(S["NO_FACE"]), min(self.pitch(S[n]) for n in ("DISTRACTION", "DROWSY", "UNSAFE")))
        # advisories: wide gaps (Patterson: rounded pulses spaced widely do not sound urgent)
        for n in ("DISTRACTION_ONCE", "DROWSY_ONCE", "UNSAFE_ONCE"):
            gaps = [ms for f0, _, ms in self.notes(S[n]) if not f0]
            self.assertTrue(gaps and min(gaps) >= 200, (n, gaps))

    # --- every sound inside its slot ---------------------------------------------------------------------------------
    def test_sounds_fit_their_slots(self):
        for i, name in enumerate(NAMES[1:], 1):
            if not self.L.alerts_sound_is_continuous(i):
                continue
            for lv in range(self.L.buzzer_tone_levels(i)):
                notes = self.notes(i, lv)
                with self.subTest(name=name, level=lv):
                    self.assertEqual(notes[-1][0], 0)                            # a pass ends with silence ...
                    self.assertGreaterEqual(notes[-1][2], 30)
                    step = self.L.buzzer_tone_level_ms(i)
                    if step:                                                     # ... and fits the escalation step
                        self.assertLessEqual(sum(ms for _, _, ms in notes), step)
        self.assertEqual(self.L.buzzer_tone_ms(S["NO_FACE"]), 5000)             # two beeps every 5 s (BLE_PROTOCOL, spec)
        tick_period = int(re.search(r"#define PAIR_TICK_PERIOD_MS (\d+)u", (MAIN / "pair_tick.h").read_text()).group(1))
        self.assertLess(self.L.buzzer_tone_ms(S["PAIR_TICK"]), tick_period // 10)
        self.assertLess(self.L.buzzer_tone_ms(S["POWER_OFF"]), app_define("APP_POWER_OFF_SOUND_WAIT_MS"))
        self.assertLessEqual(self.L.buzzer_tone_ms(S["IDENTIFY"]), 3000)        # the identify LED lasts 3 s (ble_gatt.c)
        self.assertIn("s_identify_until_us = esp_timer_get_time() + 3000000;", (MAIN / "ble_gatt.c").read_text())
        for n in ("CHIME", "DISTRACTION_ONCE", "DROWSY_ONCE", "NO_FACE_ONCE", "UNSAFE_ONCE"):   # an advisory is short
            self.assertLessEqual(self.played_ms(S[n]), 1000, n)

    def test_critical_steps_on_the_buzzer(self):
        """The eyes-closed sound's level steps at the end of the pass after each 2-s mark: 2.88, 4.40 and 6.23 s (PROD_SPEC
        section 4: about 2.9, 4.4 and 6.2 s); its pitch never drops at a step."""
        p = Player()
        self.L.buzzer_player_start(ctypes.byref(p), S["DROWSY_CRITICAL"], 1)
        steps, last = [], 0
        for k in range(800):
            self.L.buzzer_tone_tick(ctypes.byref(p), TICK)
            if p.level != last:
                steps.append(k * TICK)
                last = p.level
        self.assertEqual(steps, [2880, 4400, 6230])

    # --- the console's audition -------------------------------------------------------------------------------------
    def test_sound_names_and_describe(self):
        f = self.L.sound_log_sound_find
        self.assertEqual(f(b"drowsy_critical"), S["DROWSY_CRITICAL"])
        self.assertEqual(f(b"PAIR_TICK"), S["PAIR_TICK"])
        self.assertEqual(f(b"Boot"), S["BOOT"])
        for bad in (b"", b"drowsy_crit", b"drowsy_criticalx", b"nope"):
            self.assertEqual(f(bad), -1, bad)
        buf = ctypes.create_string_buffer(160)
        for i in range(1, len(NAMES)):
            for volume in (0, DEFAULT_VOLUME, 100):
                n = self.L.sound_log_describe(i, volume, buf, 160)
                self.assertLess(n, 159)
                d = json.loads(buf.value.decode())
                levels = self.L.buzzer_tone_levels(i)
                self.assertEqual(d["name"], NAMES[i])
                self.assertEqual(d["levels"], levels)
                self.assertEqual(d["ms"], self.L.buzzer_tone_ms(i))
                self.assertEqual(d["continuous"], int(self.L.alerts_sound_is_continuous(i)))
                self.assertEqual(d["db"], [self.L.buzzer_tone_db(i, lv, volume) for lv in range(levels)])

    def test_console_command_sources(self):
        src = re.sub(r"/\*.*?\*/", "", (MAIN / "alerts.c").read_text(), flags=re.S)
        aud = function_body(src, "int alerts_audition(")
        self.assertIn("if (alerts_sound_busy()) return -1;", aud)               # refused while anything sounds
        self.assertIn("SND_TRIG_CONSOLE_SOUND", aud)
        self.assertIn("s == SOUND_TEST || s == SOUND_TEST_TYPES", aud)
        cmd = function_body(src, "void alerts_sound_command(")
        self.assertIn("alerts_set_volume((int)n);", cmd)
        ser = (MAIN / "serial_io.c").read_text()
        self.assertIn('alerts_sound_command(line[5] ? line + 6 : "");', ser)
        self.assertIn('!strcmp(line, "beep")', ser)                             # beep stays
        # the task takes the level the console asked for, and the START line shows it
        task = function_body(src, "static void alerts_task(")
        self.assertIn("sys.level = slevel;", task)
        self.assertIn("track_start(&ts, SND_PL_SYS, sreq, strig, outcome_now(true, false), slevel, now);", task)
        self.assertEqual((MAIN / "sound_log.c").read_text().count('"console-sound"'), 1)

    def test_volume_defaults_without_a_caller(self):
        """alerts.c applies BUZZER_VOLUME_DEFAULT by itself: nothing has to call alerts_set_volume."""
        src = (MAIN / "alerts.c").read_text()
        self.assertIn("static volatile int s_volume = BUZZER_VOLUME_DEFAULT;", src)
        body = function_body(src, "void alerts_set_volume(")
        self.assertIn("BUZZER_VOLUME_MIN", body)
        self.assertIn("BUZZER_VOLUME_MAX", body)
        self.assertIn("buzzer_tone_tick_vol(p, TICK_MS, s_volume, &db)", src)

    def test_dev_silent_never_drives_the_pin(self):
        """A DASHPAL_DEV_SILENT build compiles none of the pin code: the players, the levels and the log run, pin_out does
        nothing with any of its arguments, and the LEDC driver is not even included."""
        src = (MAIN / "alerts.c").read_text()
        self.assertRegex(src, r'#if !DASHPAL_DEV_SILENT\n#include "driver/ledc.h"\n#endif')
        body = function_body(src, "static void pin_out(")
        silent = body[body.index("#if DASHPAL_DEV_SILENT"):body.index("#else")]
        self.assertIn("(void)drive; (void)beep; (void)tone_hz; (void)tone_duty;", silent)
        self.assertNotIn("tone(", silent)
        self.assertNotIn("buzzer(", silent)
        # every LEDC call sits inside a !DASHPAL_DEV_SILENT block
        depth, inside = 0, []
        for ln in src.splitlines():
            if ln.startswith("#if"):
                inside.append("!DASHPAL_DEV_SILENT" in ln)
            elif ln.startswith("#else") and inside:
                inside[-1] = not inside[-1]
            elif ln.startswith("#endif") and inside:
                inside.pop()
            elif "ledc_" in ln and not ln.lstrip().startswith(("/*", "*")):
                self.assertTrue(any(inside), ln)
        # the tick value carries the level, in both builds: the lowest the level gets (-30 dB, a -12 dB fade under it)
        # fits its 6 bits
        self.assertIn("#define TICK_DB(v) (-(int)(((v) >> 16) & 0x3Fu))", src)
        # the level is computed in both builds (the sound log and the console report it)
        tick = function_body(src, "static uint32_t sound_tick(")
        self.assertNotIn("DASHPAL_DEV_SILENT", tick)


if __name__ == "__main__":
    unittest.main()
