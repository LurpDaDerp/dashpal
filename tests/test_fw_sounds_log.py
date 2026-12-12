"""The sound log (main/sound_log.c, alerts.c, the host simulator's SND lines).

- sound_log.c compiled on the host with the real tone tables (buzzer_tones.c, buzzer_pattern.c): every sound has a unique
  name in sound_t order, its tone list is built from buzzer_tone_notes / the active rhythm exactly, long lists are cut
  with a count, and the line format parses.
- The tone tables and rhythms are pinned (a SHA-256 over every sound's tone list at every level, both buzzer types): a
  change to a tone, a rhythm or a level must update the hash here and docs/SOUNDS.md together.
- alerts.c logs a START at every place a player starts a sound and a STOP at every place one ends; every system-sound
  call site in the console names its trigger.
- The simulator (firmware/host/xiao_sim) prints START / STOP lines for the boot blip and the button acknowledgement,
  with outcome muted after "mute"."""
from __future__ import annotations

import ctypes
import hashlib
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
BUILD = ROOT / "firmware/host/build"
SRC = ["sound_log.c", "buzzer_tones.c", "buzzer_pattern.c"]

NAMES = ["NONE", "CHIME", "WARNING", "CRITICAL", "SYSTEM", "BOOT", "TAG_ACK", "TEST", "DISTRACTION", "DROWSY", "DROWSY_CRITICAL",
         "UNSAFE", "DISTRACTION_ONCE", "DROWSY_ONCE", "CAMERA_AIM", "UNSAFE_ONCE", "READY", "TEST_TYPES", "IDENTIFY",
         "PAIRED", "VIEW", "CONNECTED", "PAIR_OPEN", "POWER_ON", "POWER_OFF", "REFUSED", "FORGET", "PAIR_TICK", "PAIR_EXIT",
         "TEST_MODE", "TEST_CALIB"]
LINE_MAX = 640

# SHA-256 of every sound's tone list at every level (passive and active), of the first HASHED_SOUNDS sounds (the button's
# and the connection's sounds after them are checked in tests/test_fw_pure.py): a change here means a tone, a rhythm or a
# level changed (docs/SOUNDS.md lists them)
HASHED_SOUNDS = 21
TONES_SHA256 = "9edc74ce974ddc444beee6e3ed8c86c004f661fcb92c37bb2351b28329c1f508"


class Rec(ctypes.Structure):
    _fields_ = [("ev", ctypes.c_uint8), ("player", ctypes.c_uint8), ("sound", ctypes.c_uint8), ("trig", ctypes.c_uint8),
                ("outcome", ctypes.c_uint8), ("level", ctypes.c_uint8), ("why", ctypes.c_uint8), ("tones", ctypes.c_uint8),
                ("dur_ms", ctypes.c_uint32)]


class Note(ctypes.Structure):
    _fields_ = [("f0", ctypes.c_uint16), ("f1", ctypes.c_uint16), ("ms", ctypes.c_uint16)]


def build_lib() -> ctypes.CDLL:
    lib = BUILD / "libsound_log.so"
    deps = [MAIN / s for s in SRC] + [MAIN / h for h in ("sound_log.h", "buzzer_tones.h", "buzzer_pattern.h", "alerts.h")]
    if not lib.is_file() or lib.stat().st_mtime < max(d.stat().st_mtime for d in deps):
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise unittest.SkipTest("no C compiler")
        BUILD.mkdir(parents=True, exist_ok=True)
        subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", f"-I{MAIN}",
                        *[str(MAIN / s) for s in SRC], "-o", str(lib)], check=True)
    L = ctypes.CDLL(str(lib))
    for fn in ("sound_log_sound_name", "sound_log_trig_name", "sound_log_outcome_name", "sound_log_player_name", "sound_log_why_name"):
        getattr(L, fn).restype = ctypes.c_char_p
        getattr(L, fn).argtypes = [ctypes.c_int]
    L.sound_log_tones.restype = ctypes.c_size_t
    L.sound_log_tones.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    L.sound_log_format.restype = ctypes.c_size_t
    L.sound_log_format.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(Rec)]
    L.sound_log_outcome.argtypes = [ctypes.c_int] * 4
    L.buzzer_tone_notes.restype = ctypes.c_uint32
    L.buzzer_tone_notes.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.POINTER(Note), ctypes.c_uint32]
    L.buzzer_tone_levels.restype = ctypes.c_uint32
    return L


class SoundLogPure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L = build_lib()

    def tones(self, s: int, level: int = 0, passive: int = 1, cap: int = LINE_MAX) -> str:
        b = ctypes.create_string_buffer(cap)
        n = self.L.sound_log_tones(s, level, passive, b, cap)
        self.assertEqual(n, len(b.value))
        return b.value.decode()

    def fmt(self, **kw) -> str:
        r = Rec(**kw)
        b = ctypes.create_string_buffer(LINE_MAX)
        self.L.sound_log_format(b, LINE_MAX, ctypes.byref(r))
        return b.value.decode()

    def test_names_follow_sound_t(self):
        hdr = (MAIN / "alerts.h").read_text()
        enum = hdr[hdr.index("typedef enum {"):hdr.index("} sound_t;")]
        order = [m.group(1) for m in re.finditer(r"^\s*SOUND_(\w+)", enum, flags=re.M)]
        self.assertEqual(order[:-1], NAMES)   # the last is SOUND_COUNT
        self.assertEqual([self.L.sound_log_sound_name(i).decode() for i in range(len(NAMES))], NAMES)
        self.assertEqual(self.L.sound_log_sound_name(len(NAMES)), b"?")
        self.assertEqual([self.L.sound_log_outcome_name(i).decode() for i in range(4)],
                         ["played", "muted", "dev-silent", "no-buzzer"])
        self.assertEqual(self.L.sound_log_outcome_name(4), b"?")

    def test_outcome_rules(self):
        o = self.L.sound_log_outcome   # (dev_silent, have_buzzer, muted, exempt)
        self.assertEqual(o(1, 1, 1, 0), 2)
        self.assertEqual(o(0, 0, 0, 0), 3)
        self.assertEqual(o(0, 1, 1, 0), 1)
        self.assertEqual(o(0, 1, 1, 1), 0)   # a test / system sound plays when muted
        self.assertEqual(o(0, 1, 0, 0), 0)

    def expected_passive(self, s: int, level: int) -> list[str]:
        notes = (Note * 256)()
        n = self.L.buzzer_tone_notes(s, level, notes, 256)
        out = []
        for t in notes[:n]:
            out.append(f"rest:{t.ms}ms" if not t.f0 and not t.f1 else f"{t.f0}Hz:{t.ms}ms" if t.f0 == t.f1 else f"{t.f0}-{t.f1}Hz:{t.ms}ms")
        return out

    def test_tone_lists_match_the_tables(self):
        self.assertEqual(self.tones(8), "2100Hz:100ms,rest:100ms,2432Hz:100ms,rest:1500ms")   # DISTRACTION, level 0
        self.assertEqual(self.tones(5), "2093Hz:30ms,3136Hz:30ms")                              # BOOT
        self.assertEqual(self.tones(10, 3), "2800-3900Hz:70ms,rest:60ms,2800-3900Hz:70ms,rest:60ms,2800-3900Hz:70ms,rest:60ms,"
                                            "2800-3900Hz:70ms,rest:60ms")
        self.assertEqual(self.tones(8, passive=0), "on:100ms,off:100ms,on:100ms,off:1500ms")
        self.assertEqual(self.tones(12, passive=0), "on:100ms,off:250ms,on:100ms")             # a one-shot ends at its last beep
        self.assertEqual(self.tones(14), "2378Hz:200ms,rest:200ms,2000Hz:200ms")                # CAMERA_AIM, once
        for s in range(1, len(NAMES)):
            for level in range(max(1, self.L.buzzer_tone_levels(s))):
                exp = self.expected_passive(s, level)
                got = self.tones(s, level, cap=8192)
                with self.subTest(sound=NAMES[s], level=level):
                    self.assertEqual(got, ",".join(exp))

    def test_long_lists_are_cut_with_a_count(self):
        full = self.expected_passive(17, 0)   # TEST_TYPES
        self.assertGreater(len(full), 60)
        got = self.tones(17)
        m = re.fullmatch(r"(.*)\.\.\.\+(\d+)notes", got)
        self.assertIsNotNone(m)
        shown = m.group(1).split(",")
        self.assertEqual(shown, full[:len(shown)])
        self.assertEqual(len(shown) + int(m.group(2)), len(full))
        line = self.fmt(ev=0, player=1, sound=17, trig=6, outcome=0, level=0, why=0, tones=1, dur_ms=0)
        self.assertLess(len(line), LINE_MAX - 1)

    def test_tones_are_unchanged(self):
        h = hashlib.sha256()
        for passive in (1, 0):
            for s in range(1, HASHED_SOUNDS):
                for level in range(4):
                    h.update(f"{passive} {s} {level} {self.tones(s, level, passive, cap=8192)}\n".encode())
        self.assertEqual(h.hexdigest(), TONES_SHA256)

    def test_line_format(self):
        self.assertEqual(self.fmt(ev=0, player=0, sound=8, trig=1, outcome=0, level=0, why=0, tones=1, dur_ms=0),
                         "START DISTRACTION player=cont trig=engine outcome=played level=0 "
                         "tones=2100Hz:100ms,rest:100ms,2432Hz:100ms,rest:1500ms")
        self.assertEqual(self.fmt(ev=1, player=1, sound=5, trig=3, outcome=2, level=0, why=1, tones=1, dur_ms=60),
                         "STOP BOOT player=once trig=boot outcome=dev-silent after_ms=60 why=done")
        self.assertEqual(self.fmt(ev=3, player=0, sound=3, trig=1, outcome=1, level=0, why=0, tones=1, dur_ms=0),
                         "OUTCOME CRITICAL player=cont trig=engine outcome=muted")
        self.assertEqual(self.fmt(ev=4, player=1, sound=1, trig=1, outcome=0, level=0, why=6, tones=1, dur_ms=0),
                         "DROP CHIME player=once trig=engine why=critical-playing")
        self.assertEqual(self.fmt(ev=1, player=1, sound=12, trig=1, outcome=0, level=0, why=2, tones=1, dur_ms=0),
                         "STOP DISTRACTION_ONCE player=once trig=engine outcome=played after_ms=0 why=cut")
        self.assertEqual([self.L.sound_log_trig_name(i).decode() for i in range(4)], ["unknown", "engine", "calib", "boot"])


def function_body(src: str, head: str) -> str:
    i = src.index(head)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[j:k + 1]
    raise AssertionError(head)


class SoundLogSources(unittest.TestCase):
    def test_every_player_start_and_end_is_logged(self):
        src = re.sub(r"/\*.*?\*/", "", (MAIN / "alerts.c").read_text(), flags=re.S)
        task = function_body(src, "static void alerts_task(")
        lines = task.splitlines()
        starts = [i for i, ln in enumerate(lines) if re.search(r"buzzer_player_start\(&(cont|once|sys), (?!SOUND_NONE)", ln)]
        self.assertEqual(len(starts), 3)
        for i in starts:
            self.assertTrue(any("track_start(" in ln for ln in lines[i:i + 3]), lines[i])
        # natural ends (the player clears .sound) and the cut, each followed by its STOP
        self.assertRegex(task, r"once\.sound = SOUND_NONE;\s*track_stop\(&to, SND_PL_ONCE, SND_WHY_CUT")
        self.assertRegex(task, r"if \(once\.sound == SOUND_NONE\) track_stop\(&to, SND_PL_ONCE, SND_WHY_DONE")
        self.assertRegex(task, r"if \(sys\.sound == SOUND_NONE\) track_stop\(&ts, SND_PL_SYS, SND_WHY_DONE")
        self.assertRegex(task, r"track_stop\(&tc, SND_PL_CONT, want == SOUND_NONE \? SND_WHY_STOPPED : SND_WHY_REPLACED")
        self.assertIn("SND_WHY_STALE", task)
        self.assertIn("SND_WHY_CRITICAL_STARTED", task)
        self.assertIn("SND_WHY_IDENTIFY_CRITICAL", task)
        po = function_body(src, "static void play_once(")
        self.assertIn("SND_WHY_CRITICAL_PLAYING", po)
        self.assertIn("SND_WHY_QUEUE_FULL", po)
        # the log is formatted outside the 100 Hz task
        self.assertNotIn("ESP_LOG", task)
        self.assertIn("alerts_log_drain();", (MAIN / "main.cpp").read_text())

    def test_console_names_its_triggers(self):
        src = (MAIN / "serial_io.c").read_text()
        for trig in ("SND_TRIG_CONSOLE_BLE_PAIR", "SND_TRIG_CONSOLE_BLE_UNPAIR"):   # named just before the sound plays
            self.assertIn(f"alerts_next_system_trig({trig});\n                    alerts_play_system(SOUND_SYSTEM);", src)
        self.assertEqual(src.count("alerts_play_system(SOUND_SYSTEM);"), 2)
        al = (MAIN / "alerts.c").read_text()
        body = al[al.index("void alerts_play_system(sound_t s)"):]
        self.assertIn("s == SOUND_SYSTEM && s_next_sys_trig != SND_TRIG_UNKNOWN", body[:body.index("\n}\n")])
        main = (MAIN / "main.cpp").read_text()
        body = function_body(main, "static void app_sound_set(")
        self.assertLess(body.index("ble_gatt_on_sound("), body.index("alerts_play_engine_once(once[i]);"))
        self.assertNotIn("alerts_play_once(", body)                     # every engine one-shot is logged as trig=engine
        al_body = function_body(al, "void alerts_play_engine_once(sound_t s)")
        self.assertIn("play_once(s, engine_trig(s));", al_body)

    def test_mute_semantics_unchanged(self):
        src = re.sub(r"/\*.*?\*/", "", (MAIN / "alerts.c").read_text(), flags=re.S)
        task = function_body(src, "static void alerts_task(")
        self.assertIn("if (s_muted) beep = 0;", task)
        self.assertNotRegex(task, r"\bgated?\b")                         # no Bluetooth gate holds a sound silent
        self.assertIn("if (!test && s_muted) ob = 0;", task)
        self.assertRegex(task, r"if \(sys\.sound != SOUND_NONE\) \{\s*beep = sound_tick\(&sys, drive\);")


class SimSoundLog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests import xiao_sim_harness as h
        h.build()
        cls.exe = h.BUILD / "xiao_sim"

    def run_sim(self, lines: list[str]) -> list[str]:
        p = subprocess.run([str(self.exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=60)
        return [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("SND ")]

    def test_boot_button_and_mute(self):
        out = self.run_sim(["T 2000", "BTN hold", "T 4000", "CMD mute", "T 4200", "BTN hold", "T 6000"])
        self.assertEqual(out[0], "START BOOT player=once trig=boot outcome=played level=0 tones=2093Hz:30ms,3136Hz:30ms")
        self.assertEqual(out[1], "STOP BOOT player=once trig=boot outcome=played after_ms=60 why=done")
        cue = ["START POWER_OFF player=sys trig=power outcome=played level=0 "
               "tones=3136Hz:120ms,rest:40ms,2637Hz:120ms,rest:40ms,2093Hz:300ms",
               "STOP POWER_OFF player=sys trig=power outcome=played after_ms=620 why=done"]
        offs = [ln for ln in out if " POWER_OFF " in ln]
        self.assertEqual(offs, cue * 2)   # the 3-s hold's turn-off cue: heard also when muted
        for ln in out:
            self.assertRegex(ln, r"^(START|STOP|OUTCOME|LEVEL|DROP) [A-Z_]+ player=(cont|once|sys) trig=[a-z-]+ ")


if __name__ == "__main__":
    unittest.main()
