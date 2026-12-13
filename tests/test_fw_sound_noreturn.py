"""The buzzer follows the engine's faster level steps for a no-return critical (adapter.critical_step_no_return_s 1.5 s):
alert_sounds_select picks the tier-3 level step when a critical starts (1.5 s if its first audible tier-3 event is
UNRESPONSIVE detail no_return, else 2.0 s) and buzzer_player_start latches it for the playback; both players (on / off
rhythms and passive tones) step their level at the end of the pass after each mark."""
from __future__ import annotations

import ctypes
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.dms_core_host import Output  # noqa: E402
from tests.test_fw_pure import (CRITICAL, DROWSY_CRITICAL, BuzzerPlayer, build_library, event_tiers,  # noqa: E402
                                event_types)

TICK = 10
U32 = ctypes.c_uint32
SND_NONE, SND_WARNING, SND_CRITICAL = 0, 2, 3


class State(ctypes.Structure):
    _fields_ = [("typed", ctypes.c_int), ("warn_type", ctypes.c_int), ("fatigue_until", ctypes.c_double),
                ("ready_beep", ctypes.c_int), ("test_mode", ctypes.c_int), ("crit_on", ctypes.c_int), ("crit_fast", ctypes.c_int)]


class NoReturnSteps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        L = ctypes.CDLL(str(build_library()))
        L.buzzer_player_start.argtypes = [ctypes.POINTER(BuzzerPlayer), ctypes.c_int, ctypes.c_int]
        L.buzzer_player_start.restype = None
        L.buzzer_player_tick.argtypes = [ctypes.POINTER(BuzzerPlayer), U32]
        L.buzzer_tone_tick.argtypes = [ctypes.POINTER(BuzzerPlayer), U32]
        L.buzzer_tone_tick.restype = U32
        L.buzzer_critical_step_set.argtypes = [U32]
        L.buzzer_critical_step_set.restype = None
        L.buzzer_critical_step_ms.restype = U32
        L.alert_sounds_init.argtypes = [ctypes.POINTER(State), ctypes.c_int, ctypes.c_int]
        L.alert_sounds_init.restype = None
        L.alert_sounds_select.argtypes = [ctypes.POINTER(State), ctypes.POINTER(Output), ctypes.c_double, ctypes.POINTER(ctypes.c_int),
                                          ctypes.c_int * 4]
        L.alert_sounds_select.restype = ctypes.c_int
        cls.L = L
        cls.ev = event_types()
        cls.tiers = event_tiers()

    def tearDown(self):
        self.L.buzzer_critical_step_set(0)

    def select(self, st, t, sound, events=()):
        o = Output()
        o.t, o.sound, o.n_events = t, sound, len(events)
        for i, (name, detail) in enumerate(events):
            e = o.events[i]
            e.type, e.tier, e.audible, e.t, e.detail = self.ev[name], self.tiers[self.ev[name]], 1, t, detail.encode()
        cont = ctypes.c_int(-1)
        self.L.alert_sounds_select(ctypes.byref(st), ctypes.byref(o), 5.0, ctypes.byref(cont), (ctypes.c_int * 4)())
        return cont.value

    def level_ups(self, sound, tones, ms=9000):
        """the play times (ms) at which the playback's level went up"""
        p = BuzzerPlayer()
        self.L.buzzer_player_start(ctypes.byref(p), sound, 1)
        ups, last = [], 0
        for k in range(ms // TICK):
            (self.L.buzzer_tone_tick if tones else self.L.buzzer_player_tick)(ctypes.byref(p), TICK)
            if p.level > last:
                ups.append(k * TICK)
                last = p.level
        return ups, p

    def test_select_sets_the_step_when_a_critical_starts(self):
        st = State()
        self.L.alert_sounds_init(ctypes.byref(st), 1, 0)
        self.assertEqual(self.select(st, 1.0, SND_WARNING, [("LONG_GLANCE", "left")]), 8)   # SOUND_DISTRACTION
        self.assertEqual(self.select(st, 3.0, SND_CRITICAL, [("UNRESPONSIVE", "no_return")]), DROWSY_CRITICAL)
        self.assertEqual(self.L.buzzer_critical_step_ms(), 1500)
        # a closure event during that critical changes nothing
        self.select(st, 4.0, SND_CRITICAL, [("MICROSLEEP", "")])
        self.assertEqual(self.L.buzzer_critical_step_ms(), 1500)
        self.select(st, 6.0, SND_NONE)
        # a closure critical: 2 s
        self.select(st, 8.0, SND_CRITICAL, [("MICROSLEEP", "")])
        self.assertEqual(self.L.buzzer_critical_step_ms(), 2000)
        self.select(st, 9.0, SND_NONE)
        self.select(st, 10.0, SND_CRITICAL, [("UNRESPONSIVE", "eyes_closed")])
        self.assertEqual(self.L.buzzer_critical_step_ms(), 2000)
        self.select(st, 11.0, SND_NONE)
        # a muted start (no sound asked for): the step comes from that start's event once the sound is heard
        self.select(st, 12.0, SND_NONE, [("UNRESPONSIVE", "no_return")])
        self.select(st, 12.5, SND_CRITICAL)
        self.assertEqual(self.L.buzzer_critical_step_ms(), 1500)

    def test_players_step_every_1_5_s(self):
        for sound in (DROWSY_CRITICAL, CRITICAL):
            for tones in (False, True):
                with self.subTest(sound=sound, tones=tones):
                    self.L.buzzer_critical_step_set(1500)
                    fast, p = self.level_ups(sound, tones)
                    self.assertEqual(p.level_ms, 1500)
                    self.L.buzzer_critical_step_set(2000)
                    slow, _ = self.level_ups(sound, tones)
                    self.assertEqual(len(fast), 3)
                    self.assertEqual(len(slow), 3)
                    for k, (f, s) in enumerate(zip(fast, slow), start=1):
                        self.assertGreaterEqual(f, 1500 * k)
                        self.assertGreaterEqual(s, 2000 * k)
                        self.assertLessEqual(f, s)
                    # each step lands at the end of the pass after its mark: within one pass of the mark
                    self.assertLess(fast[0] - 1500, 1000)

    def test_other_sounds_take_no_step(self):
        self.L.buzzer_critical_step_set(1500)
        p = BuzzerPlayer()
        self.L.buzzer_player_start(ctypes.byref(p), 8, 1)       # SOUND_DISTRACTION
        self.assertEqual(p.level_ms, 0)


if __name__ == "__main__":
    unittest.main()
