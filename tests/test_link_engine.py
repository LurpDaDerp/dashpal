"""The engine's alert timeline as the phone sees it: the C engine (dms_core) on parity streams, its output through
alert_sounds (the buzzer and phone sound choice) and ble_link (routing, events), exactly as main.cpp's finish_frame
wires them, to one phone that holds the audio lease and acknowledges every routed alert.

Checks the engine 3.3 behaviours that reach the link: the distraction warning's 10-s cap (alerts.warning_max_s) stops
the phone's alert with ALERT_STOP(0) while D4 is still pending; D4 (UNRESPONSIVE detail no_return) reaches the phone as
an EVENT with detail 1 and a new critical alert; a critical alert that stands down because the face has been gone 30 s
with no known speed ends with ALERT_STOP(0) and a log-only EVENT 31 (detail 5 face_gone); at a known 80 km/h it keeps
going; log-only advisories never become an ALERT."""

from __future__ import annotations

import ctypes
import unittest

from dms.config import DmsConfig
from tests.test_c_core_parity import CEngine, Output   # (also puts tests/ on sys.path for parity_streams)
from tests.test_ble_link import CAN_PLAY, DRIVE, Dashcam
from tests.test_fw_pure import build_library as build_fw_pure

GLANCE, DROWSY, WAKE, PHONE, CHIME = 1, 2, 3, 4, 5
UNRESPONSIVE, MONITORING_LIMITED, CRITICAL_STAND_DOWN = 2, 11, 31
SND_WARNING, SND_CRITICAL = 2, 3   # DMS_SOUND_*

_STREAMS: dict | None = None


def stream(name: str):
    global _STREAMS
    if _STREAMS is None:
        from parity_streams import engine_streams
        _STREAMS = dict(engine_streams())
    return _STREAMS[name]


class SoundState(ctypes.Structure):   # alert_sounds_t
    _fields_ = [("typed", ctypes.c_int), ("warn_type", ctypes.c_int), ("fatigue_until", ctypes.c_double),
                ("ready_beep", ctypes.c_int)]


class Run:
    """One stream through engine -> alert_sounds -> ble_link -> phone 1 (lease renewed every 1 s, every routed ALERT
    acknowledged as playing)."""

    def __init__(self, fw, name: str, typed: int = 0) -> None:
        s = stream(name)
        cfg = s.cfg or DmsConfig()
        eng = CEngine(cfg)
        snd = SoundState()
        fw.alert_sounds_init(ctypes.byref(snd), typed, int(cfg.alerts.calib_done_beep))
        d = Dashcam(bonds=1)
        d.connect(1, resume=0)
        d.state(1, flags=CAN_PLAY | DRIVE)
        acked: set[int] = set()
        self.sounds: list[tuple[int, int, int]] = []   # (ms, engine sound, phone code) at every change
        for x in s.frames:
            ms = int(round(x.t * 1000.0))
            if ms // 1000 != d.t // 1000:
                d.t = ms
                d.state(1, flags=CAN_PLAY | DRIVE)
            d.at(ms)
            out: Output = eng.step(x)
            # main.cpp finish_frame: alert_sounds_select, the phone codes, then app_sound_set -> ble_link_on_sound
            cont = ctypes.c_int(0)
            once = (ctypes.c_int * 4)()
            n = fw.alert_sounds_select(ctypes.byref(snd), ctypes.byref(out), cfg.alerts.warning_beeps_s, ctypes.byref(cont), once)
            phone = fw.alert_sounds_phone_cont(ctypes.byref(snd), ctypes.byref(out))
            tier = 3 if out.sound == SND_CRITICAL else 2 if out.sound == SND_WARNING else 0
            level = out.critical_level if out.sound == SND_CRITICAL else 0
            d.sound(phone if cont.value else 0, tier, level, [(once[i], fw.alert_sounds_phone_once(ctypes.byref(out), once[i]))
                                                               for i in range(n)])
            if not self.sounds or self.sounds[-1][1:] != (out.sound, phone):
                self.sounds.append((ms, out.sound, phone))
            for i in range(out.n_events):   # main.cpp ble_event: every engine event while monitoring
                e = out.events[i]
                r = d.L.ble_link_make_event(e.type, e.tier, e.audible, e.detail, e.t, e.t_start, e.value)
                d.L.ble_link_on_event(d.mem, d.t, ctypes.byref(r))
            d.flush()
            for f in d.frames(1, "ALERT"):
                if f["route"] == 1 and f["alert_id"] not in acked:
                    acked.add(f["alert_id"])
                    d.ack(1, f["alert_id"], 1)
        self.d = d

    def frames(self, name: str) -> list[dict]:
        return self.d.frames(1, name)

    def events(self, ev: int) -> list[dict]:
        return [f for f in self.frames("EVENT") if f["ev"] == ev]

    def alert_frames(self) -> list[tuple[int, str, dict]]:
        return [(t, n, f) for t, c, n, f in self.d.sent if c == 1 and n in ("ALERT", "ALERT_STOP")]


class EngineToPhone(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fw = ctypes.CDLL(str(build_fw_pure()))
        fw.alert_sounds_init.argtypes = [ctypes.POINTER(SoundState), ctypes.c_int, ctypes.c_int]
        fw.alert_sounds_init.restype = None
        fw.alert_sounds_select.argtypes = [ctypes.POINTER(SoundState), ctypes.POINTER(Output), ctypes.c_double,
                                           ctypes.POINTER(ctypes.c_int), ctypes.c_int * 4]
        fw.alert_sounds_select.restype = ctypes.c_int
        fw.alert_sounds_phone_cont.argtypes = [ctypes.POINTER(SoundState), ctypes.POINTER(Output)]
        fw.alert_sounds_phone_cont.restype = ctypes.c_int
        fw.alert_sounds_phone_once.argtypes = [ctypes.POINTER(Output), ctypes.c_int]
        fw.alert_sounds_phone_once.restype = ctypes.c_int
        cls.fw = fw

    def no_chime_alerts(self, run: Run) -> None:
        self.assertEqual([f for f in run.frames("ALERT") if f["sound"] in (CHIME, PHONE)], [])

    def test_warning_cap_stops_the_phone_alert_while_d4_is_pending(self):
        """warning_cap (D4 at 30 s): the glance alert sounds 10 s, ALERT_STOP(0), silence, then D4 as a new wake alert."""
        for typed in (0, 1):
            with self.subTest(typed=typed):
                run = Run(self.fw, "warning_cap", typed)
                seq = run.alert_frames()
                glance = [(t, f) for t, n, f in seq if n == "ALERT" and f["sound"] == GLANCE]
                self.assertEqual(len({f["alert_id"] for _, f in glance}), 1)
                t0, g = glance[0]
                self.assertEqual((g["tier"], g["mode"], g["route"]), (2, 1, 1))
                stops = [(t, f) for t, n, f in seq if n == "ALERT_STOP" and f["alert_id"] == g["alert_id"]]
                self.assertEqual(len(stops), 1)
                t_stop, stop = stops[0]
                self.assertEqual(stop["reason"], 0)                                    # cleared, not superseded
                self.assertAlmostEqual((t_stop - t0) / 1000.0, DmsConfig().alerts.warning_max_s, delta=0.05)
                wake = [(t, f) for t, n, f in seq if n == "ALERT" and f["sound"] == WAKE]
                self.assertTrue(wake)
                t_wake, w = wake[0]
                self.assertNotEqual(w["alert_id"], g["alert_id"])
                self.assertEqual((w["tier"], w["route"]), (3, 1))
                self.assertFalse([1 for t, n, f in seq if t_stop < t < t_wake])        # nothing between: D4 was pending
                d4 = run.events(UNRESPONSIVE)
                self.assertEqual(len(d4), 1)
                self.assertEqual((d4[0]["detail"], d4[0]["tier_aud"], d4[0]["dur_ds"]), (1, 0x83, 300))   # no_return, 30 s
                self.assertEqual(d4[0]["t_ms"], t_wake)
                self.assertEqual(seq[-1][1], "ALERT_STOP")                             # the wake alert ends too
                self.assertEqual(seq[-1][2]["reason"], 0)
                self.no_chime_alerts(run)

    def test_d4_after_a_glance_train_reaches_the_phone(self):
        """glance_train (100 km/h, short returns): D4 fires after the warning stopped; the phone gets detail 1."""
        run = Run(self.fw, "glance_train")
        d4 = run.events(UNRESPONSIVE)
        self.assertEqual([(f["detail"], f["tier_aud"]) for f in d4], [(1, 0x83)])
        wake = [f for f in run.frames("ALERT") if f["sound"] == WAKE]
        self.assertTrue(wake and wake[0]["route"] == 1)
        self.assertEqual(wake[0]["uptime_ms"], d4[0]["t_ms"])
        stops = [f for f in run.frames("ALERT_STOP") if f["alert_id"] == wake[0]["alert_id"]]
        self.assertEqual([f["reason"] for f in stops], [0])

    def test_stand_down_without_speed_stops_the_critical(self):
        """face_gone_60_unknown: FACE_LOST, D4, then 30 s after the face went the critical stands down: ALERT_STOP(0) and
        the log-only EVENT 31 face_gone; MONITORING_LIMITED is logged, never an ALERT."""
        run = Run(self.fw, "face_gone_60_unknown")
        seq = run.alert_frames()
        wake = [(t, f) for t, n, f in seq if n == "ALERT" and f["sound"] == WAKE]
        self.assertEqual(len({f["alert_id"] for _, f in wake}), 1)
        wid = wake[0][1]["alert_id"]
        stops = [(t, f) for t, n, f in seq if n == "ALERT_STOP" and f["alert_id"] == wid]
        self.assertEqual([f["reason"] for _, f in stops], [0])
        sd = run.events(CRITICAL_STAND_DOWN)
        self.assertEqual(len(sd), 1)
        self.assertEqual((sd[0]["tier_aud"], sd[0]["detail"], sd[0]["value_x10"], sd[0]["dur_ds"]), (0, 5, 300, 300))
        self.assertEqual(stops[0][0], sd[0]["t_ms"])                                   # the stop at the stand-down
        self.assertFalse([1 for t, n, f in seq if t > stops[0][0]])                     # and nothing after it
        d4 = run.events(UNRESPONSIVE)
        self.assertEqual([(f["detail"], f["tier_aud"]) for f in d4], [(1, 0x83)])      # D4 followed FACE_LOST
        ml = run.events(MONITORING_LIMITED)
        self.assertEqual([f["tier_aud"] for f in ml], [1])                             # tier 1, not audible
        self.no_chime_alerts(run)

    def test_no_stand_down_at_known_speed(self):
        """face_gone_60_known_80: the critical keeps going while the face is gone; it ends when the driver is back."""
        run = Run(self.fw, "face_gone_60_known_80")
        self.assertEqual(run.events(CRITICAL_STAND_DOWN), [])
        seq = run.alert_frames()
        wake = [(t, f) for t, n, f in seq if n == "ALERT" and f["sound"] == WAKE]
        wid = wake[0][1]["alert_id"]
        stops = [(t, f) for t, n, f in seq if n == "ALERT_STOP" and f["alert_id"] == wid]
        self.assertEqual(len(stops), 1)
        self.assertGreater(stops[0][0] - wake[0][0], 50_000)                          # > 50 s: no stand-down at 30 s
        self.no_chime_alerts(run)


if __name__ == "__main__":
    unittest.main()
