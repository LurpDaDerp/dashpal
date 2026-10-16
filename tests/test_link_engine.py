"""The engine's alert timeline as the phone sees it: the C engine (dms_core) on parity streams, its output through
alert_sounds (the buzzer and phone sound choice) and ble_link (routing, events), exactly as main.cpp's finish_frame
wires them, to one connected phone that can play and acknowledges every routed alert.

Checks the engine 3.3 behaviours that reach the link: the distraction warning's 10-s cap (alerts.warning_max_s) stops
the phone's alert with ALERT_STOP(0) while D4 is still pending; D4 (UNRESPONSIVE detail no_return) reaches the phone as
an EVENT with detail 1 and a new critical alert; log-only advisories never become an ALERT.  The no-face alert: with no
speed a silent EVENT 5 (FACE_LOST) and no ALERT; at a known 80 km/h one ALERT sound 6, routed, the buzzer silent,
ended with ALERT_STOP(0) once the face has been back 1 s or 3 s after the speed is lost; a glance warning hands over to
it with the buzzer silent throughout; a slump escalates to a wake alert that the phone plays (the buzzer silent), and
with the engine's speed and phone_live taken from the link (main.cpp), a slump after the phone's STATEs stopped never
sounds.

And the fatigue alerts (FatigueToPhone): a score >= 60 is an audible tier-2 EVENT and the drowsy sound for 3 s on the
phone (buzzer gated) or on the buzzer when the phone cannot play; 40-59 is a silent EVENT; the clip flags; the RESUME
replay of the fatigue EVENT with its seq."""

from __future__ import annotations

import ctypes
import dataclasses
import math
import unittest

from dms.config import DmsConfig
from tests.test_c_core_parity import CEngine, Output   # (also puts tests/ on sys.path for parity_streams)
from tests.test_ble_link import CAN_PLAY, DRIVE, SPEED_VALID, Dashcam
from tests.test_fw_pure import build_library as build_fw_pure

GLANCE, DROWSY, WAKE, PHONE, CHIME = 1, 2, 3, 4, 5
UNRESPONSIVE, MONITORING_LIMITED, CRITICAL_STAND_DOWN = 2, 11, 31
FATIGUE_DROWSY, FATIGUE_SEVERE, FATIGUE_EARLY = 6, 7, 8   # EVENT ev (docs/BLE_PROTOCOL.md: the EventType order)
NO_FACE = 6                        # ALERT sound 6
FACE_LOST = 5                      # EVENT ev
SND_WARNING, SND_CRITICAL, SND_NO_FACE = 2, 3, 4   # DMS_SOUND_*
BUZ_NONE, BUZ_WARNING, BUZ_DROWSY, BUZ_NO_FACE = 0, 2, 9, 11   # sound_t (alerts.h): the buzzer's continuous sound
ACK_MS = 100   # a phone acknowledgement's round trip (one or two connection intervals)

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
    """One stream through engine -> alert_sounds -> ble_link -> phone 1 (a STATE every 1 s, every routed ALERT
    acknowledged as playing ack_ms after it was sent).  flags: the phone's STATE flags (without CAN_PLAY: it cannot play,
    nothing is routed to it).
    link_ctx: the phone's STATEs carry the stream's speed, the phone stops sending them after states_until_s, and the
    engine's speed and phone_live come from the link (ble_link_context, ble_link_phone_live) as in main.cpp."""

    def __init__(self, fw, name: str, typed: int = 0, flags: int = CAN_PLAY | DRIVE, ack_ms: int = 0,
                 link_ctx: bool = False, states_until_s: float = math.inf) -> None:
        s = stream(name)
        cfg = s.cfg or DmsConfig()
        eng = CEngine(cfg)
        snd = SoundState()
        fw.alert_sounds_init(ctypes.byref(snd), typed, int(cfg.alerts.calib_done_beep))
        d = Dashcam(bonds=1)
        d.connect(1, resume=0)

        def send_state(x) -> None:
            if not link_ctx:
                d.state(1, flags=flags)
            elif x.t <= states_until_s:
                ok = math.isfinite(x.speed_kmh)
                d.state(1, flags=flags | (SPEED_VALID if ok else 0), speed=int(round(x.speed_kmh / 0.036)) if ok else 0)

        send_state(s.frames[0])
        acked: set[int] = set()
        due: list[tuple[int, int]] = []                # (ms, alert_id): acknowledgements on their way back
        self.sounds: list[tuple[int, int, int]] = []   # (ms, engine sound, phone code) at every change
        self.buzzer: list[tuple[int, int, int]] = []   # (ms, buzzer continuous sound_t, link gate: 1 = buzzer silent) at every change
        self.engine_events: list[tuple[int, int, int, int, int, bytes]] = []   # (ms, type, tier, audible, clip, detail)
        for x in s.frames:
            ms = int(round(x.t * 1000.0))
            while due and due[0][0] <= ms:
                t_ack, aid = due.pop(0)
                d.at(max(t_ack, d.t))
                d.ack(1, aid, 1)
            if ms // 1000 != d.t // 1000:
                d.t = ms
                send_state(x)
            d.at(ms)
            if link_ctx:
                speed, _ = d.context()
                x = dataclasses.replace(x, speed_kmh=speed, phone_live=float(d.phone_live()))
            out: Output = eng.step(x)
            # main.cpp finish_frame: alert_sounds_select, the phone codes, then app_sound_set -> ble_link_on_sound
            cont = ctypes.c_int(0)
            once = (ctypes.c_int * 4)()
            n = fw.alert_sounds_select(ctypes.byref(snd), ctypes.byref(out), cfg.alerts.warning_beeps_s, ctypes.byref(cont), once)
            phone = fw.alert_sounds_phone_cont(ctypes.byref(snd), ctypes.byref(out))
            tier = 3 if out.sound == SND_CRITICAL else 2 if out.sound in (SND_WARNING, SND_NO_FACE) else 0
            level = out.critical_level if out.sound == SND_CRITICAL else 0
            d.sound(phone if cont.value else 0, tier, level, [(once[i], fw.alert_sounds_phone_once(ctypes.byref(out), once[i]))
                                                               for i in range(n)])
            if not self.sounds or self.sounds[-1][1:] != (out.sound, phone):
                self.sounds.append((ms, out.sound, phone))
            for i in range(out.n_events):   # main.cpp ble_event: every engine event while monitoring
                e = out.events[i]
                self.engine_events.append((ms, e.type, e.tier, e.audible, e.clip, e.detail))
                r = d.L.ble_link_make_event(e.type, e.tier, e.audible, e.detail, e.t, e.t_start, e.value)
                d.L.ble_link_on_event(d.mem, d.t, ctypes.byref(r))
            d.flush()
            for f in d.frames(1, "ALERT"):
                if f["route"] == 1 and f["alert_id"] not in acked:
                    acked.add(f["alert_id"])
                    if ack_ms:
                        due.append((f["_t"] + ack_ms, f["alert_id"]))
                    else:
                        d.ack(1, f["alert_id"], 1)
            if not self.buzzer or self.buzzer[-1][1:] != (cont.value, d.gate):
                self.buzzer.append((ms, cont.value, d.gate))
        self.d = d

    def frames(self, name: str) -> list[dict]:
        return self.d.frames(1, name)

    def events(self, ev: int) -> list[dict]:
        return [f for f in self.frames("EVENT") if f["ev"] == ev]

    def alert_frames(self) -> list[tuple[int, str, dict]]:
        return [(t, n, f) for t, c, n, f in self.d.sent if c == 1 and n in ("ALERT", "ALERT_STOP")]


class LinkCase(unittest.TestCase):
    """The engine -> alert_sounds -> link libraries for the test classes below (no tests of its own)."""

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


class EngineToPhone(LinkCase):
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

    def test_no_face_without_speed_is_silent(self):
        """face_gone_60_unknown (the speed unknown: no phone speed): one silent EVENT 5 (FACE_LOST), no ALERT, no D4, no
        stand-down; MONITORING_LIMITED is logged, never an ALERT."""
        for typed in (0, 1):
            with self.subTest(typed=typed):
                run = Run(self.fw, "face_gone_60_unknown", typed)
                self.assertEqual(run.alert_frames(), [])
                fl = run.events(FACE_LOST)
                self.assertEqual([f["tier_aud"] for f in fl], [0x02])                  # tier 2, not audible
                self.assertEqual(run.events(UNRESPONSIVE), [])
                self.assertEqual(run.events(CRITICAL_STAND_DOWN), [])
                self.assertEqual([f["tier_aud"] for f in run.events(MONITORING_LIMITED)], [1])
                self.assertTrue(all(cont == BUZ_NONE for _, cont, _ in run.buzzer))

    def no_face_alert(self, run: Run) -> tuple[int, dict, int, dict]:
        """The one sound-6 ALERT (routed, tier 2) and its ALERT_STOP: (t, alert, t_stop, stop)."""
        seq = run.alert_frames()
        nf = [(t, f) for t, n, f in seq if n == "ALERT" and f["sound"] == NO_FACE]
        self.assertEqual(len({f["alert_id"] for _, f in nf}), 1)
        t0, a = nf[0]
        self.assertEqual((a["tier"], a["level"], a["mode"], a["route"]), (2, 0, 1, 1))
        stops = [(t, f) for t, n, f in seq if n == "ALERT_STOP" and f["alert_id"] == a["alert_id"]]
        self.assertEqual(len(stops), 1)
        return t0, a, stops[0][0], stops[0][1]

    def test_no_face_at_known_speed_goes_to_the_phone(self):
        """face_gone_60_known_80: one audible EVENT 5 and one ALERT sound 6 at 4 s, routed (the buzzer gated
        throughout), ALERT_STOP(0) once the face has been back 1 s; no D4, no stand-down."""
        for typed in (0, 1):
            with self.subTest(typed=typed):
                run = Run(self.fw, "face_gone_60_known_80", typed)
                t0, a, t_stop, stop = self.no_face_alert(run)
                self.assertEqual(stop["reason"], 0)
                fl = run.events(FACE_LOST)
                self.assertEqual([(f["tier_aud"], f["t_ms"]) for f in fl], [(0x82, t0)])
                self.assertAlmostEqual(t_stop / 1000.0 - (75.0 + 60.0), 1.0, delta=0.15)
                self.assertEqual(run.frames("ALERT_FALLBACK"), [])
                self.assertTrue(all(gate == 1 for _, cont, gate in run.buzzer if cont == BUZ_NO_FACE))
                self.assertIn(BUZ_NO_FACE, [cont for _, cont, _ in run.buzzer])
                self.assertEqual(run.events(UNRESPONSIVE), [])
                self.assertEqual(run.events(CRITICAL_STAND_DOWN), [])
                self.no_chime_alerts(run)

    def test_no_face_stops_3_s_after_the_speed_is_lost(self):
        """face_gone_60_known_80_then_unknown: the phone stays connected but stops giving a speed 10 s into the absence
        (the drive ended, the fix went bad): ALERT_STOP(0) 3 s later."""
        run = Run(self.fw, "face_gone_60_known_80_then_unknown")
        _, _, t_stop, stop = self.no_face_alert(run)
        self.assertEqual(stop["reason"], 0)
        self.assertAlmostEqual(t_stop / 1000.0 - (75.0 + 10.0), 3.0, delta=0.15)
        self.assertEqual(run.frames("ALERT_FALLBACK"), [])

    def test_glance_then_no_face_with_the_buzzer_silent(self):
        """glance_then_gone: the glance alert plays on the phone alone (never joined); when the face has been out of view
        4 s it is superseded by the no-face alert, gated too: the buzzer never sounds."""
        run = Run(self.fw, "glance_then_gone")
        seq = run.alert_frames()
        glance = [f for t, n, f in seq if n == "ALERT" and f["sound"] == GLANCE]
        self.assertTrue(glance)
        self.assertEqual(glance[0]["route"], 1)
        self.assertEqual(run.frames("ALERT_FALLBACK"), [])
        self.assertTrue(all(gate == 1 for _, cont, gate in run.buzzer if cont != BUZ_NONE))
        t0, a, _, _ = self.no_face_alert(run)
        g_stops = [(t, f["reason"]) for t, n, f in seq if n == "ALERT_STOP" and f["alert_id"] == glance[0]["alert_id"]]
        self.assertEqual(g_stops, [(t0, 1)])                                           # superseded by the no-face alert
        self.assertTrue(all(gate == 1 for _, cont, gate in run.buzzer if cont == BUZ_NO_FACE))
        self.assertEqual(run.events(UNRESPONSIVE), [])

    def test_slump_escalates_to_a_wake_alert(self):
        """slump_quick_drop: the no-face alert at 4 s, then at 9 s UNRESPONSIVE no_return (EVENT detail 1, audible) and a
        wake alert, routed to the phone like every alert: the buzzer silent while the phone plays it."""
        run = Run(self.fw, "slump_quick_drop")
        t0, a, t_stop, stop = self.no_face_alert(run)
        self.assertEqual(stop["reason"], 1)                                            # superseded by the critical
        d4 = run.events(UNRESPONSIVE)
        self.assertEqual([(f["detail"], f["tier_aud"]) for f in d4], [(1, 0x83)])
        wake = [(t, f) for t, n, f in run.alert_frames() if n == "ALERT" and f["sound"] == WAKE]
        self.assertEqual(wake[0][0], d4[0]["t_ms"])
        self.assertAlmostEqual((wake[0][0] - t0) / 1000.0, 5.0, delta=0.15)
        self.assertEqual((wake[0][1]["tier"], wake[0][1]["route"]), (3, 1))
        self.assertTrue(all(gate == 1 for ms, cont, gate in run.buzzer if ms >= wake[0][0] and cont != BUZ_NONE))
        self.assertIn(1, [gate for ms, cont, gate in run.buzzer if ms >= wake[0][0] and cont != BUZ_NONE])
        self.assertEqual(run.frames("ALERT_FALLBACK"), [])

    def test_slump_after_the_phone_stopped_never_sounds(self):
        """slump_phone_stopped through the link as main.cpp wires it: the phone's STATEs (80 km/h) stop and a slump
        follows 2 s later. The link holds the speed 10 s, but the phone is not live 3 s after its last STATE, so the
        engine logs FACE_LOST silent and no slump escalation: no ALERT, no wake alert, the buzzer never sounds."""
        s = stream("slump_phone_stopped")
        t_last = max(x.t for x in s.frames if x.phone_live == 1.0) - 3.0
        run = Run(self.fw, "slump_phone_stopped", link_ctx=True, states_until_s=t_last)
        self.assertEqual([f["tier_aud"] for f in run.events(FACE_LOST)], [0x02])
        self.assertEqual(run.events(UNRESPONSIVE), [])
        self.assertEqual(run.alert_frames(), [])
        self.assertTrue(all(cont == BUZ_NONE or gate == 1 for _, cont, gate in run.buzzer))
        self.assertFalse(any(snd == SND_CRITICAL for _, snd, _ in run.sounds))

    def test_slump_with_the_phone_live_through_the_link_escalates(self):
        """The same stream with the phone's STATEs never stopping: the engine, fed by the link, escalates the slump to
        a wake alert (the control for the test above)."""
        run = Run(self.fw, "slump_phone_stopped", link_ctx=True)
        self.assertEqual([(f["detail"], f["tier_aud"]) for f in run.events(UNRESPONSIVE)], [(1, 0x83)])
        self.assertTrue([f for t, n, f in run.alert_frames() if n == "ALERT" and f["sound"] == WAKE])


class FatigueToPhone(LinkCase):
    """Fatigue alerts end to end (no board): the engine's own fatigue score on drowsy_blinking_15fps (80 s of driving,
    then 0.6-s closures every 2.4 s at 60 km/h: the score passes 40-59 at 120 s and >= 60 at 180 s) and fatigue_early
    (the score stays in 40-59) through alert_sounds and the link.

    >= 60 (FATIGUE_DROWSY, tier 2): an audible EVENT 6, and the drowsy sound for alerts.warning_beeps_s (3 s) - on the
    connected phone (ALERT sound 2 route 1, the buzzer gated), on the buzzer when the phone says it cannot play.
    40-59 (FATIGUE_EARLY, tier 1): logged on purpose and silent - an EVENT 8 that is not audible, never an ALERT, never
    the buzzer.  Every EVENT has a seq; a RESUME after a reconnect re-sends it exactly once with that seq (the phone's
    store-once is tested in the app: src/dashcam/__tests__/store.test.ts, __e2e__/events.e2e.ts)."""

    def drowsy_event(self, run: Run) -> dict:
        """The single FATIGUE_DROWSY EVENT (its 5-min repeat falls after the stream ends), after a silent 40-59 one."""
        drowsy = run.events(FATIGUE_DROWSY)
        self.assertEqual(len(drowsy), 1)
        early = run.events(FATIGUE_EARLY)
        self.assertEqual([f["tier_aud"] for f in early], [1])              # 40-59 first: tier 1, not audible
        self.assertLess(early[0]["t_ms"], drowsy[0]["t_ms"])
        return drowsy[0]

    def test_drowsy_warning_goes_to_the_phone(self):
        """The phone confirms ACK_MS after the ALERT and plays the whole 3-s warning; the buzzer stays gated throughout
        (a confirmed warning is never joined) and no ALERT_FALLBACK goes out."""
        beeps_ms = int(DmsConfig().alerts.warning_beeps_s * 1000)
        for typed in (0, 1):
            with self.subTest(typed=typed):
                run = Run(self.fw, "drowsy_blinking_15fps", typed, ack_ms=ACK_MS)
                ev = self.drowsy_event(run)
                self.assertEqual((ev["tier_aud"], ev["detail"]), (0x82, 0))     # tier 2, audible
                self.assertGreaterEqual(ev["value_x10"], 600)                    # the score, >= 60
                seq = run.alert_frames()
                self.assertEqual([(n, f["sound"], f["tier"], f["mode"], f["route"], f["uptime_ms"]) for _, n, f in seq[:1]],
                                 [("ALERT", DROWSY, 2, 1, 1, ev["t_ms"])])
                aid = seq[0][2]["alert_id"]
                self.assertEqual([(t - ev["t_ms"], n, f) for t, n, f in seq[1:]],
                                 [(beeps_ms, "ALERT_STOP", dict(alert_id=aid, reason=0))])   # 3 s, then cleared
                self.assertEqual(run.frames("ALERT_FALLBACK"), [])
                # the buzzer: asked for the drowsy rhythm (typed) / the warning rhythm (tiers) for 3 s, gated throughout
                on = [(t, b, g) for t, b, g in run.buzzer if b != BUZ_NONE]
                self.assertEqual(on, [(ev["t_ms"], BUZ_DROWSY if typed else BUZ_WARNING, 1)])
                off = [t for t, b, g in run.buzzer if t > ev["t_ms"] and b == BUZ_NONE]
                self.assertEqual(off[0] - ev["t_ms"], beeps_ms)
                self.no_chime_alerts(run)

    def test_drowsy_warning_when_the_phone_cannot_play_plays_on_the_buzzer(self):
        beeps_ms = int(DmsConfig().alerts.warning_beeps_s * 1000)
        run = Run(self.fw, "drowsy_blinking_15fps", typed=1, flags=DRIVE)      # connected, its STATE says it cannot play
        ev = self.drowsy_event(run)
        self.assertEqual(ev["tier_aud"], 0x82)
        self.assertEqual([(f["sound"], f["route"]) for f in run.frames("ALERT")], [(DROWSY, 0)])   # told, not asked to play
        on = [(t, b, g) for t, b, g in run.buzzer if b != BUZ_NONE]
        self.assertEqual(on, [(ev["t_ms"], BUZ_DROWSY, 0)])                     # the buzzer plays DROWSY, ungated
        off = [t for t, b, g in run.buzzer if t > ev["t_ms"] and b == BUZ_NONE]
        self.assertEqual(off[0] - ev["t_ms"], beeps_ms)

    def test_early_fatigue_is_logged_and_silent(self):
        """fatigue_early: the score reaches 40-59 and stays below 60.  Intended: FATIGUE_EARLY is in the engine's LOG_ONLY
        set (dms/alerts.py, dms_core_alerts.c) - an EVENT for the phone's log, never a sound anywhere, no clip."""
        run = Run(self.fw, "fatigue_early", typed=1)
        early = run.events(FATIGUE_EARLY)
        self.assertTrue(early)
        self.assertTrue(all(f["tier_aud"] == 1 and 400 <= f["value_x10"] < 600 for f in early))   # tier 1, not audible, 40-59
        self.assertEqual(run.events(FATIGUE_DROWSY) + run.events(FATIGUE_SEVERE), [])
        self.assertEqual(run.frames("ALERT"), [])
        self.assertEqual([b for _, b, _ in run.buzzer], [BUZ_NONE])           # the buzzer never asked for anything
        self.assertEqual([e[2:5] for e in run.engine_events if e[1] == FATIGUE_EARLY], [(1, 0, 0)] * len(early))

    def test_clip_flags(self):
        """The engine asks for a clip with FATIGUE_DROWSY and FATIGUE_SEVERE (tier 2), never with FATIGUE_EARLY.  (The
        clip file itself is written on the board: docs/FATIGUE_VERIFICATION.md.)"""
        run = Run(self.fw, "drowsy_blinking_15fps", typed=1)
        fat = [e[1:5] for e in run.engine_events if e[1] in (FATIGUE_DROWSY, FATIGUE_EARLY)]
        self.assertEqual(fat, [(FATIGUE_EARLY, 1, 0, 0), (FATIGUE_DROWSY, 2, 1, 1)])
        run = Run(self.fw, "repeat_microsleep", typed=1)                          # F4 forces Severe
        sev = [e[2:5] for e in run.engine_events if e[1] == FATIGUE_SEVERE]
        self.assertEqual(sev, [(2, 1, 1)])
        self.assertEqual([f["tier_aud"] for f in run.events(FATIGUE_SEVERE)], [0x82])

    def test_resume_replays_the_fatigue_event_once_with_its_seq(self):
        run = Run(self.fw, "drowsy_blinking_15fps", typed=1)
        d = run.d
        ev = self.drowsy_event(run)
        n = len(run.frames("EVENT"))
        self.assertEqual([f["seq"] for f in run.frames("EVENT")], list(range(n)))   # every EVENT numbered, sent once
        d.disconnect(1)
        d.at(d.t + 5000)
        d.connect(1, resume=ev["seq"])                                         # the phone had persisted everything before it
        again = run.frames("EVENT")[n:]
        self.assertEqual([f["seq"] for f in again], list(range(ev["seq"], n)))   # it and each later one, once, in order
        strip = lambda f: {k: v for k, v in f.items() if not k.startswith("_")}  # noqa: E731
        self.assertEqual(strip(again[0]), strip(ev))                           # the same record, the same seq
        d.disconnect(1)
        d.connect(1, resume=n)                                                 # fully synced: nothing re-sent
        self.assertEqual(len(run.frames("EVENT")), n + len(again))


if __name__ == "__main__":
    unittest.main()
