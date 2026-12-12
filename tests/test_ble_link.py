"""The DashPal BLE link logic (firmware/xiao_esp32s3_sense/main/ble_link.c, docs/BLE_PROTOCOL.md section 5) on the host:
the authentication deadlines and the pairing window with its source, the setup claim (one holder, its end fixed 15 s after the
request that took it, 4 requests), the setup hold it becomes (busy for every other link, commit and undo, the grace and the
10 minutes, the reopen after an undo, the advertised state, a known stop for the engine), the boot window closing after
5 minutes of a tracked face, hello / RESUME replay, every alert on the buzzer (no ALERT frame on any link, STATE can_play
and buzzer_too ignored, a received ALERT_ACK counted and ignored, the buzzer whether or not a phone is live, mute),
the primary link with two phones, the engine context, STATUS cadence, the clock offset, malformed frames, keep-until-sent
TX, and a randomized safety check of STATUS bit 5.  Every firmware row of the plan's edge-case matrix (1, 2, 3, 5, 6, 7, 8, 11, 13, 16, 18, 19,
24, 25, 26, 27, 28) has a test here; the rows that live in the NimBLE glue (20 bond eviction, 29 init failure, 30 deep
sleep) are firmware-only and listed in the hardware checklist."""

from __future__ import annotations

import ctypes
import math
import random
import unittest

from tests.test_ble_proto import build_ble_lib, ref_decode, ref_encode

U8, U16, U32, I16 = ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_int16

DO = {3: "PAIRED_CHIME", 4: "IDENTIFY", 5: "TEST_SOUND", 6: "RECALIBRATE", 7: "FORGET", 8: "TERMINATE",
      10: "WINDOW", 11: "UNDO", 12: "VIEW"}
GLANCE, DROWSY, WAKE, PHONE, CHIME = 1, 2, 3, 4, 5      # 6 is reserved (the removed no-face alert)
CAN_PLAY, BUZZER_TOO, DRIVE, SPEED_VALID = 1, 2, 4, 8
OK, CLOSED, BUSY, SPENT = 0, 1, 2, 3                           # ble_link_claim_check / ble_link_take_claim
CLAIM_MS = 15_000
TERM_AUTH, TERM_SEAL, TERM_PROOF, TERM_KEY, TERM_CLAIM, TERM_FORGET, TERM_REPLACED = range(7)
WSRC_BOOT, WSRC_BUTTON, WSRC_CONSOLE, WSRC_COMMAND = 1, 2, 3, 4
UNDO_CANCEL, UNDO_EXPIRED, UNDO_MAX, UNDO_WINDOW, UNDO_WIPE = 1, 2, 3, 4, 5
R_OK, R_NOT_NOW, R_STORE_FAILED, R_EXPIRED = 0, 1, 8, 11
AUTH_NOTE_SESSION, AUTH_NOTE_PAIRED = 1, 2
SF_MUTED, SF_PAIRING, SF_TIME, SF_CALIB, SF_PRIMARY, SF_BUZZER, SF_LIVE, SF_REAIM = 1, 2, 4, 8, 16, 32, 64, 128
BOOT = 0x9E3779B9


class Config(ctypes.Structure):
    _fields_ = [("boot_id", U32), ("bond_count", U8)]


class EventRec(ctypes.Structure):
    _fields_ = [("seq", U32), ("t_ms", U32), ("dur_ds", U16), ("ev", U8), ("tier_aud", U8), ("detail", U8), ("pad", U8),
                ("value_x10", I16), ("pad2", U16)]


class Tx(ctypes.Structure):
    _fields_ = [("conn", U16), ("len", U8), ("buf", U8 * 20), ("token", U32), ("is_event", U8), ("slot", U8)]


class Stats(ctypes.Structure):
    _fields_ = [(n, U32) for n in ("rx_frames", "rx_bad", "rx_unauthorized", "rx_ack_ignored", "cmd_ignored", "tx_frames", "tx_retries",
                                   "tx_dropped", "events", "event_skips", "terminated")] + [
        ("primary", ctypes.c_int), ("window_open", ctypes.c_int), ("window_left_ms", U32), ("next_seq", U32),
        ("oldest_seq", U32), ("time_synced", ctypes.c_int), ("claim_busy", U32), ("claim", ctypes.c_int), ("hold_commit", U32),
        ("hold_undo", U32)]


class HoldInfo(ctypes.Structure):
    _fields_ = [("live", ctypes.c_int), ("conn", ctypes.c_int), ("src", ctypes.c_int), ("left_ms", U32)]


COMMIT = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, U32, U16)
UNDOFN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, U32, ctypes.c_int)


class Hooks(ctypes.Structure):
    _fields_ = [("commit", COMMIT), ("undo", UNDOFN), ("user", ctypes.c_void_p)]


class Info(ctypes.Structure):
    _fields_ = [("used", ctypes.c_int), ("conn", U16), ("authorized", ctypes.c_int), ("synced", ctypes.c_int), ("primary", ctypes.c_int),
                ("state_age_ms", U32), ("state_flags", U8), ("unacked", U32), ("queued", U32)]


CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, U16, ctypes.c_int)
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(str(build_ble_lib()))
        P = ctypes.c_void_p
        L.ble_link_sizeof.restype = ctypes.c_size_t
        L.ble_link_init.argtypes = [P, ctypes.POINTER(Config), CB, P, U32]
        L.ble_link_on_sound.argtypes = [P, U32, U8]
        L.ble_link_on_sound.restype = None
        L.ble_link_on_event.argtypes = [P, U32, ctypes.POINTER(EventRec)]
        L.ble_link_on_event.restype = U32
        L.ble_link_set_device.argtypes = [P, U32, U8, U8, U8, ctypes.c_int8]
        L.ble_link_set_muted.argtypes = [P, U32, ctypes.c_int]
        L.ble_link_set_aim_level.argtypes = [P, U32, U8]
        L.ble_link_set_aim_level.restype = None
        L.ble_link_set_bonds.argtypes = [P, U32, U8]
        for fn in ("ble_link_on_connect", "ble_link_on_disconnect"):
            getattr(L, fn).argtypes = [P, U32, U16]
        L.ble_link_on_security.argtypes = [P, U32, U16, ctypes.c_int]
        L.ble_link_on_paired.argtypes = [P, U32, U16]
        L.ble_link_on_paired.restype = ctypes.c_int
        L.ble_link_set_hold_hooks.argtypes = [P, ctypes.POINTER(Hooks)]
        L.ble_link_hold_rejoin.argtypes = [P, U32, U16]
        L.ble_link_undo.argtypes = [P, U32, ctypes.c_int]
        L.ble_link_hold_live.argtypes = [P]
        L.ble_link_hold_live.restype = ctypes.c_int
        L.ble_link_hold_info.argtypes = [P, U32, ctypes.POINTER(HoldInfo)]
        L.ble_link_busy_for.argtypes = [P, U32, U16]
        L.ble_link_busy_for.restype = ctypes.c_int
        L.ble_link_adv_uuid.argtypes = [P, U32]
        L.ble_link_adv_uuid.restype = U16
        L.ble_link_end_after.argtypes = [P, U32, U16, U32, ctypes.c_int]
        L.ble_link_note_face.argtypes = [P, U32, U32]
        L.ble_link_budget_gen.argtypes = [P]
        L.ble_link_budget_gen.restype = U32
        L.ble_link_window_src.argtypes = [P]
        L.ble_link_window_src.restype = ctypes.c_int
        for fn in ("ble_link_claim_check", "ble_link_take_claim"):
            getattr(L, fn).argtypes = [P, U32, U16]
            getattr(L, fn).restype = ctypes.c_int
        for fn in ("ble_link_drop_session", "ble_link_on_rekey"):
            getattr(L, fn).argtypes = [P, U32, U16]
        L.ble_link_condemn.argtypes = [P, U32, U16, ctypes.c_int]
        L.ble_link_condemned.argtypes = [P, U16]
        L.ble_link_condemned.restype = ctypes.c_int
        L.ble_link_note_auth.argtypes = [P, U32, U16, ctypes.c_int]
        L.ble_link_terminate.argtypes = [P, U32, U16, ctypes.c_int]
        L.ble_link_holds_claim.argtypes = [P, U32, U16]
        L.ble_link_holds_claim.restype = ctypes.c_int
        L.ble_link_claim_conn.argtypes = [P, U32, ctypes.POINTER(U16)]
        L.ble_link_claim_conn.restype = ctypes.c_int
        L.ble_link_on_rx.argtypes = [P, U32, U16, ctypes.c_char_p, ctypes.c_size_t]
        L.ble_link_tick.argtypes = [P, U32]
        L.ble_link_open_window.argtypes = [P, U32, U32, ctypes.c_int]
        L.ble_link_close_window.argtypes = [P, U32]
        L.ble_link_end_window.argtypes = [P, U32]
        for fn in ("ble_link_drive_state", "ble_link_no_phone_left_ms"):
            getattr(L, fn).argtypes = [P, U32]
            getattr(L, fn).restype = ctypes.c_int
        L.ble_link_no_phone_window.argtypes = [P, U32, U32]
        L.ble_link_window_gen.argtypes = [P]
        L.ble_link_window_gen.restype = U32
        L.ble_link_window_open.argtypes = [P, U32]
        L.ble_link_window_open.restype = ctypes.c_int
        L.ble_link_tx_next.argtypes = [P, U32, ctypes.c_uint, ctypes.POINTER(Tx)]
        L.ble_link_tx_next.restype = ctypes.c_int
        L.ble_link_tx_done.argtypes = [P, U32, ctypes.POINTER(Tx), ctypes.c_int]
        L.ble_link_tx_pending.argtypes = [P, U16]
        L.ble_link_tx_pending.restype = U32
        L.ble_link_context.argtypes = [P, U32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
        L.ble_link_phone_live.argtypes = [P, U32]
        L.ble_link_phone_live.restype = ctypes.c_int
        L.ble_link_epoch_ms.argtypes = [P, U32, ctypes.POINTER(ctypes.c_int64)]
        L.ble_link_epoch_ms.restype = ctypes.c_int
        L.ble_link_stats.argtypes = [P, U32, ctypes.POINTER(Stats)]
        L.ble_link_link_info.argtypes = [P, U32, ctypes.c_int, ctypes.POINTER(Info)]
        L.ble_link_authorized.argtypes = [P, U16]
        L.ble_link_authorized.restype = ctypes.c_int
        L.ble_link_make_event.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_double, ctypes.c_double,
                                          ctypes.c_double]
        L.ble_link_make_event.restype = EventRec
        _LIB = L
    return _LIB


class Dashcam:
    """The link core plus a fake NimBLE: every queued frame is 'notified' (decoded into self.sent) unless that
    connection is in self.refuse (ENOMEM)."""

    def __init__(self, bonds: int = 1, boot_id: int = BOOT, t: int = 0, hooks: bool = False):
        self.L = lib()
        self.commit_code = R_OK                             # what the auth core's commit answers (hooks=True)
        self.hook_calls: list[tuple[str, int]] = []
        self.mem = ctypes.create_string_buffer(self.L.ble_link_sizeof())
        self.calls: list[tuple[str, int, int]] = []
        self.sent: list[tuple[int, int, str, dict]] = []   # (t, conn, name, fields)
        self.refuse: set[int] = set()
        self._cb = CB(self._on_cb)
        self.t = t
        cfg = Config(boot_id, bonds)
        self.L.ble_link_init(self.mem, ctypes.byref(cfg), self._cb, None, t)
        if hooks:
            def commit(_u, now, conn):
                self.hook_calls.append(("commit", conn))
                return self.commit_code

            def undo(_u, now, cause):
                self.hook_calls.append(("undo", cause))
            self._hooks = Hooks(COMMIT(commit), UNDOFN(undo), None)
            self.L.ble_link_set_hold_hooks(self.mem, ctypes.byref(self._hooks))

    def _on_cb(self, user, what, conn, arg):
        self.calls.append((DO.get(what, f"UNKNOWN{what}"), conn, arg))   # 1 and 2 are not used: never asked

    # --- time and output ---
    def flush(self) -> None:
        skip = 0
        tx = Tx()
        while self.L.ble_link_tx_next(self.mem, self.t, skip, ctypes.byref(tx)):
            raw = bytes(tx.buf[:tx.len])
            ok = tx.conn not in self.refuse
            self.L.ble_link_tx_done(self.mem, self.t, ctypes.byref(tx), int(ok))
            if not ok:
                skip |= 1 << tx.slot
                continue
            name, fields = ref_decode(raw, "tx")
            self.sent.append((self.t, tx.conn, name, fields))

    def at(self, t: int) -> "Dashcam":
        assert t >= self.t
        self.t = t
        self.L.ble_link_tick(self.mem, t)
        self.flush()
        return self

    def run_to(self, t: int, step: int = 10, phones: tuple = ()) -> "Dashcam":
        """Tick every step ms up to t; phones (conn, period) send STATE every period ms."""
        while self.t < t:
            nt = min(t, self.t + step)
            for conn, period, kw in phones:
                if nt // period != self.t // period:
                    self.t = nt
                    self.state(conn, **kw)
            self.at(nt)
        return self

    # --- inputs ---
    def connect(self, conn: int, authorized: bool = True, hello: bool = True, resume: int | None = None) -> None:
        self.L.ble_link_on_connect(self.mem, self.t, conn)
        if authorized:
            self.L.ble_link_on_security(self.mem, self.t, conn, 1)
        if hello:
            self.rx(conn, "COMMAND", op=7, arg=0)
        if resume is not None:
            self.rx(conn, "RESUME", boot_id=BOOT, next_seq=resume)
        self.flush()

    def disconnect(self, conn: int) -> None:
        self.L.ble_link_on_disconnect(self.mem, self.t, conn)
        self.flush()

    def check(self, conn: int) -> int:
        """PAIR_OPEN checks 3-5 (the auth core asks after the MTU): OK, CLOSED, BUSY or SPENT."""
        r = self.L.ble_link_claim_check(self.mem, self.t, conn)
        self.flush()
        return r

    def take(self, conn: int) -> int:
        """An accepted PAIR_OPEN: takes the claim on OK."""
        r = self.L.ble_link_take_claim(self.mem, self.t, conn)
        self.flush()
        return r

    def pair(self, conn: int) -> int:
        """A phone paired on conn (the auth core's valid PAIR_FIN): 1 when conn held the claim (the hold starts), else 0."""
        r = self.L.ble_link_on_paired(self.mem, self.t, conn)
        self.flush()
        return r

    def held(self, conn: int) -> None:
        """conn connects, takes the claim, pairs, comes up under the provisional record and says hello: the hold's link"""
        self.connect(conn, authorized=False, hello=False)
        assert self.take(conn) == OK
        assert self.pair(conn) == 1
        self.L.ble_link_on_security(self.mem, self.t, conn, 1)
        self.L.ble_link_hold_rejoin(self.mem, self.t, conn)
        self.rx(conn, "COMMAND", op=7, arg=0)

    def open_window(self, src: int = WSRC_BUTTON, ms: int = 120000) -> None:
        self.L.ble_link_open_window(self.mem, self.t, ms, src)
        self.flush()

    def hold(self) -> HoldInfo:
        h = HoldInfo()
        self.L.ble_link_hold_info(self.mem, self.t, ctypes.byref(h))
        return h

    def adv(self) -> str:
        return f"{self.L.ble_link_adv_uuid(self.mem, self.t):04x}"

    def results(self, conn: int) -> list[tuple[int, int, int]]:
        return [(f["op"], f["code"], f["bond_count"]) for f in self.frames(conn, "SETUP_RESULT")]

    def rx(self, conn: int, name: str, **fields) -> None:
        self.rx_raw(conn, ref_encode(name, fields))

    def rx_raw(self, conn: int, raw: bytes) -> None:
        self.L.ble_link_on_rx(self.mem, self.t, conn, raw, len(raw))
        self.flush()

    def state(self, conn: int, flags: int = CAN_PLAY | DRIVE, ttl: int = 30, speed: int = 0, local_min: int = 0xFFFF, ack: int = 0,
              boot: int = BOOT) -> None:
        self.rx(conn, "STATE", flags=flags, ttl_ds=ttl, speed_cms=speed, local_min=local_min, boot_id=boot, ack_seq=ack)

    def sound(self, cont: int = 0, tier: int = 0, level: int = 0) -> None:
        """The engine's continuous sound (its alert sound code, 0 none); tier and level name the engine's request for the
        reader only: the link takes the code alone (for STATUS)."""
        self.L.ble_link_on_sound(self.mem, self.t, cont)
        self.flush()

    def event(self, ev: int = 3, tier: int = 2, audible: int = 1, detail: int = 0, t_ms: int = 0, dur_ds: int = 0, value_x10: int = 0) -> int:
        r = EventRec(0, t_ms, dur_ds, ev, (tier & 3) | (0x80 if audible else 0), detail, 0, value_x10, 0)
        seq = self.L.ble_link_on_event(self.mem, self.t, ctypes.byref(r))
        self.flush()
        return seq

    def device(self, state: int = 3, flags: int = SF_CALIB, fps: int = 175, temp: int = 45) -> None:
        self.L.ble_link_set_device(self.mem, self.t, state, flags, fps, temp)
        self.flush()

    def aim_level(self, level: int) -> None:
        self.L.ble_link_set_aim_level(self.mem, self.t, level)
        self.flush()

    def mute(self, on: bool) -> None:
        self.L.ble_link_set_muted(self.mem, self.t, int(on))
        self.flush()

    # --- queries ---
    def frames(self, conn: int | None = None, name: str | None = None, since: int = 0) -> list[dict]:
        return [dict(f, _t=t, _conn=c) for t, c, n, f in self.sent
                if (conn is None or c == conn) and (name is None or n == name) and t >= since]

    def names(self, conn: int, since_index: int = 0) -> list[str]:
        return [n for t, c, n, f in self.sent[since_index:] if c == conn]

    def mark(self) -> int:
        return len(self.sent)

    def since(self, mark: int, conn: int | None = None) -> list[tuple[str, dict]]:
        return [(n, f) for t, c, n, f in self.sent[mark:] if conn is None or c == conn]

    def stats(self) -> Stats:
        s = Stats()
        self.L.ble_link_stats(self.mem, self.t, ctypes.byref(s))
        return s

    def info(self, i: int) -> Info:
        s = Info()
        self.L.ble_link_link_info(self.mem, self.t, i, ctypes.byref(s))
        return s

    def context(self) -> tuple[float, float]:
        sp, lm = ctypes.c_double(), ctypes.c_double()
        self.L.ble_link_context(self.mem, self.t, ctypes.byref(sp), ctypes.byref(lm))
        return sp.value, lm.value

    def phone_live(self) -> int:
        return self.L.ble_link_phone_live(self.mem, self.t)

    def did(self, what: str) -> list[tuple[str, int, int]]:
        return [c for c in self.calls if c[0] == what]

    def claim(self) -> int | None:
        """The conn holding a live setup claim, or None."""
        c = U16()
        return c.value if self.L.ble_link_claim_conn(self.mem, self.t, ctypes.byref(c)) else None

    def holds(self, conn: int) -> bool:
        return bool(self.L.ble_link_holds_claim(self.mem, self.t, conn))

    def window(self) -> bool:
        return bool(self.L.ble_link_window_open(self.mem, self.t))


def with_phone(bonds: int = 1, **kw) -> Dashcam:
    """A dashcam with phone 1 connected, synced and primary, its STATE fresh (can_play + drive_active)."""
    d = Dashcam(bonds=bonds, **kw)
    d.at(1000)
    d.connect(1, resume=0)
    d.state(1)
    return d


# ===================================================================================================
class Authorization(unittest.TestCase):
    """docs/BLE_PROTOCOL.md section 2.2, deadlines: a link the auth core has not authenticated is disconnected 5 s after
    connecting (10 s once a SESSION_REQ was accepted; 10 s after a stored pairing), 30 s while it connected inside a window
    that stays open, 1 s after a terminating verdict, and the claim holder at its claim's end."""

    def test_unknown_phone_terminated_at_5s_gets_nothing(self):          # edge row 18
        d = Dashcam(bonds=1)
        d.at(100)
        d.L.ble_link_on_connect(d.mem, d.t, 7)
        d.rx(7, "COMMAND", op=7, arg=0)
        d.state(7)
        d.event()
        d.sound(GLANCE, 2)
        self.assertEqual(d.sent, [])                                        # no data, no HELLO
        self.assertEqual(d.stats().rx_unauthorized, 2)
        self.assertEqual(d.stats().primary, -1)
        d.at(5099)
        self.assertEqual(d.did("TERMINATE"), [])
        d.at(5100)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 7, TERM_AUTH)])
        d.at(9000)
        self.assertEqual(len(d.did("TERMINATE")), 1)                        # once

    def test_a_link_whose_session_is_gone_is_not_authorized(self):
        d = with_phone(bonds=1)
        self.assertTrue(d.L.ble_link_authorized(d.mem, 1))
        d.L.ble_link_drop_session(d.mem, d.t, 1)                            # a PAIR_OPEN on the up link
        self.assertFalse(d.L.ble_link_authorized(d.mem, 1))
        m = d.mark()
        d.rx(1, "COMMAND", op=7, arg=0)
        d.event()
        self.assertEqual(d.since(m), [])
        self.assertEqual(d.stats().primary, -1)
        d.at(6000)                                                          # connected at 1000: the 5-s rule from connect
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 1, TERM_AUTH)])

    def test_inside_the_window_a_new_phone_gets_30s(self):               # edge row 19
        d = Dashcam(bonds=0)                                                 # no phone: window open 10 min
        self.assertTrue(d.L.ble_link_window_open(d.mem, 0))
        d.at(1000)
        d.L.ble_link_on_connect(d.mem, d.t, 5)
        d.at(6500)
        self.assertEqual(d.did("TERMINATE"), [])
        d.at(30999)
        self.assertEqual(d.did("TERMINATE"), [])
        d.at(31000)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 5, TERM_AUTH)])

    def test_window_closing_shortens_the_grace_to_5s(self):
        d = Dashcam(bonds=1)
        d.L.ble_link_open_window(d.mem, 0, 120000, WSRC_BUTTON)
        d.at(1000)
        d.L.ble_link_on_connect(d.mem, d.t, 5)
        d.at(10000)
        self.assertEqual(d.did("TERMINATE"), [])
        d.L.ble_link_close_window(d.mem, d.t)
        d.at(10010)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 5, TERM_AUTH)])

    def test_note_auth_extends_and_never_shortens(self):
        d = Dashcam(bonds=1)
        d.at(1000)
        d.L.ble_link_on_connect(d.mem, d.t, 3)
        d.at(2000)
        d.L.ble_link_note_auth(d.mem, d.t, 3, AUTH_NOTE_SESSION)           # until connect + 10 s
        d.at(10_999)
        self.assertEqual(d.did("TERMINATE"), [])
        d.at(11_000)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 3, TERM_AUTH)])
        e = Dashcam(bonds=1)
        e.at(1000)
        e.L.ble_link_on_connect(e.mem, e.t, 3)
        e.at(4000)
        e.L.ble_link_note_auth(e.mem, e.t, 3, AUTH_NOTE_PAIRED)            # a stored pairing: until now + 10 s
        e.L.ble_link_note_auth(e.mem, e.t, 3, AUTH_NOTE_SESSION)           # (an earlier end does not shorten it)
        e.at(13_999)
        self.assertEqual(e.did("TERMINATE"), [])
        e.at(14_000)
        self.assertEqual(e.did("TERMINATE"), [("TERMINATE", 3, TERM_AUTH)])

    def test_a_condemned_link_ends_1s_after_its_verdict(self):
        d = Dashcam(bonds=0)                                                 # inside the window (30 s otherwise)
        d.at(1000)
        d.L.ble_link_on_connect(d.mem, d.t, 4)
        d.at(2000)
        d.L.ble_link_condemn(d.mem, d.t, 4, TERM_KEY)
        self.assertTrue(d.L.ble_link_condemned(d.mem, 4))
        d.at(2500)
        d.L.ble_link_condemn(d.mem, d.t, 4, TERM_PROOF)                     # idempotent: the first verdict stays
        d.at(2999)
        self.assertEqual(d.did("TERMINATE"), [])
        d.at(3000)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 4, TERM_KEY)])
        self.assertFalse(d.L.ble_link_condemned(d.mem, 9))

    def test_terminate_an_authorized_link_ends_its_primary_and_its_live_phone(self):
        d = with_phone()
        d.sound(GLANCE, 2)
        self.assertEqual(d.phone_live(), 1)
        d.L.ble_link_terminate(d.mem, d.t, 1, TERM_SEAL)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 1, TERM_SEAL)])
        self.assertEqual(d.stats().primary, -1)                             # at once, before the disconnect
        self.assertEqual(d.phone_live(), 0)                                 # no live phone (the buzzer plays on)
        self.assertFalse(d.L.ble_link_authorized(d.mem, 1))
        d.L.ble_link_terminate(d.mem, d.t, 1, TERM_SEAL)
        self.assertEqual(len(d.did("TERMINATE")), 1)                        # once

    def test_rekey_unsyncs_until_the_next_hello(self):                    # integration R2
        d = with_phone()
        d.sound(GLANCE, 2)
        m = d.mark()
        d.L.ble_link_on_rekey(d.mem, d.t, 1)
        self.assertTrue(d.L.ble_link_authorized(d.mem, 1))
        d.event()
        self.assertEqual(d.since(m), [])                                    # nothing until its COMMAND 7
        d.rx(1, "COMMAND", op=7, arg=0)
        self.assertEqual([n for n, _ in d.since(m)][:2], ["HELLO", "STATUS"])

    def test_a_pairing_by_the_claimant_chimes_and_holds_until_its_commit(self):  # edge row 19
        d = Dashcam(bonds=0)
        d.at(5000)
        d.L.ble_link_on_connect(d.mem, d.t, 1)
        self.assertEqual(d.take(1), OK)                                     # the setup claim
        self.assertEqual(d.L.ble_link_on_paired(d.mem, d.t, 1), 1)
        self.assertEqual(d.did("PAIRED_CHIME"), [("PAIRED_CHIME", 1, 0)])
        self.assertTrue(d.window())                                         # held: the window stays open
        self.assertIsNone(d.claim())
        self.assertEqual((d.hold().live, d.hold().conn), (1, 1))
        d.L.ble_link_on_security(d.mem, d.t, 1, 1)
        self.assertTrue(d.L.ble_link_authorized(d.mem, 1))
        d.rx(1, "COMMAND", op=7, arg=0)
        d.rx(1, "COMMAND", op=8, arg=0)                                     # setup done: committed
        self.assertEqual(d.did("WINDOW")[-1], ("WINDOW", 0, 0))             # one window admits one phone
        self.assertFalse(d.window())
        self.assertEqual(d.results(1), [(8, R_OK, 0)])
        d.at(40000)
        self.assertEqual(d.did("TERMINATE"), [])

    def test_a_pairing_without_the_claim_changes_nothing(self):
        d = Dashcam(bonds=1)
        d.at(5000)
        d.L.ble_link_on_connect(d.mem, d.t, 1)
        self.assertEqual(d.L.ble_link_on_paired(d.mem, d.t, 1), 0)
        self.assertEqual(d.did("PAIRED_CHIME"), [])
        self.assertEqual(d.did("TERMINATE"), [])
        self.assertEqual(d.L.ble_link_on_paired(d.mem, d.t, 9), 0)          # not a link
        self.assertEqual(d.hold().live, 0)

    def test_pairing_window_rules(self):                                   # edge row 19
        d = Dashcam(bonds=0)
        self.assertEqual(d.did("WINDOW"), [("WINDOW", 0, 1)])
        d.at(599_999)
        self.assertTrue(d.L.ble_link_window_open(d.mem, d.t))
        d.at(600_000)
        self.assertFalse(d.L.ble_link_window_open(d.mem, d.t))
        self.assertEqual(d.did("WINDOW")[-1], ("WINDOW", 0, 0))
        d2 = Dashcam(bonds=2)
        self.assertFalse(d2.L.ble_link_window_open(d2.mem, 0))
        self.assertEqual(d2.did("WINDOW"), [])
        d2.L.ble_link_open_window(d2.mem, 1000, 120000, WSRC_BUTTON)                    # 5 presses / "ble pair"
        d2.at(120_999)
        self.assertTrue(d2.L.ble_link_window_open(d2.mem, d2.t))
        d2.at(121_000)
        self.assertFalse(d2.L.ble_link_window_open(d2.mem, d2.t))
        self.assertEqual(d2.did("WINDOW"), [("WINDOW", 0, 1), ("WINDOW", 0, 0)])
        # re-opening keeps the longer remainder
        d3 = Dashcam(bonds=0)
        d3.L.ble_link_open_window(d3.mem, 1000, 120000, WSRC_BUTTON)          # the no-phone window gives way for 120 s ...
        d3.at(120_999)
        self.assertEqual(d3.L.ble_link_window_src(d3.mem), WSRC_BUTTON)
        d3.at(121_000)                                                         # ... and goes on after it, silent
        self.assertEqual(d3.L.ble_link_window_src(d3.mem), WSRC_BOOT)
        d3.at(599_000)
        self.assertTrue(d3.L.ble_link_window_open(d3.mem, 599_000))
        self.assertEqual(len(d3.did("WINDOW")), 1)

    def test_command_3_opens_the_window_from_an_authorized_phone_only(self):
        d = with_phone(bonds=1)
        self.assertFalse(d.L.ble_link_window_open(d.mem, d.t))
        d.L.ble_link_on_connect(d.mem, d.t, 9)
        d.rx(9, "COMMAND", op=3, arg=0)                                      # not authorized: dropped
        self.assertFalse(d.L.ble_link_window_open(d.mem, d.t))
        m = d.mark()
        d.rx(1, "COMMAND", op=3, arg=0)
        self.assertTrue(d.L.ble_link_window_open(d.mem, d.t))
        self.assertTrue(d.L.ble_link_window_open(d.mem, d.t + 119_999))
        st = [f for n, f in d.since(m, 1) if n == "STATUS"]
        self.assertTrue(st and st[-1]["flags"] & SF_PAIRING)                 # STATUS bit 1 on change

    def test_command_5_pair_confirm(self):
        d = Dashcam(bonds=0)
        d.at(1000)
        d.L.ble_link_on_connect(d.mem, d.t, 1)
        d.take(1)
        self.assertEqual(d.L.ble_link_on_paired(d.mem, d.t, 1), 1)
        d.L.ble_link_set_bonds(d.mem, d.t, 1)
        d.L.ble_link_on_security(d.mem, d.t, 1, 1)
        d.rx(1, "COMMAND", op=7, arg=0)
        d.at(4000)
        d.rx(1, "COMMAND", op=5, arg=0)                                      # within 10 s of the pairing chime: silent
        self.assertEqual(len(d.did("PAIRED_CHIME")), 1)
        self.assertEqual(d.frames(1, "PAIRED")[-1]["bond_count"], 1)
        d.at(20000)
        d.rx(1, "COMMAND", op=5, arg=0)                                      # long after: the chime again
        self.assertEqual(len(d.did("PAIRED_CHIME")), 2)
        self.assertEqual(len(d.frames(1, "PAIRED")), 2)

    def test_command_1_identifies_only_an_authorized_phone(self):
        d = with_phone()
        d.rx(1, "COMMAND", op=1, arg=0)
        self.assertEqual(d.did("IDENTIFY"), [("IDENTIFY", 1, 0)])
        self.assertIsNone(d.claim())
        d.L.ble_link_on_connect(d.mem, d.t, 2)
        d.rx(2, "COMMAND", op=1, arg=0)
        self.assertEqual(len(d.did("IDENTIFY")), 1)


# ===================================================================================================
class SetupClaim(unittest.TestCase):
    """The setup claim (docs/BLE_PROTOCOL.md section 2, "Setup claim"): taken by the first accepted PAIR_OPEN while the
    window is open (ble_link_take_claim after the auth core's checks), one holder at a time, its end fixed at that request
    + 15 s, 4 requests on it; only the holder pairs, and its pairing becomes the setup hold."""

    @staticmethod
    def window_dashcam(t: int = 1000, bonds: int = 0, conns: tuple = (1, 2)) -> Dashcam:
        d = Dashcam(bonds=bonds)
        if bonds:
            d.L.ble_link_open_window(d.mem, 0, 120000, WSRC_BUTTON)
        d.at(t)
        for c in conns:
            d.connect(c, authorized=False, hello=False)
        return d

    def test_closed_with_the_window_closed(self):
        d = Dashcam(bonds=1)
        d.at(1000)
        d.connect(5, authorized=False, hello=False)
        self.assertEqual(d.check(5), CLOSED)
        self.assertEqual(d.take(5), CLOSED)
        self.assertIsNone(d.claim())
        self.assertEqual(d.take(9), CLOSED)                                  # not in the link table
        self.assertEqual(Dashcam(bonds=0).take(9), CLOSED)                   # ... even inside the window

    def test_first_take_holds_it_and_the_others_are_busy(self):
        d = self.window_dashcam()
        self.assertEqual(d.check(1), OK)
        self.assertIsNone(d.claim())                                         # a check does not take it
        self.assertEqual(d.take(1), OK)
        self.assertEqual(d.claim(), 1)
        self.assertEqual(d.stats().claim, 0)                                 # link index
        self.assertTrue(d.holds(1))
        self.assertFalse(d.holds(2))
        self.assertEqual(d.check(2), BUSY)
        self.assertEqual(d.take(2), BUSY)
        self.assertEqual(d.stats().claim_busy, 2)
        self.assertEqual(d.claim(), 1)
        self.assertEqual(d.did("IDENTIFY"), [])                              # no sound: the chime comes with the pairing

    def test_the_end_is_fixed_when_taken(self):
        d = self.window_dashcam(conns=(1,))
        d.take(1)
        d.at(11_000)
        self.assertEqual(d.take(1), OK)                                      # the holder again: the end does not move
        d.at(1000 + CLAIM_MS - 1)
        self.assertEqual(d.claim(), 1)
        self.assertEqual(d.did("TERMINATE"), [])
        d.at(1000 + CLAIM_MS)
        self.assertIsNone(d.claim())
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 1, TERM_CLAIM)])
        self.assertEqual(d.stats().claim, -1)

    def test_disconnect_frees_the_claim(self):
        d = self.window_dashcam()
        d.take(1)
        d.disconnect(1)
        self.assertIsNone(d.claim())
        self.assertEqual(d.take(2), OK)
        self.assertEqual(d.claim(), 2)
        d.connect(1, authorized=False, hello=False)                          # the same handle again: a new link
        self.assertEqual(d.take(1), BUSY)

    def test_only_the_holder_pairs_and_its_hold_blocks_the_others(self):
        d = self.window_dashcam()
        d.take(1)
        self.assertEqual(d.pair(2), 0)
        self.assertEqual(d.did("PAIRED_CHIME"), [])
        self.assertTrue(d.window())
        d.at(5000)
        self.assertEqual(d.pair(1), 1)
        self.assertEqual(d.did("PAIRED_CHIME"), [("PAIRED_CHIME", 1, 0)])
        self.assertTrue(d.window())
        self.assertIsNone(d.claim())
        self.assertEqual(d.take(2), BUSY)                                    # nobody else while the hold lasts
        self.assertTrue(d.L.ble_link_busy_for(d.mem, d.t, 2))
        self.assertFalse(d.L.ble_link_busy_for(d.mem, d.t, 1))
        d.at(30_999)                                                         # both connected inside the open window: 30 s
        self.assertEqual(d.did("TERMINATE"), [])
        d.at(31_000)
        self.assertEqual(sorted(d.did("TERMINATE")), [("TERMINATE", 1, TERM_AUTH), ("TERMINATE", 2, TERM_AUTH)])
        self.assertEqual(len(d.did("PAIRED_CHIME")), 1)

    def test_four_requests_per_claim(self):
        d = self.window_dashcam(conns=(1,))
        self.assertEqual([d.take(1) for _ in range(5)], [OK, OK, OK, OK, SPENT])
        self.assertEqual(d.check(1), SPENT)
        self.assertEqual(d.claim(), 1)

    def test_the_claim_outlives_the_window_timeout(self):
        d = Dashcam(bonds=1)
        d.L.ble_link_open_window(d.mem, 0, 120000, WSRC_BUTTON)                           # Add another phone at 0
        d.at(110_000)
        d.connect(1, authorized=False, hello=False)
        self.assertEqual(d.take(1), OK)
        d.at(120_000)
        self.assertFalse(d.window())                                         # closed on time for everyone else
        self.assertEqual(d.claim(), 1)
        self.assertEqual(d.take(1), OK)                                      # the holder may still answer
        d.connect(2, authorized=False, hello=False)
        self.assertEqual(d.take(2), CLOSED)
        d.at(124_000)
        self.assertEqual(d.pair(1), 1)                                       # paired within its 15 s
        self.assertEqual(d.did("WINDOW"), [("WINDOW", 0, 1), ("WINDOW", 0, 0), ("WINDOW", 0, 1)])   # the hold keeps it open

    def test_an_explicit_close_or_a_reopen_drops_the_claim(self):
        d = self.window_dashcam(bonds=1, conns=(1,))
        d.take(1)
        d.L.ble_link_close_window(d.mem, 5_000)
        d.t = 5_000
        self.assertIsNone(d.claim())
        d.at(6_010)                                                          # connected at 1000: the 5-s rule
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 1, TERM_AUTH)])
        self.assertEqual(d.pair(1), 0)
        e = self.window_dashcam(bonds=1)
        e.take(1)
        self.assertEqual(e.take(2), BUSY)
        e.L.ble_link_open_window(e.mem, 2000, 120000, WSRC_BUTTON)                        # 5 presses: breaks a stuck claim
        e.t = 2000
        self.assertIsNone(e.claim())
        self.assertEqual(e.take(2), OK)
        self.assertEqual(e.claim(), 2)
        p = with_phone(bonds=1)                                              # COMMAND 3 from an authorized phone too
        p.connect(2, authorized=False, hello=False)
        p.rx(1, "COMMAND", op=3, arg=0)
        self.assertEqual(p.take(2), OK)
        p.rx(1, "COMMAND", op=3, arg=0)
        self.assertIsNone(p.claim())

    def test_an_authenticated_holder_uses_its_claim_up(self):
        d = self.window_dashcam(conns=(1, 2))
        d.take(1)
        d.L.ble_link_on_security(d.mem, d.t, 1, 1)                           # a session with an existing record
        self.assertIsNone(d.claim())
        self.assertTrue(d.window())                                          # no new phone: the window stays
        self.assertEqual(d.take(2), OK)

    def test_randomized_one_pairing_per_opening_and_the_claim_bound(self):
        """Whatever the links do: at most one committed pairing per opening of the window, every pairing on the link holding
        the live claim, no claim outlives the request that took it by 15 s, and a live claim is always held by a connected
        link that is not authorized."""
        rng = random.Random(20261015)
        accepted_total = busy_total = 0
        for run in range(80):
            d = Dashcam(bonds=rng.choice((0, 1)))
            per_opening = 0
            connected: dict[int, bool] = {}                                   # conn -> authorized
            taken: dict[int, int] = {}                                        # conn -> when it took the claim
            seen_calls = len(d.calls)
            for step in range(400):
                ctx = (run, step, d.t)
                r = rng.random()
                c = rng.choice((1, 2, 3))
                if r < 0.12 and c not in connected and len(connected) < 2:
                    auth = rng.random() < 0.2
                    d.connect(c, authorized=auth, hello=False)
                    connected[c] = auth
                elif r < 0.17 and c in connected:
                    d.disconnect(c)
                    del connected[c]
                    taken.pop(c, None)
                elif r < 0.40 and c in connected and not connected[c]:
                    held = d.claim()
                    res = d.take(c)
                    busy_total += res == BUSY
                    if res == OK and held != c:
                        taken[c] = d.t
                elif r < 0.52 and c in connected:
                    holder = d.claim()
                    if d.pair(c):
                        self.assertEqual(per_opening, 0, ctx)
                        self.assertEqual(holder, c, ctx)
                        self.assertLess(d.t - taken[c], CLAIM_MS, ctx)
                        self.assertTrue(d.window(), ctx)                    # held
                        d.L.ble_link_on_security(d.mem, d.t, c, 1)
                        d.L.ble_link_hold_rejoin(d.mem, d.t, c)
                        connected[c] = True
                        d.rx(c, "COMMAND", op=8, arg=0)                      # its setup done: committed
                        self.assertFalse(d.window(), ctx)
                        per_opening += 1
                        accepted_total += 1
                elif r < 0.56:
                    d.L.ble_link_open_window(d.mem, d.t, 120000, WSRC_BUTTON)
                    per_opening = 0
                elif r < 0.57:
                    d.L.ble_link_close_window(d.mem, d.t)
                else:
                    d.at(d.t + rng.choice((10, 500, 4000, 9000, 30_000, 90_000)))
                for name, conn, _ in d.calls[seen_calls:]:                       # the glue disconnects them
                    if name == "TERMINATE" and conn in connected:
                        d.disconnect(conn)
                        del connected[conn]
                        taken.pop(conn, None)
                seen_calls = len(d.calls)
                h = d.claim()
                if h is not None:
                    self.assertIn(h, connected, ctx)
                    self.assertFalse(connected[h], ctx)
                    self.assertLess(d.t - taken[h], CLAIM_MS, ctx)
        self.assertGreater(accepted_total, 20)                                 # pairings were stored ...
        self.assertGreater(busy_total, 8)                                      # ... and refused as busy


# ===================================================================================================
class CommandWindow(unittest.TestCase):
    """COMMAND 3 (Add another phone) from an authenticated phone opens a window of source COMMAND for 120 s; link v2's
    ADD_PHONE (0x88) is an unknown frame."""

    def test_command_3_opens_a_command_window(self):
        d = with_phone()
        d.rx(1, "COMMAND", op=3, arg=0)
        self.assertTrue(d.window())
        self.assertEqual(d.L.ble_link_window_src(d.mem), WSRC_COMMAND)
        self.assertEqual(d.adv(), "00f2")                                    # open with a phone paired
        self.assertTrue(d.L.ble_link_window_open(d.mem, d.t + 119_999))

    def test_add_phone_is_unknown(self):
        d = with_phone()
        d.rx_raw(1, bytes([0x88, 1]) + bytes(range(1, 17)))
        self.assertFalse(d.window())
        self.assertEqual(d.stats().rx_bad, 1)


# ===================================================================================================
class SetupHold(unittest.TestCase):
    """The setup hold (docs/BLE_PROTOCOL.md section 2, "Setup hold"): a pairing turns the claim into the hold, which keeps the
    window open and every other link busy until its link commits (COMMAND 8) or it is undone: COMMAND 9 or 4 from its link,
    its phone away 60 s, 10 minutes, the window opened or closed, every phone forgotten.  An undo after a cancel or an expiry
    reopens the window for at least 120 s with the hold's source, at most 3 times per opening, and ends the hold's link 1 s
    later.  The aiming budget's generation moves only at a button or console opening.  While the hold lasts the engine's
    speed is a known 0 unless a phone reports one."""

    def test_the_hold_keeps_the_window_open_and_others_busy(self):        # pairing design 14.1 item 11
        d = Dashcam(bonds=1, hooks=True)
        d.at(1000)
        d.open_window()                                                      # until 121 000
        d.held(1)
        d.connect(2, authorized=False, hello=False)
        self.assertEqual(d.take(2), BUSY)
        self.assertTrue(d.L.ble_link_busy_for(d.mem, d.t, 2))
        self.assertFalse(d.L.ble_link_busy_for(d.mem, d.t, 1))
        d.at(300_000)                                                        # past the window's own time: still open, held
        self.assertTrue(d.window())
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_PAIRING)
        self.assertEqual(d.did("WINDOW"), [("WINDOW", 0, 1)])                # no close while held

    def test_commit_closes_the_window_and_answers(self):
        d = Dashcam(bonds=0, hooks=True)
        d.held(1)
        d.L.ble_link_set_bonds(d.mem, d.t, 1)                               # (the auth core counts the phone it stores)
        d.rx(1, "COMMAND", op=8, arg=0)
        self.assertEqual(d.hook_calls, [("commit", 1)])
        self.assertEqual((d.hold().live, d.window(), d.stats().hold_commit), (0, False, 1))
        self.assertEqual(d.results(1), [(8, R_OK, 1)])
        self.assertEqual(d.adv(), "0001")
        d.rx(1, "COMMAND", op=8, arg=0)                                      # idempotent: R_OK, no second commit
        self.assertEqual((d.results(1)[-1], len(d.hook_calls)), ((8, R_OK, 1), 1))

    def test_a_store_failure_keeps_the_hold(self):
        d = Dashcam(bonds=0, hooks=True)
        d.held(1)
        d.commit_code = R_STORE_FAILED
        d.rx(1, "COMMAND", op=8, arg=0)
        self.assertEqual((d.results(1), d.hold().live, d.window()), ([(8, R_STORE_FAILED, 0)], 1, True))
        d.commit_code = R_OK
        d.rx(1, "COMMAND", op=8, arg=0)
        self.assertEqual((d.results(1)[-1][1], d.hold().live), (R_OK, 0))

    def test_commands_from_other_links(self):
        d = Dashcam(bonds=1, hooks=True)
        d.at(1000)
        d.connect(2, resume=0)                                               # a committed phone
        d.open_window()
        d.held(1)
        d.rx(2, "COMMAND", op=8, arg=0)
        self.assertEqual(d.results(2), [(8, R_OK, 1)])                       # already committed: R_OK, nothing changes
        d.rx(2, "COMMAND", op=9, arg=0)
        self.assertEqual(d.results(2)[-1], (9, R_NOT_NOW, 1))
        self.assertEqual((d.hold().live, d.hook_calls), (1, []))
        d.rx(1, "COMMAND", op=3, arg=0)                                      # the phone being set up adds nobody
        self.assertEqual((d.hold().live, d.stats().cmd_ignored), (1, 1))
        d.rx(1, "COMMAND", op=10, arg=1)                                     # the aiming stream: answered (tests/test_ble_view.py)
        self.assertEqual([(f["on"], f["reason"]) for f in d.frames(1, "VIEW_STATE")], [(0, 10)])   # MTU 23: refused
        d.rx(1, "COMMAND", op=11, arg=3)                                     # no stream: ignored and counted
        self.assertEqual(d.stats().cmd_ignored, 2)

    def test_cancel_reopens_and_ends_the_link_a_second_later(self):     # item 7 (the link side)
        d = Dashcam(bonds=1, hooks=True)
        d.at(1000)
        d.open_window(WSRC_BUTTON)                                           # until 121 000
        d.held(1)
        gen = d.L.ble_link_budget_gen(d.mem)
        d.at(100_000)
        d.rx(1, "COMMAND", op=9, arg=0)
        self.assertEqual(d.results(1), [(9, R_OK, 1)])                       # answered first
        self.assertEqual(d.hook_calls, [("undo", UNDO_CANCEL)])
        self.assertEqual(d.did("UNDO"), [("UNDO", 1, UNDO_CANCEL)])
        self.assertEqual((d.hold().live, d.L.ble_link_window_src(d.mem)), (0, WSRC_BUTTON))
        self.assertEqual(d.L.ble_link_budget_gen(d.mem), gen)                # an undo never gives aiming time back
        self.assertEqual(d.stats().primary, -1)                              # no longer the primary
        m = d.mark()
        d.rx(1, "COMMAND", op=1, arg=0)
        self.assertEqual((d.did("IDENTIFY"), d.since(m)), ([], []))           # no more commands from it
        d.at(100_999)
        self.assertEqual(d.did("TERMINATE"), [])
        d.at(101_000)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 1, TERM_CLAIM)])
        d.disconnect(1)
        d.at(219_999)
        self.assertTrue(d.window())                                          # max(its end 121 000, 100 000 + 120 000)
        d.at(220_000)
        self.assertFalse(d.window())

    def test_the_single_press_ends_the_window_as_its_timeout_does(self):  # the button's single press
        d = Dashcam(bonds=1)
        d.at(1000)
        d.open_window(WSRC_BUTTON)
        g = d.L.ble_link_window_gen(d.mem)
        d.at(5000)
        d.L.ble_link_end_window(d.mem, d.t)
        self.assertFalse(d.window())
        self.assertEqual(d.did("WINDOW"), [("WINDOW", 0, 1), ("WINDOW", 0, 0)])
        d.at(200_000)
        self.assertEqual(d.did("WINDOW")[-1], ("WINDOW", 0, 0))              # no reopening by itself
        d.open_window(WSRC_BUTTON)
        self.assertGreater(d.L.ble_link_window_gen(d.mem), g)                # every opening counts
        # a live setup hold keeps the window open until its commit or undo, and an undo then reopens nothing
        h = Dashcam(bonds=1, hooks=True)
        h.at(1000)
        h.open_window(WSRC_BUTTON)
        h.held(1)
        h.at(2000)
        h.L.ble_link_end_window(h.mem, h.t)
        self.assertTrue(h.window())
        self.assertEqual(h.hold().live, 1)
        h.rx(1, "COMMAND", op=9, arg=0)                                      # the phone cancels its setup
        self.assertEqual(h.hook_calls, [("undo", UNDO_CANCEL)])
        h.at(2100)
        self.assertFalse(h.window())
        h.at(300_000)
        self.assertFalse(h.window())
        # a claim-only phone keeps its claim to its fixed end, as at the window's timeout
        c = SetupClaim.window_dashcam(bonds=1, conns=(1,))
        c.take(1)
        c.L.ble_link_end_window(c.mem, 5_000)
        c.t = 5_000
        self.assertEqual(c.claim(), 1)

    def test_a_reopen_keeps_a_later_end_and_stops_after_three(self):
        d = Dashcam(bonds=0, hooks=True)                                     # the boot window: until 600 000
        for k in range(4):
            d.at(10_000 + 1000 * k)
            d.held(k % 2 + 1)
            d.rx(k % 2 + 1, "COMMAND", op=9, arg=0)
            d.at(d.t + 1000)
            d.disconnect(k % 2 + 1)
        self.assertEqual(d.L.ble_link_window_src(d.mem), WSRC_BOOT)          # undo reopens inherit the source
        d.at(599_999)
        self.assertTrue(d.window())                                          # the later end (its own) kept
        d.at(600_000)
        self.assertFalse(d.window())
        e = Dashcam(bonds=1, hooks=True)
        e.at(1000)
        e.open_window(WSRC_CONSOLE, ms=120_000)                              # until 121 000
        for k in range(4):                                                   # cancels at 100 000, 150 000, 200 000, 250 000
            e.at(100_000 + 50_000 * k)
            e.held(1)
            e.rx(1, "COMMAND", op=9, arg=0)
            e.at(e.t + 1000)
            e.disconnect(1)
        self.assertEqual(e.stats().hold_undo, 4)
        e.at(319_999)                                                        # the 3rd reopen's end (200 000 + 120 000) ...
        self.assertTrue(e.window())
        e.at(320_000)                                                        # ... the 4th does not move it
        self.assertFalse(e.window())

    def test_grace_and_max(self):                                            # items 12, 13
        d = Dashcam(bonds=0, hooks=True)
        d.held(1)
        d.disconnect(1)
        self.assertEqual((d.hold().live, d.hold().conn), (1, -1))
        self.assertTrue(d.L.ble_link_busy_for(d.mem, d.t, 1))                # away: busy for every reader, also its phone
        d.at(59_999)
        self.assertEqual(d.hold().live, 1)
        d.connect(2, authorized=False, hello=False)
        d.L.ble_link_on_security(d.mem, d.t, 2, 1)
        d.L.ble_link_hold_rejoin(d.mem, d.t, 2)                              # its session under the provisional record
        d.rx(2, "COMMAND", op=7, arg=0)
        self.assertEqual(d.hold().conn, 2)
        d.at(120_000)
        self.assertEqual(d.hold().live, 1)                                   # back in time: no grace expiry
        d.at(599_999)
        self.assertEqual(d.hold().live, 1)
        d.at(600_000)
        self.assertEqual(d.results(2)[-1], (9, R_EXPIRED, 0))                # told before it ends
        self.assertEqual(d.hook_calls, [("undo", UNDO_MAX)])
        d.at(601_000)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 2, TERM_CLAIM)])
        e = Dashcam(bonds=0, hooks=True)
        e.held(1)
        e.disconnect(1)
        e.at(60_000)
        self.assertEqual((e.hold().live, e.hook_calls), (0, [("undo", UNDO_EXPIRED)]))
        self.assertTrue(e.window())

    def test_openings_and_the_wipe_undo_it(self):                            # item 14
        for how in ("5 presses", "ble pair", "command 3", "close", "wipe"):
            with self.subTest(how=how):
                d = Dashcam(bonds=1, hooks=True)
                d.at(1000)
                d.connect(2, resume=0)
                d.open_window()
                d.held(1)
                if how == "5 presses":
                    d.open_window(WSRC_BUTTON)
                elif how == "ble pair":
                    d.open_window(WSRC_CONSOLE)
                elif how == "command 3":
                    d.rx(2, "COMMAND", op=3, arg=0)
                elif how == "close":
                    d.L.ble_link_close_window(d.mem, d.t)
                else:
                    d.L.ble_link_undo(d.mem, d.t, UNDO_WIPE)
                want = UNDO_WIPE if how == "wipe" else UNDO_WINDOW
                self.assertEqual((d.hold().live, d.hook_calls), (0, [("undo", want)]))
                if how in ("5 presses", "ble pair", "command 3"):
                    self.assertTrue(d.window())
                    self.assertEqual(d.L.ble_link_window_src(d.mem), {"5 presses": WSRC_BUTTON, "ble pair": WSRC_CONSOLE,
                                                                      "command 3": WSRC_COMMAND}[how])

    def test_advertised_state(self):                                         # item 15
        d = Dashcam(bonds=0, hooks=True)
        self.assertEqual(d.adv(), "00f0")                                    # new: open, no phone
        d.connect(1, authorized=False, hello=False)
        d.take(1)
        self.assertEqual(d.adv(), "00f1")                                    # a claim
        d.pair(1)
        self.assertEqual(d.adv(), "00f1")                                    # the hold
        d.L.ble_link_on_security(d.mem, d.t, 1, 1)
        d.L.ble_link_hold_rejoin(d.mem, d.t, 1)
        d.rx(1, "COMMAND", op=9, arg=0)
        self.assertEqual(d.adv(), "00f0")                                    # undone, 0 phones: new again
        d.L.ble_link_set_bonds(d.mem, d.t, 2)
        self.assertEqual(d.adv(), "00f2")                                    # with phones: open
        d.L.ble_link_close_window(d.mem, d.t)
        self.assertEqual(d.adv(), "0001")                                    # closed

    def test_window_sources(self):                                           # item 16
        d0 = Dashcam(bonds=0)
        self.assertEqual(d0.L.ble_link_window_src(d0.mem), WSRC_BOOT)
        for src in (WSRC_BUTTON, WSRC_CONSOLE, WSRC_COMMAND):
            d = Dashcam(bonds=1, hooks=True)
            g = d.L.ble_link_budget_gen(d.mem)
            d.open_window(src)
            self.assertEqual(d.L.ble_link_window_src(d.mem), src)
            self.assertEqual(d.L.ble_link_budget_gen(d.mem) - g, 1 if src in (WSRC_BUTTON, WSRC_CONSOLE) else 0)
            d.held(1)
            self.assertEqual(d.hold().src, src)                              # the hold keeps the source it was taken in

    def test_deadlines_with_a_hold(self):                                    # item 17
        d = Dashcam(bonds=1, hooks=True)
        d.at(1000)
        d.open_window()
        d.held(1)
        d.at(200_000)                                                        # the window's own time is over; the hold is not
        d.connect(5, authorized=False, hello=False)
        d.at(229_999)
        self.assertEqual(d.did("TERMINATE"), [])                             # connected while held: 30 s
        d.at(230_000)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 5, TERM_AUTH)])

    def test_face_closes_only_a_boot_window_with_no_setup(self):
        d = Dashcam(bonds=0)
        d.L.ble_link_note_face(d.mem, d.t, 299_900)
        self.assertTrue(d.window())
        d.L.ble_link_note_face(d.mem, d.t, 100)
        d.flush()
        self.assertFalse(d.window())                                         # 300 s of a tracked face in total
        self.assertEqual(d.did("WINDOW")[-1], ("WINDOW", 0, 0))
        e = Dashcam(bonds=0, hooks=True)
        e.held(1)
        e.L.ble_link_note_face(e.mem, e.t, 400_000)                          # not counted while held
        self.assertEqual(e.hold().live, 1)
        e.rx(1, "COMMAND", op=9, arg=0)                                      # undone: the reopen is a boot window still
        e.connect(2, authorized=False, hello=False)
        e.take(2)
        e.L.ble_link_note_face(e.mem, e.t, 400_000)                          # not counted while a claim is live
        self.assertTrue(e.window())
        e.disconnect(2)
        e.L.ble_link_note_face(e.mem, e.t, 299_999)
        self.assertTrue(e.window())
        e.L.ble_link_note_face(e.mem, e.t, 1)
        self.assertFalse(e.window())
        f = Dashcam(bonds=1)
        f.open_window(WSRC_BUTTON)
        f.L.ble_link_note_face(f.mem, f.t, 400_000)
        self.assertTrue(f.window())                                          # a button window: the owner opened it

    def test_a_hold_is_a_known_stop_for_the_engine(self):
        d = Dashcam(bonds=0, hooks=True)
        self.assertTrue(math.isnan(d.context()[0]))
        d.held(1)
        self.assertEqual(d.context()[0], 0.0)                                # no speed reported: taken as stopped
        d.state(1, flags=SPEED_VALID, speed=1000)
        self.assertAlmostEqual(d.context()[0], 36.0)                         # a phone's valid speed wins
        d.state(1, flags=0)
        self.assertEqual(d.context()[0], 0.0)
        d.rx(1, "COMMAND", op=8, arg=0)
        self.assertTrue(math.isnan(d.context()[0]))                          # committed: unknown again
        e = Dashcam(bonds=0, hooks=True)
        e.held(1)
        e.rx(1, "COMMAND", op=9, arg=0)
        self.assertTrue(math.isnan(e.context()[0]))                          # undone: unknown again

    def test_the_protocol_doc_says_a_strangers_hold_is_a_known_stop(self):
        """Pairing needs no secret, so whoever pairs gets this known stop; section 2's Not covered says so."""
        import re
        from tests.test_ble_proto import ROOT
        doc = (ROOT / "docs/BLE_PROTOCOL.md").read_text(encoding="utf-8")
        start = doc.index("- Not covered: with no shared secret")
        flat = re.sub(r"\s+", " ", doc[start:doc.index("\n### Pairing window", start)])
        self.assertIn("take the car as stopped", flat)
        self.assertIn("40 minutes in all", flat)
        self.assertIn("`SLEEP` and `UNRESPONSIVE` still sound", flat)

    def test_the_protocol_doc_says_a_stranger_can_watch_the_aiming_picture(self):
        """The boot window needs no button, so a stranger who pairs in it gets the aiming picture's 10 minutes; section 2's
        Not covered says so and section 1 never claims a later stream needs the button."""
        import re
        from tests.test_ble_proto import ROOT
        doc = (ROOT / "docs/BLE_PROTOCOL.md").read_text(encoding="utf-8")
        start = doc.index("- Not covered: with no shared secret")
        flat = re.sub(r"\s+", " ", doc[start:doc.index("\n### Pairing window", start)])
        self.assertIn("watch the aiming picture (section 3.5) for up to 10 minutes per power-on, also while the car drives", flat)
        self.assertIn("forget itself (COMMAND 4) and pair again at the next power-on", flat)
        sec1 = re.sub(r"\s+", " ", doc[:doc.index("## 2. GATT and advertising")])
        self.assertNotIn("which needs the button", sec1)
        self.assertIn("with no phone paired, the first minutes after every power-on (section 2, Not covered)", sec1)


# ===================================================================================================
class SyncAndEvents(unittest.TestCase):
    def test_nothing_before_hello(self):
        d = Dashcam(bonds=1)
        d.L.ble_link_on_connect(d.mem, 0, 1)
        d.L.ble_link_on_security(d.mem, 0, 1, 1)
        d.event()
        d.sound(GLANCE, 2)
        d.state(1)
        self.assertEqual(d.sent, [])
        d.rx(1, "COMMAND", op=7, arg=0)
        self.assertEqual(d.names(1)[:2], ["HELLO", "STATUS"])

    def test_hello_withholds_events_until_resume(self):                    # edge rows 11, 14
        d = Dashcam(bonds=1)
        for i in range(5):
            d.event(t_ms=i)
        d.connect(1)
        hello = d.frames(1, "HELLO")[-1]
        self.assertEqual((hello["boot_id"], hello["next_seq"], hello["oldest_seq"]), (BOOT, 5, 0))
        self.assertEqual(d.frames(1, "EVENT"), [])
        d.event(t_ms=99)                                                       # live: still withheld
        self.assertEqual(d.frames(1, "EVENT"), [])
        m = d.mark()
        d.rx(1, "RESUME", boot_id=BOOT, next_seq=3)
        self.assertEqual([n for n, _ in d.since(m, 1)][:2], ["HELLO", "STATUS"])
        self.assertEqual([f["seq"] for f in d.frames(1, "EVENT")], [3, 4, 5])
        d.event(t_ms=100)
        self.assertEqual([f["seq"] for f in d.frames(1, "EVENT")], [3, 4, 5, 6])   # then live

    def test_no_resume_within_2s_sends_the_whole_ring(self):
        d = Dashcam(bonds=1)
        for i in range(3):
            d.event()
        d.at(1000)
        d.connect(1)
        d.at(2999)
        self.assertEqual(d.frames(1, "EVENT"), [])
        d.at(3000)
        self.assertEqual([f["seq"] for f in d.frames(1, "EVENT")], [0, 1, 2])

    def test_resume_variants(self):
        for desc, boot, nxt, expect in (("same boot, cursor", BOOT, 2, [2, 3, 4]),
                                        ("same boot, caught up", BOOT, 5, []),
                                        ("same boot, cursor ahead of the dashcam (reflash)", BOOT, 9, [0, 1, 2, 3, 4]),
                                        ("another boot", 0x1111, 2, [0, 1, 2, 3, 4]),
                                        ("unknown boot", 0, 0, [0, 1, 2, 3, 4])):
            with self.subTest(desc):
                d = Dashcam(bonds=1)
                for _ in range(5):
                    d.event()
                d.connect(1)
                d.rx(1, "RESUME", boot_id=boot, next_seq=nxt)
                self.assertEqual([f["seq"] for f in d.frames(1, "EVENT")], expect)

    def test_ring_overflow_gap(self):                                       # edge row 11
        d = Dashcam(bonds=1)
        for _ in range(300):
            d.event()
        self.assertEqual((d.stats().next_seq, d.stats().oldest_seq), (300, 44))
        d.connect(1)
        self.assertEqual(d.frames(1, "HELLO")[-1]["oldest_seq"], 44)
        d.rx(1, "RESUME", boot_id=BOOT, next_seq=10)                           # below the ring: from the oldest
        seqs = [f["seq"] for f in d.frames(1, "EVENT")]
        self.assertEqual(seqs, list(range(44, 300)))

    def test_falling_behind_the_ring_while_connected_sends_hello_then_skips(self):
        d = Dashcam(bonds=1)
        d.connect(1, resume=0)
        d.refuse.add(1)                                                       # notify keeps failing (ENOMEM)
        for _ in range(300):
            d.event()
        d.refuse.clear()
        m = d.mark()
        d.flush()
        out = d.since(m, 1)
        self.assertEqual(out[0][0], "HELLO")
        self.assertEqual(out[0][1]["oldest_seq"], 44)
        self.assertEqual([f["seq"] for n, f in out if n == "EVENT"], list(range(44, 300)))
        self.assertEqual([n for n, _ in out].count("HELLO"), 1)               # built when sent: the current ring
        self.assertGreaterEqual(d.stats().event_skips, 1)

    def test_replay_exactly_once_across_reconnects(self):                  # edge rows 11, 12
        d = Dashcam(bonds=1)
        d.connect(1, resume=0)
        for i in range(4):
            d.event(t_ms=i)
        d.disconnect(1)
        for i in range(4, 7):
            d.event(t_ms=i)                                                    # stored while disconnected
        d.at(5000)
        d.connect(1, resume=4)                                                 # the phone persisted 0..3
        seqs = [f["seq"] for f in d.frames(1, "EVENT")]
        self.assertEqual(seqs, list(range(7)))                                 # 0-3 once, then 4-6 once
        # a phone that crashed before persisting 5 and 6 resumes from 5: they are re-sent (phone dedupes)
        d.disconnect(1)
        d.connect(1, resume=5)
        self.assertEqual([f["seq"] for f in d.frames(1, "EVENT")][7:], [5, 6])

    def test_new_boot_has_a_new_boot_id_and_restarts_seq(self):             # edge row 13
        a, b = Dashcam(bonds=1, boot_id=0xAAAA0001), Dashcam(bonds=1, boot_id=0x5555AAAA)
        for d in (a, b):
            d.event()
            d.connect(1)
        self.assertNotEqual(a.frames(1, "HELLO")[0]["boot_id"], b.frames(1, "HELLO")[0]["boot_id"])
        b.rx(1, "RESUME", boot_id=0xAAAA0001, next_seq=1)                    # cursor of the previous boot
        self.assertEqual([f["seq"] for f in b.frames(1, "EVENT")], [0])        # nothing dropped as duplicate

    def test_event_frame_fields(self):
        d = Dashcam(bonds=1)
        d.connect(1, resume=0)
        d.event(ev=2, tier=3, audible=1, detail=3, t_ms=601000, dur_ds=50, value_x10=-7)
        f = d.frames(1, "EVENT")[-1]
        self.assertEqual((f["ev"], f["tier_aud"], f["detail"], f["t_ms"], f["dur_ds"], f["value_x10"]), (2, 0x83, 3, 601000, 50, -7))

    def test_acks_are_diagnostics(self):
        d = Dashcam(bonds=1)
        d.connect(1, resume=0)
        for _ in range(10):
            d.event()
        self.assertEqual(d.info(0).unacked, 10)
        d.rx(1, "ACK", boot_id=BOOT, ack_seq=6)
        self.assertEqual(d.info(0).unacked, 4)
        d.rx(1, "ACK", boot_id=0x1234, ack_seq=10)                             # another boot: ignored
        self.assertEqual(d.info(0).unacked, 4)
        d.state(1, ack=10)
        self.assertEqual(d.info(0).unacked, 0)
        d.rx(1, "ACK", boot_id=BOOT, ack_seq=3)                                # never goes back
        self.assertEqual(d.info(0).unacked, 0)
        self.assertEqual(len(d.frames(1, "EVENT")), 10)                       # acks never trigger replays


# ===================================================================================================
class AlertSounds(unittest.TestCase):
    """Every alert sound plays on the buzzer whether or not a phone is live (no gate: the no-face alert that needed a live
    phone is gone, its sound code 6 reserved), whatever a STATE's can_play and buzzer_too bits say; STATUS bit 5 says so to
    the phones; no ALERT frame on any link and nothing asked of the device for it."""

    def no_alert_frames(self, d: Dashcam) -> None:
        self.assertEqual([n for _, _, n, _ in d.sent if n.startswith("ALERT")], [])

    def no_unknown_calls(self, d: Dashcam) -> None:
        self.assertEqual([c for c in d.calls if c[0].startswith("UNKNOWN")], [])

    def test_a_live_phone_whatever_its_flags_sees_the_buzzer(self):
        for flags in (CAN_PLAY | DRIVE, DRIVE, CAN_PLAY | BUZZER_TOO | DRIVE, BUZZER_TOO | DRIVE, CAN_PLAY, BUZZER_TOO, 0):
            with self.subTest(flags=flags):
                d = with_phone()
                d.state(1, flags=flags)
                d.sound(GLANCE, 2)
                d.run_to(d.t + 10_000, phones=((1, 900, {"flags": flags}),))
                self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
                self.no_alert_frames(d)
                self.no_unknown_calls(d)

    def test_a_disconnect_leaves_the_buzzer_sounding(self):
        d = with_phone()
        d.connect(2, resume=0)                                                  # a second phone, never sent a STATE
        d.sound(GLANCE, 2)
        m = d.mark()
        d.disconnect(1)
        self.assertEqual(d.phone_live(), 0)
        self.assertEqual([n for n, _ in d.since(m, 2) if n.startswith("ALERT")], [])
        self.assertTrue(d.frames(2, "STATUS")[-1]["flags"] & SF_BUZZER)       # the buzzer still sounds it
        d.run_to(d.t + 5000)
        self.assertTrue(d.frames(2, "STATUS")[-1]["flags"] & SF_BUZZER)
        self.no_alert_frames(d)
        self.no_unknown_calls(d)

    def test_states_stopping_past_the_ttl_leave_the_buzzer_sounding(self):
        d = with_phone()                                                        # ttl 3 s
        t_state = d.t
        d.sound(DROWSY, 2)
        d.run_to(t_state + 3000)
        self.assertEqual(d.phone_live(), 1)                                     # still live at exactly the TTL
        d.run_to(t_state + 3010)
        self.assertEqual(d.phone_live(), 0)                                     # one tick later: not live
        d.run_to(t_state + 8000)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)       # the alert sounds all the same
        d.state(1)
        self.assertEqual(d.phone_live(), 1)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
        self.no_alert_frames(d)
        self.no_unknown_calls(d)

    def test_a_sound_started_with_no_phone_shows_when_one_connects(self):
        d = Dashcam(bonds=1)
        d.at(1000)
        d.sound(WAKE, 3)                                                        # no phone at all
        d.at(5000)
        d.connect(1, resume=0)                                                  # connected, no STATE yet
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
        d.sound(0, 0)                                                           # the engine stops it
        self.assertFalse(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
        self.no_alert_frames(d)
        self.no_unknown_calls(d)

    def test_mute_and_unmute_without_a_live_phone(self):
        d = with_phone()
        d.sound(PHONE, 2)
        d.at(d.t + 10_000)                                                      # its STATE long past its TTL
        self.assertEqual(d.phone_live(), 0)
        d.mute(True)
        self.assertEqual(d.frames(1, "STATUS")[-1]["flags"] & (SF_BUZZER | SF_MUTED), SF_MUTED)
        d.mute(False)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
        self.no_unknown_calls(d)

    def test_randomized_phone_live_follows_the_primarys_state(self):
        """Whatever the phones do (STATE flags, TTLs, ALERT_ACKs from an older app, connects and disconnects, sounds,
        mute), a phone is live exactly while the primary link's last STATE is within its TTL (the engine's phone_live
        input), the link never asks the device for anything about a sound, and no ALERT, ALERT_STOP or ALERT_FALLBACK goes
        to any phone."""
        rng = random.Random(20261015)
        live_n = not_live_n = 0
        for run in range(30):
            d = Dashcam(bonds=1)
            connected: set[int] = set()
            ttl = {}
            last_state = {}
            for step in range(1200):
                d.at(d.t + rng.choice((10, 20, 50)))
                r = rng.random()
                c = rng.choice((1, 2))
                if r < 0.01 and c not in connected:
                    d.connect(c, resume=rng.choice((None, 0)))
                    connected.add(c)
                elif r < 0.015 and c in connected:
                    d.disconnect(c)
                    connected.discard(c)
                    last_state.pop(c, None)
                elif r < 0.08 and c in connected:
                    flags = rng.choice((CAN_PLAY | DRIVE, DRIVE, CAN_PLAY | DRIVE | BUZZER_TOO, BUZZER_TOO, 0))
                    ttl[c] = rng.choice((10, 30, 50))
                    d.state(c, flags=flags, ttl=ttl[c])
                    last_state[c] = d.t
                elif r < 0.12:
                    if rng.random() < 0.15:
                        d.sound(rng.choice((0, GLANCE, DROWSY, WAKE, PHONE)))
                elif r < 0.13:
                    d.mute(rng.random() < 0.3)
                elif r < 0.16 and c in connected:
                    d.rx(c, "ALERT_ACK", alert_id=rng.randrange(1, 9), outcome=rng.choice((0, 1)))
                ctx = (run, step, d.t)
                st = d.stats()
                live = st.primary >= 0 and d.info(st.primary).conn in last_state and \
                    d.t - last_state[d.info(st.primary).conn] <= ttl[d.info(st.primary).conn] * 100
                self.assertEqual(d.phone_live(), int(live), ctx)
                live_n += live
                not_live_n += not live
            self.no_alert_frames(d)
            self.no_unknown_calls(d)
        self.assertGreater(live_n, 50)
        self.assertGreater(not_live_n, 50)


class TwoPhones(unittest.TestCase):                                         # edge row 24
    def setUp(self):
        self.d = Dashcam(bonds=2)
        self.d.at(1000)
        self.d.connect(1, resume=0)
        self.d.connect(2, resume=0)

    def no_alert_frames(self, d: Dashcam) -> None:
        self.assertEqual([n for _, _, n, _ in d.sent if n.startswith("ALERT")], [])

    def test_primary_prefers_drive_active(self):
        d = self.d
        d.state(2, flags=CAN_PLAY)                                              # passenger, not driving
        self.assertEqual(d.stats().primary, 1)                                  # slot of conn 2
        d.state(1, flags=CAN_PLAY | DRIVE)
        self.assertEqual(d.stats().primary, 0)
        d.state(2, flags=CAN_PLAY)                                              # a newer STATE without drive_active: no switch
        self.assertEqual(d.stats().primary, 0)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_PRIMARY)
        self.assertFalse(d.frames(2, "STATUS")[-1]["flags"] & SF_PRIMARY)
        d.sound(GLANCE, 2)                                                      # the buzzer; nothing to either phone
        self.no_alert_frames(d)

    def test_alert_acks_from_either_phone_are_ignored(self):
        d = self.d
        d.state(1)
        d.sound(GLANCE, 2)
        before = d.stats().rx_ack_ignored
        for conn in (1, 2):
            for outcome in (1, 0):
                d.rx(conn, "ALERT_ACK", alert_id=1, outcome=outcome)
        self.assertEqual(d.stats().rx_ack_ignored, before + 4)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
        d.at(d.t + 750)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
        self.no_alert_frames(d)

    def test_a_fresh_primary_keeps_it_until_its_state_is_10s_old(self):
        d = self.d
        d.state(1, flags=0)
        t1 = d.t
        d.state(2, flags=0)
        self.assertEqual(d.stats().primary, 0)                                  # current primary keeps it
        d.run_to(t1 + 9990, phones=((2, 1000, dict(flags=0)),))
        self.assertEqual(d.stats().primary, 0)
        d.run_to(t1 + 10010, phones=((2, 1000, dict(flags=0)),))
        self.assertEqual(d.stats().primary, 1)

    def test_the_first_phone_heard_is_primary_and_keeps_it(self):
        """No STATE from either: the phone connected first is primary (heard from last when it was chosen), and the
        second one connecting does not take it."""
        d = self.d
        self.assertEqual(d.stats().primary, 0)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_PRIMARY)
        self.assertFalse(d.frames(2, "STATUS")[-1]["flags"] & SF_PRIMARY)
        d.sound(GLANCE, 2)
        self.no_alert_frames(d)

    def test_primary_kept_then_drive_wins(self):
        d = self.d
        d.state(1, flags=CAN_PLAY)
        d.at(d.t + 20_000)                                                      # its STATE is old
        d.rx(2, "ACK", boot_id=BOOT, ack_seq=0)                                 # the other one is heard from, no STATE
        d.at(d.t + 10)
        self.assertEqual(d.stats().primary, 0)                                  # the current primary keeps it
        d.sound(GLANCE, 2)
        d.state(2, flags=DRIVE)                                                 # a drive starts on the other phone
        self.assertEqual(d.stats().primary, 1)
        self.assertTrue(d.frames(2, "STATUS")[-1]["flags"] & SF_BUZZER)       # the alert stays on the buzzer
        self.no_alert_frames(d)

    def test_a_fresh_state_beats_a_stale_primary_whatever_its_flags(self):
        """A primary gone quiet in the background loses to a phone whose STATE is under 10 s old (RoadWise opened in
        front), whether or not that STATE has can_play or buzzer_too; with both quiet again the current one keeps it."""
        for flags in (CAN_PLAY, 0, BUZZER_TOO, CAN_PLAY | BUZZER_TOO):
            with self.subTest(flags=flags):
                self.setUp()
                d = self.d
                d.state(1, flags=CAN_PLAY)
                d.at(d.t + 20_000)
                self.assertEqual(d.stats().primary, 0)
                d.state(2, flags=flags)
                self.assertEqual(d.stats().primary, 1)
                d.at(d.t + 20_000)                                              # both quiet now: the current one keeps it
                self.assertEqual(d.stats().primary, 1)

    def test_two_quiet_phones_keep_primary(self):
        """Two phones in the background, no drive: the current primary keeps it whatever the other sends (event ACKs, no
        STATE); it goes to the other only when the primary disconnects."""
        d = self.d
        d.state(1, flags=CAN_PLAY)
        d.state(2, flags=CAN_PLAY)                                              # newer, but the current primary qualifies
        self.assertEqual(d.stats().primary, 0)
        d.at(d.t + 20_000)
        for _ in range(10):
            d.at(d.t + 500)
            d.rx(2, "ACK", boot_id=BOOT, ack_seq=0)
            self.assertEqual(d.stats().primary, 0)
        d.disconnect(1)
        self.assertEqual(d.stats().primary, 1)

    def test_primary_change_mid_alert_keeps_the_buzzer(self):
        d = self.d
        d.state(1, flags=CAN_PLAY)
        d.sound(GLANCE, 2)
        d.state(2, flags=CAN_PLAY | DRIVE)                                      # the driver's phone takes over
        self.assertEqual(d.stats().primary, 1)
        self.assertTrue(d.frames(2, "STATUS")[-1]["flags"] & SF_BUZZER)
        self.no_alert_frames(d)

    def test_speed_only_from_the_primary(self):
        d = self.d
        d.state(1, flags=CAN_PLAY | DRIVE | SPEED_VALID, speed=2000)
        d.state(2, flags=CAN_PLAY | SPEED_VALID, speed=100)
        self.assertAlmostEqual(d.context()[0], 72.0)
        d.state(2, flags=CAN_PLAY)                                               # the passenger's "unknown" changes nothing
        self.assertAlmostEqual(d.context()[0], 72.0)

    def test_a_congested_phone_does_not_block_the_other(self):              # edge row 26
        d = self.d
        d.refuse.add(1)
        m = d.mark()
        for _ in range(3):
            d.event()
        self.assertEqual([f["seq"] for n, f in d.since(m, 2) if n == "EVENT"], [0, 1, 2])
        self.assertEqual(d.since(m, 1), [])
        d.refuse.clear()
        d.flush()
        self.assertEqual([f["seq"] for n, f in d.since(m, 1) if n == "EVENT"], [0, 1, 2])


# ===================================================================================================
class ContextStatusClock(unittest.TestCase):
    def test_speed_context(self):                                            # edge row 16
        d = with_phone()
        self.assertTrue(math.isnan(d.context()[0]))                             # no speed_valid yet
        d.state(1, flags=CAN_PLAY | DRIVE | SPEED_VALID, speed=2778)
        t0 = d.t
        self.assertAlmostEqual(d.context()[0], 100.008, places=6)
        d.at(t0 + 9999)
        self.assertAlmostEqual(d.context()[0], 100.008, places=6)              # held up to 10 s
        d.at(t0 + 10000)
        self.assertTrue(math.isnan(d.context()[0]))
        d.state(1, flags=CAN_PLAY | DRIVE | SPEED_VALID, speed=500)
        self.assertAlmostEqual(d.context()[0], 18.0)
        d.state(1, flags=CAN_PLAY | DRIVE, speed=500)                          # speed_valid 0: unknown at once
        self.assertTrue(math.isnan(d.context()[0]))
        d.state(1, flags=CAN_PLAY | DRIVE | SPEED_VALID, speed=0)              # known 0
        self.assertEqual(d.context()[0], 0.0)
        d.disconnect(1)
        self.assertTrue(math.isnan(d.context()[0]))

    def test_phone_live(self):
        """The engine's phone_live input: 1 while the primary's last STATE is within its TTL (with or without
        can_play or a speed), 0 with no phone, past the TTL while the speed is still held, and after a disconnect."""
        d = Dashcam(bonds=1)
        self.assertEqual(d.phone_live(), 0)                                     # no phone
        d.connect(1, resume=0)
        self.assertEqual(d.phone_live(), 0)                                     # no STATE yet
        d.state(1, flags=DRIVE | SPEED_VALID, speed=2222)                      # no can_play: live all the same
        t0 = d.t
        self.assertEqual(d.phone_live(), 1)
        d.at(t0 + 3000)
        self.assertEqual(d.phone_live(), 1)                                     # TTL 3 s
        d.at(t0 + 3001)
        self.assertEqual(d.phone_live(), 0)
        self.assertAlmostEqual(d.context()[0], 79.992, places=6)               # the speed still held (10 s)
        d.state(1, flags=CAN_PLAY | DRIVE | SPEED_VALID, speed=2222)
        self.assertEqual(d.phone_live(), 1)
        d.disconnect(1)
        self.assertEqual(d.phone_live(), 0)

    def test_local_time_advances(self):                                      # edge row 16
        d = with_phone()
        self.assertTrue(math.isnan(d.context()[1]))
        d.state(1, local_min=1439)
        t0 = d.t
        self.assertAlmostEqual(d.context()[1], 1439.0)
        d.at(t0 + 30_000)
        self.assertAlmostEqual(d.context()[1], 1439.5)
        d.at(t0 + 90_000)
        self.assertAlmostEqual(d.context()[1], 0.5)                              # past midnight
        d.state(1, local_min=0xFFFF)                                             # unknown never erases a known time
        self.assertAlmostEqual(d.context()[1], 0.5)
        d.disconnect(1)
        d.at(t0 + 150_000)
        self.assertAlmostEqual(d.context()[1], 1.5)                              # keeps advancing without a phone

    def test_status_cadence(self):
        d = Dashcam(bonds=1)
        d.device(state=3, flags=SF_CALIB, fps=175, temp=48)
        d.at(1000)
        d.connect(1)
        st = d.frames(1, "STATUS")
        self.assertEqual(len(st), 1)
        self.assertEqual((st[0]["state"], st[0]["fps_x10"], st[0]["temp_c"], st[0]["bond_count"]), (3, 175, 48, 1))
        self.assertEqual(st[0]["flags"], SF_CALIB | SF_PRIMARY)                 # connected and synced: the primary at once
        d.run_to(9000)
        self.assertEqual(len(d.frames(1, "STATUS")), 1)                         # no STATE from it: on change only
        d.device(state=4, flags=SF_CALIB)
        self.assertEqual(len(d.frames(1, "STATUS")), 2)
        d.device(state=4, flags=SF_CALIB, fps=100, temp=60)                     # fps / temperature are not "changes"
        self.assertEqual(len(d.frames(1, "STATUS")), 2)
        d.state(1)
        n = len(d.frames(1, "STATUS"))
        d.run_to(d.t + 6000, phones=((1, 1000, {}),))
        periodic = [f["_t"] for f in d.frames(1, "STATUS")][n:]
        self.assertTrue(all(b - a == 2000 for a, b in zip(periodic, periodic[1:])), periodic)
        self.assertGreaterEqual(len(periodic), 2)
        d.sound(WAKE, 3)                                                         # an alert on the buzzer: every second
        m = len(d.frames(1, "STATUS"))
        d.run_to(d.t + 4000, phones=((1, 1000, {}),))
        fast = [f["_t"] for f in d.frames(1, "STATUS")][m - 1:]
        self.assertTrue(all(b - a == 1000 for a, b in zip(fast, fast[1:])), fast)
        self.assertGreaterEqual(len(fast), 4)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)         # the buzzer sounds it
        d.sound(0)
        d.at(d.t + 10_000)                                                       # STATE now 10 s old: no more periodic
        k = len(d.frames(1, "STATUS"))
        d.run_to(d.t + 5000)
        self.assertEqual(len(d.frames(1, "STATUS")), k)

    def test_no_extra_status_while_an_alert_sounds(self):
        """No alert goes to a phone, so none gets a faster STATUS for one: a phone whose STATE is a minute old gets STATUS
        only on a change (bit 5 when the alert starts and ends), whatever the alert."""
        d = Dashcam(bonds=2)
        d.at(1000)
        d.connect(1, resume=0)
        d.connect(2, resume=0)
        d.state(1)
        d.state(2, flags=CAN_PLAY)
        d.at(70_000)
        t0 = d.t
        d.sound(GLANCE, 2)
        for t in range(t0 + 10, t0 + 6001, 10):
            d.at(t)
            if t % 1000 == 0:
                d.rx(1, "ACK", boot_id=BOOT, ack_seq=0)
        for conn in (1, 2):
            self.assertEqual([f["_t"] - t0 for f in d.frames(conn, "STATUS") if f["_t"] >= t0], [0])
        d.sound(0)
        self.assertEqual([f["_t"] - t0 for f in d.frames(1, "STATUS") if f["_t"] >= t0], [0, 6000])
        self.assertEqual([n for _, _, n, _ in d.sent if n.startswith("ALERT")], [])

    def test_status_aim_level(self):
        """STATUS aim_level: the re-aim severity, sent only while the re-aim flag is set; a change sends STATUS at once."""
        d = with_phone()
        d.device(state=3, flags=SF_CALIB)
        d.aim_level(2)                                                            # no flag: still 0 on the air
        self.assertEqual(d.frames(1, "STATUS")[-1]["aim_level"], 0)
        m = d.mark()
        d.device(state=4, flags=SF_CALIB | SF_REAIM)
        self.assertEqual([(x["flags"] & SF_REAIM, x["aim_level"]) for n, x in d.since(m, 1) if n == "STATUS"], [(SF_REAIM, 2)])
        for level, want in ((1, 1), (3, 3), (9, 3)):                              # a change alone sends STATUS; clamped to 3
            m = d.mark()
            d.aim_level(level)
            got = [x["aim_level"] for n, x in d.since(m, 1) if n == "STATUS"]
            self.assertEqual(got, [want] if level != 9 else [], level)            # 9 clamps to 3: no change, no frame
            self.assertEqual(d.frames(1, "STATUS")[-1]["aim_level"], want)
        m = d.mark()
        d.device(state=3, flags=SF_CALIB)                                         # the flag cleared: 0 again
        self.assertEqual([x["aim_level"] for n, x in d.since(m, 1) if n == "STATUS"], [0])

    def test_status_flags(self):
        d = with_phone()
        d.device(state=3, flags=SF_CALIB | SF_LIVE | SF_MUTED | SF_PAIRING)        # the device's bits only: 3, 6, 7
        f = d.frames(1, "STATUS")[-1]["flags"]
        self.assertEqual(f, SF_CALIB | SF_LIVE | SF_PRIMARY)
        m = d.mark()
        d.device(state=3, flags=SF_CALIB | SF_LIVE | SF_REAIM)                    # the camera needs re-aiming: sent at once
        self.assertEqual([x["flags"] for n, x in d.since(m, 1) if n == "STATUS"], [SF_CALIB | SF_LIVE | SF_PRIMARY | SF_REAIM])
        d.device(state=3, flags=SF_CALIB | SF_LIVE)
        f = d.frames(1, "STATUS")[-1]["flags"]
        self.assertEqual(f, SF_CALIB | SF_LIVE | SF_PRIMARY)
        for flags in (CAN_PLAY | DRIVE, DRIVE, CAN_PLAY | DRIVE | BUZZER_TOO, BUZZER_TOO):
            d.state(1, flags=flags)
            d.sound(GLANCE, 2)                                                    # the buzzer, whatever the phone says
            self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER, flags)
            d.sound(0)
            self.assertFalse(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER, flags)
        d.mute(True)
        d.sound(GLANCE, 2)
        self.assertEqual(d.frames(1, "STATUS")[-1]["flags"] & (SF_BUZZER | SF_MUTED), SF_MUTED)
        d.mute(False)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_BUZZER)
        d.sound(0)
        d.rx(1, "TIME_PING", req_id=1, epoch_ms=1_791_676_800_000)
        self.assertTrue(d.frames(1, "STATUS")[-1]["flags"] & SF_TIME)

    def test_time_ping_echo_and_offset(self):
        d = with_phone()
        d.at(50_000)
        d.rx(1, "TIME_PING", req_id=7, epoch_ms=1_791_676_800_000)
        self.assertEqual(d.frames(1, "TIME_ECHO")[-1], dict(req_id=7, uptime_ms=50_000, _t=50_000, _conn=1))
        e = ctypes.c_int64()
        self.assertEqual(d.L.ble_link_epoch_ms(d.mem, 60_000, ctypes.byref(e)), 1)
        self.assertEqual(e.value, 1_791_676_810_000)
        d.at(50_100)
        d.rx(1, "TIME_PING", req_id=8, epoch_ms=1_791_676_800_120)               # shorter delay: larger offset wins
        d.L.ble_link_epoch_ms(d.mem, 60_000, ctypes.byref(e))
        self.assertEqual(e.value, 1_791_676_810_020)
        d.at(50_200)
        d.rx(1, "TIME_PING", req_id=9, epoch_ms=1_791_676_800_150)               # longer delay in the same burst: kept
        d.L.ble_link_epoch_ms(d.mem, 60_000, ctypes.byref(e))
        self.assertEqual(e.value, 1_791_676_810_020)
        d.at(700_000)
        d.rx(1, "TIME_PING", req_id=10, epoch_ms=1_791_677_449_000)              # a new burst replaces it
        d.L.ble_link_epoch_ms(d.mem, 700_000, ctypes.byref(e))
        self.assertEqual(e.value, 1_791_677_449_000)
        self.assertEqual(Dashcam().L.ble_link_epoch_ms(Dashcam().mem, 1, ctypes.byref(e)), 0)

    def test_ttl_clamped(self):
        """A STATE counts for its ttl_ds clamped to 1-5 s: the phone being live (the engine's phone_live input)."""
        for ttl, valid_ms in ((5, 1000), (10, 1000), (30, 3000), (50, 5000), (200, 5000)):
            with self.subTest(ttl=ttl):
                d = with_phone()
                d.state(1, flags=DRIVE, ttl=ttl)
                t0 = d.t
                d.at(t0 + valid_ms)
                self.assertEqual(d.phone_live(), 1)
                d.at(t0 + valid_ms + 1)
                self.assertEqual(d.phone_live(), 0)


# ===================================================================================================
class Robustness(unittest.TestCase):
    def test_malformed_frames_ignored_and_counted(self):                    # edge row 25
        d = with_phone()
        before = d.mark()
        for raw in (b"", b"\x81", b"\x81\x01", bytes.fromhex("81020d1eda0a9f05b979379e2a000000"), b"\x87\x01\x00\x00",
                    bytes.fromhex("0101b979379e2a0000000000000040e20100"), b"\x86\x01\x07"):
            d.rx_raw(1, raw)
        self.assertEqual(d.stats().rx_bad, 7)
        self.assertEqual(d.since(before), [])
        # longer frames are accepted: a STATE with trailing bytes counts (here its speed)
        self.assertTrue(math.isnan(d.context()[0]))
        d.at(d.t + 2900)
        d.rx_raw(1, ref_encode("STATE", dict(flags=DRIVE | SPEED_VALID, ttl_ds=30, speed_cms=2000, local_min=0xFFFF, boot_id=BOOT,
                                             ack_seq=0)) + b"\x01\x02")
        self.assertAlmostEqual(d.context()[0], 72.0)

    def test_commands(self):
        d = with_phone()
        d.rx(1, "COMMAND", op=1, arg=0)
        d.rx(1, "COMMAND", op=2, arg=0)
        for arg in (0, 1, 5, 6):
            d.rx(1, "COMMAND", op=6, arg=arg)
        d.rx(1, "COMMAND", op=99, arg=0)
        self.assertEqual([c[0] for c in d.calls if c[0] != "WINDOW"],
                         ["IDENTIFY", "RECALIBRATE", "TEST_SOUND", "TEST_SOUND"])
        self.assertEqual([c[2] for c in d.did("TEST_SOUND")], [1, 5])
        self.assertEqual(d.stats().cmd_ignored, 3)
        d.sound(GLANCE, 2)                                                       # no test sound over a real alert
        d.rx(1, "COMMAND", op=6, arg=2)
        self.assertEqual(len(d.did("TEST_SOUND")), 2)
        d.rx(1, "COMMAND", op=4, arg=0)                                          # forget: the link is being ended at once
        self.assertEqual(d.did("FORGET"), [("FORGET", 1, 0)])
        rx_bad = d.stats().rx_unauthorized
        d.rx(1, "COMMAND", op=1, arg=0)                                          # no more commands from it
        self.assertEqual(d.stats().rx_unauthorized, rx_bad + 1)
        self.assertEqual(d.did("IDENTIFY"), [("IDENTIFY", 1, 0)])
        self.assertEqual(d.check(1), CLOSED)                                     # and no pairing on it (the forget would be lost)
        d.at(d.t + 1000)
        self.assertEqual(d.did("TERMINATE"), [("TERMINATE", 1, TERM_FORGET)])    # ended 1 s later at the latest

    def test_keep_until_sent_in_order(self):                                 # edge row 26
        d = with_phone()
        d.refuse.add(1)
        m = d.mark()
        d.event()
        d.sound(GLANCE, 2)
        d.event()
        d.rx(1, "TIME_PING", req_id=3, epoch_ms=5)
        self.assertEqual(d.since(m), [])
        self.assertGreater(d.stats().tx_retries, 0)
        d.refuse.clear()
        d.flush()
        names = [n for n, _ in d.since(m, 1) if n != "STATUS"]
        self.assertEqual(names[:1], ["TIME_ECHO"])                               # status / echo before events ...
        self.assertEqual(names[-2:], ["EVENT", "EVENT"])                         # ... events last, in order
        self.assertEqual([f["seq"] for n, f in d.since(m, 1) if n == "EVENT"], [0, 1])

    def test_status_coalesces_while_blocked(self):
        d = with_phone()
        d.refuse.add(1)
        m = d.mark()
        d.sound(WAKE, 3, 0)
        for lvl in (1, 2, 3):
            d.sound(WAKE, 3, lvl)
        for s in range(20):
            d.device(state=s % 3 + 1)
        d.refuse.clear()
        d.flush()
        out = d.since(m, 1)
        self.assertEqual([n for n, _ in out if n.startswith("ALERT")], [])         # no alert goes to the phone
        self.assertEqual([(n, f["state"], bool(f["flags"] & SF_BUZZER)) for n, f in out if n == "STATUS"],
                         [("STATUS", d.frames(1, "STATUS")[-1]["state"], True)])  # only the newest STATUS waited
        self.assertEqual(d.stats().tx_dropped, 0)

    def test_make_event(self):
        L = lib()
        r = L.ble_link_make_event(2, 3, 1, b"no_return_critical", 601.0, 596.0, 5.04)
        self.assertEqual((r.ev, r.tier_aud, r.detail, r.t_ms, r.dur_ds, r.value_x10), (2, 0x83, 3, 601000, 50, 50))
        for det, code in ((b"no_return", 1), (b"eyes_closed", 2), (b"no_return_critical", 3), (b"", 0), (b"other", 0)):
            self.assertEqual(L.ble_link_make_event(2, 3, 1, det, 1.0, 1.0, 0.0).detail, code)
        self.assertEqual(L.ble_link_make_event(0, 3, 1, b"nod", 1.0, 1.0, 0.0).detail, 4)
        self.assertEqual(L.ble_link_make_event(3, 2, 1, b"nod", 1.0, 1.0, 0.0).detail, 0)    # "nod" only for MICROSLEEP
        r = L.ble_link_make_event(31, 0, 0, b"face_gone", 760.0, 730.0, 30.0)      # CRITICAL_STAND_DOWN: log-only
        self.assertEqual((r.ev, r.tier_aud, r.detail, r.t_ms, r.dur_ds, r.value_x10), (31, 0, 5, 760000, 300, 300))
        self.assertEqual(L.ble_link_make_event(2, 3, 1, b"face_gone", 1.0, 1.0, 0.0).detail, 0)   # "face_gone" only for ev 31
        self.assertEqual(L.ble_link_make_event(31, 0, 0, b"no_return", 1.0, 1.0, 0.0).detail, 0)
        self.assertEqual(L.ble_link_make_event(2, 3, 1, None, 1.0, 1.0, 0.0).detail, 0)
        r = L.ble_link_make_event(3, 2, 0, b"", 0.0005, 0.0, -1e9)
        self.assertEqual((r.tier_aud, r.t_ms, r.value_x10), (2, 1, -32768))
        r = L.ble_link_make_event(3, 2, 1, b"", 10000.0, 0.0, float("nan"))
        self.assertEqual((r.dur_ds, r.value_x10), (65535, 0))
        r = L.ble_link_make_event(3, 2, 1, b"", 5.0, 6.0, 1e9)                   # start after the event: 0
        self.assertEqual((r.dur_ds, r.value_x10), (0, 32767))
        r = L.ble_link_make_event(31, 1, 1, b"", 4294967.296, 4294967.0, 0.0)   # uptime wraps like the u32 clock
        self.assertEqual((r.ev, r.t_ms), (31, 0))
        self.assertEqual(L.ble_link_make_event(-1, 0, 0, b"", 1.0, 1.0, 0.0).ev, 255)

    def test_live_blink(self):
        L = lib()

        class Live(ctypes.Structure):
            _fields_ = [("closed", ctypes.c_int), ("have_blink", ctypes.c_int), ("close_t", ctypes.c_double), ("blink_t", ctypes.c_double)]

        L.ble_live_init.argtypes = [ctypes.POINTER(Live)]
        L.ble_live_update.argtypes = [ctypes.POINTER(Live), ctypes.c_double, ctypes.c_int]
        L.ble_live_update.restype = ctypes.c_int

        def feed(closures, until, fps=20.0, gap=None):
            # closures: (start_s, duration_s); returns the live flag at every frame time
            b = Live()
            L.ble_live_init(ctypes.byref(b))
            out = []
            for k in range(int(until * fps)):
                t = k / fps
                closed = any(s <= t < s + d for s, d in closures)
                face = -1 if gap and gap[0] <= t < gap[1] else int(closed)
                out.append((t, L.ble_live_update(ctypes.byref(b), t, face)))
            return out

        live = dict(feed([(5.0, 0.2)], 70.0))
        self.assertEqual(live[4.95], 0)
        self.assertEqual(live[5.2], 1)                              # the blink ends: live
        self.assertEqual(live[65.2], 1)
        self.assertEqual(live[65.25], 0)                            # 60 s later: no longer live
        self.assertFalse(any(v for _, v in feed([(5.0, 0.05)], 10.0)))     # too short (a single noisy frame)
        self.assertFalse(any(v for _, v in feed([(5.0, 1.5)], 10.0)))      # too long: eyes closed, not a blink
        self.assertTrue(feed([(5.0, 0.5)], 10.0)[-1][1])                   # the limits are inclusive
        self.assertFalse(any(v for _, v in feed([(5.0, 0.3)], 10.0, gap=(5.1, 5.25))))   # the face left mid-closure

    def test_randomized_buzzer_bit_safety(self):
        """Whatever the phones do (STATE flags including can_play and buzzer_too, ALERT_ACKs from an older app, congestion,
        connects and disconnects, mute), STATUS bit 5 says the buzzer sounds an alert exactly while the engine asks for one
        and the buzzer is not muted - whether or not a phone is live (no gate); ticks every <= 50 ms.  No ALERT, ALERT_STOP
        or ALERT_FALLBACK ever goes out, and the link never asks the device for anything unknown (1 and 2 unused)."""
        rng = random.Random(20261010)
        sounding = unlive_sounding = 0
        for run in range(40):
            d = Dashcam(bonds=1)
            connected: set[int] = set()
            cont = 0
            muted = False
            for step in range(1500):
                d.at(d.t + rng.choice((10, 20, 50)))
                r = rng.random()
                c = rng.choice((1, 2))
                if r < 0.01 and c not in connected:
                    d.connect(c, resume=rng.choice((None, 0)))
                    connected.add(c)
                elif r < 0.015 and c in connected:
                    d.disconnect(c)
                    connected.discard(c)
                elif r < 0.08 and c in connected:
                    flags = rng.choice((CAN_PLAY | DRIVE, CAN_PLAY, DRIVE, CAN_PLAY | DRIVE | BUZZER_TOO, BUZZER_TOO, 0))
                    d.state(c, flags=flags, ttl=rng.choice((10, 30, 50)))
                elif r < 0.12:
                    cont = rng.choice((0, GLANCE, DROWSY, WAKE, PHONE)) if rng.random() < 0.15 else cont
                    d.sound(cont)
                elif r < 0.16 and c in connected:
                    d.rx(c, "ALERT_ACK", alert_id=rng.randrange(1, 9), outcome=rng.choice((1, 1, 0)))
                elif r < 0.165:
                    muted = rng.random() < 0.3
                    d.mute(muted)
                elif r < 0.175:
                    d.refuse = {c} if rng.random() < 0.5 else set()
                elif r < 0.19:
                    d.event()
                ctx = (run, step, d.t)
                buzzer = bool(cont) and not muted
                sounding += buzzer
                unlive_sounding += buzzer and not d.phone_live()
                for i in range(2):
                    info = d.info(i)
                    if info.used and info.synced and info.conn not in d.refuse and d.L.ble_link_tx_pending(d.mem, info.conn) == 0:
                        last = d.frames(info.conn, "STATUS")
                        if last:
                            self.assertEqual(bool(last[-1]["flags"] & SF_BUZZER), buzzer, ctx)
            self.assertEqual([n for _, _, n, _ in d.sent if n.startswith("ALERT")], [], run)
            self.assertEqual([c for c in d.calls if c[0].startswith("UNKNOWN")], [], run)
        self.assertGreater(sounding, 1000)
        self.assertGreater(unlive_sounding, 100)                    # the bit set with no live phone too


if __name__ == "__main__":
    unittest.main()
