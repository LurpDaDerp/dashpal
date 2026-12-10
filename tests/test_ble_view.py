"""The setup's aiming stream (firmware/xiao_esp32s3_sense/main/ble_view.c through ble_link.c; docs/BLE_PROTOCOL.md sections
3.4 and 3.5) on the host: every gate and their order, the query that never starts, the drive refusal from any link (a
phone's speed is no gate: reason 2 is never sent), the aiming budget across holds (given again only by a button or console window, never by an undo), the image credits
and pacing, the records for each MTU byte for byte against the shared vectors, the keepalive, the AIM pacing, the stop at
the hold's commit, undo and expiry, and the wipe of the image buffer at every stop; compact pictures (COMMAND 10 arg 3):
whole or compact, the header kept and wiped, the record counts per MTU, the run's diagnostics, and a randomized stream
reassembled by the Python phone."""

from __future__ import annotations

import ctypes
import json
import math
import random
import unittest
from pathlib import Path

from tests import dp_phone as dp
from tests.test_ble_link import (CAN_PLAY, DRIVE, R_EXPIRED, R_OK, SPEED_VALID, U8, U16, U32, WSRC_BUTTON, WSRC_COMMAND,
                                 WSRC_CONSOLE, Dashcam, lib)

ROOT = Path(__file__).resolve().parents[1]
V3 = json.loads((ROOT / "tests/ble_vectors.json").read_text())["v3"]

OK, NOT_ALLOWED, MOVING, R_DRIVE, BUDGET, BUSY, CAMERA, MEMORY, NO_STATE, HOLD_ENDED, MTU = range(11)
START, STOP, QUERY, START_COMPACT = 1, 0, 2, 3
CREDITS = 4                        # BLE_VIEW_CREDITS
WHOLE_EVERY = 16                   # BLE_VIEW_WHOLE_EVERY
BUDGET_MS, FRESH_MS = 600_000, 3000
GRACE_MS = 5000                    # BLE_VIEW_GRACE_MS: a running stream rides out NO_STATE or CAMERA this long
MAX_JPEG = 6144
PERIOD_MS = 28                     # BLE_VIEW_MIN_PERIOD_MS: below the vision board's 33 ms (30/s), which sets the rate
I8 = ctypes.c_int8


class Aim(ctypes.Structure):
    _fields_ = [("seq", U8), ("score", U8), ("hint", U8), ("flags", U8), ("iod", U8), ("yaw", I8), ("pitch", I8)]


class ViewInfo(ctypes.Structure):
    _fields_ = [("on", ctypes.c_int), ("conn", ctypes.c_int), ("unacked", ctypes.c_uint), ("used_ms", U32), ("left_s", U32)]


_RUN = ["offered", "gated", "busy", "taken", "replaced", "credit_waits", "sent", "acked", "lost", "whole", "compact", "whole_b",
        "compact_b", "records", "hdr_saved", "ack_ms_sum", "ack_n"]


class Run(ctypes.Structure):       # ble_view_run_t
    _fields_ = [("t0", U32), ("t1", U32), ("mtu", U16)] + [(n, U32) for n in _RUN]


class RunInfo(ctypes.Structure):   # ble_view_run_info_t
    _fields_ = [("r", Run), ("on", ctypes.c_int)] + [(n, U32) for n in ("dur_ms", "whole_mean_b", "compact_mean_b", "rec_x10",
                                                                      "ack_ms_mean", "fps5_x10", "fps_x10")]


_BOUND = False


def vlib():
    global _BOUND
    L = lib()
    if not _BOUND:
        P = ctypes.c_void_p
        L.ble_link_set_mtu.argtypes = [P, U32, U16, U16]
        L.ble_link_set_view_buffer.argtypes = [P, P, ctypes.c_size_t]
        L.ble_link_view_device.argtypes = [P, U32, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.ble_link_view_aim.argtypes = [P, U32, ctypes.POINTER(Aim)]
        L.ble_link_view.argtypes = [P]
        L.ble_link_view.restype = P
        L.ble_link_view_info.argtypes = [P, U32, ctypes.POINTER(ViewInfo)]
        L.ble_link_tx_pending.argtypes = [P, U16]
        L.ble_link_tx_pending.restype = U32
        L.ble_view_wants_frame.argtypes = [P, U32]
        L.ble_view_wants_frame.restype = ctypes.c_int
        L.ble_view_begin_frame.argtypes = [P, U32]
        L.ble_view_begin_frame.restype = U32
        L.ble_view_put_image.argtypes = [P, U32, U32, ctypes.c_char_p, ctypes.c_size_t]
        L.ble_view_put_image.restype = ctypes.c_int
        L.ble_view_put_image_k.argtypes = [P, U32, U32, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
        L.ble_view_put_image_k.restype = ctypes.c_int
        L.ble_view_next.argtypes = [P, U32, P, ctypes.c_size_t, ctypes.POINTER(U16)]
        L.ble_view_next.restype = ctypes.c_int
        L.ble_view_sent.argtypes = [P, U32, ctypes.c_int]
        L.ble_view_on.argtypes = [P]
        L.ble_view_on.restype = ctypes.c_int
        L.ble_view_quality.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
        L.ble_view_quality.restype = ctypes.c_int
        L.ble_view_downscale.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, P]
        L.ble_view_downscale.restype = ctypes.c_int
        L.ble_view_score_byte.argtypes = [ctypes.c_double, ctypes.c_double]
        L.ble_view_score_byte.restype = ctypes.c_uint8
        L.ble_view_jpeg_header_len.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        L.ble_view_jpeg_header_len.restype = ctypes.c_size_t
        L.ble_view_run_info.argtypes = [P, U32, ctypes.POINTER(RunInfo)]
        L.ble_link_sizeof.restype = ctypes.c_size_t
        _BOUND = True
    return L


class Cam(Dashcam):
    """The link core with a view buffer, a phone 1 under the setup hold (MTU 247, its STATE fresh) and helpers that play
    the device's encoder and the NimBLE VIEW notifications."""

    def __init__(self, src: int = WSRC_BUTTON, buffer: bool = True, bonds: int = 1, mtu: int = 247, state: bool = True):
        super().__init__(bonds=bonds, hooks=True)
        vlib()
        self.buf = ctypes.create_string_buffer(MAX_JPEG)
        if buffer:
            self.L.ble_link_set_view_buffer(self.mem, self.buf, MAX_JPEG)
        self.V = self.L.ble_link_view(self.mem)
        self.records: list[tuple[int, int, bytes]] = []        # (t, conn, record)
        self.vblock = False
        self.at(1000)
        self.open_window(src)
        self.held(1)
        self.mtu(1, mtu)
        if state:
            self.state(1, flags=0)

    def mtu(self, conn: int, mtu: int) -> None:
        self.L.ble_link_set_mtu(self.mem, self.t, conn, mtu)
        self.flush()

    def aim(self, arg: int, conn: int = 1) -> None:
        self.rx(conn, "COMMAND", op=10, arg=arg)

    def vack(self, frame: int, conn: int = 1) -> None:
        self.rx(conn, "COMMAND", op=11, arg=frame)

    def views(self, conn: int = 1) -> list[tuple[int, int, int]]:
        return [(f["on"], f["reason"], f["left_s"]) for f in self.frames(conn, "VIEW_STATE")]

    def last_view(self, conn: int = 1) -> tuple[int, int]:
        return self.views(conn)[-1][:2]

    def on(self) -> bool:
        return bool(self.L.ble_view_on(self.V))

    def info(self) -> ViewInfo:   # type: ignore[override]
        i = ViewInfo()
        self.L.ble_link_view_info(self.mem, self.t, ctypes.byref(i))
        return i

    def device(self, camera: int = 1, usb: int = 0, memory: int = 1) -> None:   # type: ignore[override]
        self.L.ble_link_view_device(self.mem, self.t, camera, usb, memory)
        self.flush()

    def offer(self, n: int = 3000) -> int:
        """The back end offers a frame: when one is wanted the encoder hands back a stand-in JPEG of n bytes"""
        return self.offer_jpeg(dp.jpeg_gen(n, 1))

    def offer_jpeg(self, jpeg: bytes, k: int = -1) -> int:
        """The vision board offers that picture: its frame number when it is taken, else 0"""
        tok = self.L.ble_view_begin_frame(self.V, self.t)
        if not tok:
            return 0
        return self.L.ble_view_put_image_k(self.V, self.t, tok, jpeg, len(jpeg), k)

    def run(self) -> RunInfo:
        r = RunInfo()
        self.L.ble_view_run_info(self.V, self.t, ctypes.byref(r))
        return r

    def memory(self) -> bytes:
        """every byte of the link core (the view core's state, the stored header included) and the image buffer"""
        return ctypes.string_at(self.mem, self.L.ble_link_sizeof()) + self.buf.raw

    def drain(self, limit: int = 10_000) -> list[bytes]:
        """NimBLE takes every VIEW record (none while vblock)"""
        out = []
        rec = ctypes.create_string_buffer(512)
        conn = U16()
        for _ in range(limit):
            n = self.L.ble_view_next(self.V, self.t, rec, 512, ctypes.byref(conn))
            if n <= 0:
                break
            ok = not self.vblock
            self.L.ble_view_sent(self.V, self.t, int(ok))
            if not ok:
                break
            r = rec.raw[:n]
            out.append(r)
            self.records.append((self.t, conn.value, r))
        return out

    def keep(self, t: int, conn: int = 1, flags: int = 0, speed: int = 0, step: int = 50) -> None:
        """tick to t, the phone sending STATE every 900 ms"""
        self.run_to(t, step=step, phones=((conn, 900, {"flags": flags, "speed": speed}),))


def setup_frames(c: Cam, mark: int) -> list[str]:
    return [n for n, f in c.since(mark, 1) if n in ("VIEW_STATE", "SETUP_RESULT")]


def started(**kw) -> Cam:
    c = Cam(**kw)
    c.aim(START)
    assert c.last_view() == (1, OK), c.views()
    return c


class Gates(unittest.TestCase):
    def test_start_answers_and_lights(self):
        c = started()
        self.assertTrue(c.on())
        self.assertEqual(c.did("VIEW"), [("VIEW", 1, 1)])
        left = c.views()[-1][2]
        self.assertEqual(left, 600)                                          # min(budget 600 s, hold 600 s), whole seconds
        c.aim(START)                                                          # still on: answered on again, nothing new
        self.assertEqual((c.last_view(), len(c.did("VIEW"))), ((1, OK), 1))
        c.aim(STOP)
        self.assertEqual((c.last_view(), c.on()), ((0, OK), False))
        self.assertEqual(c.did("VIEW")[-1], ("VIEW", 1, 0))
        c.aim(STOP)                                                           # every COMMAND 10 is answered
        self.assertEqual(len(c.views()), 4)
        c.aim(7)                                                              # unknown arg: ignored and counted
        self.assertEqual((len(c.views()), c.stats().cmd_ignored), (4, 1))

    def test_query_never_starts(self):
        c = Cam()
        c.aim(QUERY)
        self.assertEqual((c.last_view(), c.on(), c.did("VIEW")), ((1, OK), False, []))
        c.mtu(1, 99)
        c.aim(QUERY)
        self.assertEqual((c.last_view(), c.on()), ((0, MTU), False))

    def test_every_gate_refuses_with_its_reason(self):
        cases = []
        c = Cam()                                                            # a committed phone on another link
        c.connect(2, resume=0)
        c.mtu(2, 247)
        c.state(2, flags=0)
        c.aim(START, conn=2)
        cases.append((c.last_view(2), (0, NOT_ALLOWED)))
        c = Cam(src=WSRC_COMMAND)                                            # "Add another phone": never the picture
        c.aim(START)
        cases.append((c.last_view(), (0, NOT_ALLOWED)))
        c = Cam(mtu=99)
        c.aim(START)
        cases.append((c.last_view(), (0, MTU)))
        c = Cam(mtu=100)
        c.aim(START)
        cases.append((c.last_view(), (1, OK)))
        c = Cam(state=False)
        c.aim(START)
        cases.append((c.last_view(), (0, NO_STATE)))
        c = Cam()
        c.at(c.t + FRESH_MS)                                                 # its STATE is 3 s old
        c.aim(START)
        cases.append((c.last_view(), (0, NO_STATE)))
        c = Cam()
        c.state(1, flags=DRIVE)
        c.aim(START)
        cases.append((c.last_view(), (0, R_DRIVE)))
        c = Cam()
        c.state(1, flags=SPEED_VALID, speed=5000)                            # a moving speed without a drive: no gate
        c.aim(START)
        cases.append((c.last_view(), (1, OK)))
        c = Cam()
        c.device(usb=1)
        c.aim(START)
        cases.append((c.last_view(), (0, BUSY)))
        c = Cam()
        c.device(camera=0)
        c.aim(START)
        cases.append((c.last_view(), (0, CAMERA)))
        c = Cam()
        c.device(memory=0)
        c.aim(START)
        cases.append((c.last_view(), (0, MEMORY)))
        c = Cam(buffer=False)
        c.aim(START)
        cases.append((c.last_view(), (0, MEMORY)))
        for got, want in cases:
            self.assertEqual(got, want)

    def test_gate_order(self):
        """not_allowed, hold_ended, mtu, no_state, drive, budget, busy, camera, memory: the first failing one"""
        c = Cam(mtu=50, state=False)
        c.aim(START)
        self.assertEqual(c.last_view(), (0, MTU))                            # mtu before no_state
        c = Cam()
        c.connect(2, resume=0)
        c.state(2, flags=DRIVE | SPEED_VALID, speed=500)
        c.at(c.t + FRESH_MS)                                                 # own STATE stale: no_state before drive
        c.state(2, flags=DRIVE | SPEED_VALID, speed=500)
        c.aim(START)
        self.assertEqual(c.last_view(), (0, NO_STATE))
        c.state(1, flags=0)
        c.aim(START)
        self.assertEqual(c.last_view(), (0, R_DRIVE))                        # drive before busy
        c.state(2, flags=SPEED_VALID, speed=500)                             # moving, no drive: no gate
        c.device(camera=0, usb=1, memory=0)
        c.aim(START)
        self.assertEqual(c.last_view(), (0, BUSY))
        c.device(camera=0, usb=0, memory=0)
        c.aim(START)
        self.assertEqual(c.last_view(), (0, CAMERA))
        self.assertEqual(c.stats().cmd_ignored, 0)

    def test_a_moving_speed_neither_refuses_nor_stops_it(self):            # item 19
        """A phone's speed is no gate: a fresh STATE with speed_valid at any speed, from the streaming link or another,
        without drive_active, neither stops a running stream nor refuses a start; VIEW_STATE reason 2 is never sent."""
        for conn in (1, 2):
            for speed in (139, 5000, 65535):
                c = started()
                c.connect(2, resume=0)
                c.state(conn, flags=SPEED_VALID, speed=speed)
                self.assertTrue(c.on(), (conn, speed))
                c.keep(c.t + 2000, flags=SPEED_VALID, speed=speed)
                self.assertTrue(c.on(), (conn, speed))
                self.assertNotIn(MOVING, [v[1] for v in c.views()], (conn, speed))
        c = Cam()
        c.state(1, flags=SPEED_VALID, speed=5000)
        c.aim(QUERY)
        self.assertEqual(c.last_view(), (1, OK))
        c.aim(START)
        self.assertEqual((c.on(), c.last_view()), (True, (1, OK)))
        c = started()
        c.connect(2, resume=0)
        c.state(2, flags=SPEED_VALID, speed=900)
        self.assertTrue(c.on())
        c = started()
        c.connect(2, resume=0)
        c.at(c.t + 10)
        c.L.ble_link_on_security(c.mem, c.t, 2, 0)                           # not authenticated: its STATE is not read
        c.L.ble_link_on_security(c.mem, c.t, 2, 1)
        c.keep(c.t + 2000)
        self.assertTrue(c.on())

    def test_drive_from_any_link_stops_it(self):                           # item 20
        c = started()
        c.connect(2, resume=0)
        c.state(2, flags=CAN_PLAY | DRIVE)
        self.assertEqual((c.on(), c.last_view()), (False, (0, R_DRIVE)))
        c = started()
        c.state(1, flags=DRIVE)
        self.assertEqual(c.last_view(), (0, R_DRIVE))

    def test_keepalive(self):                                              # item 24
        c = started()
        c.at(c.t + FRESH_MS - 1)
        self.assertTrue(c.on())
        c.at(c.t + 1)                                                        # stale: the grace starts
        self.assertTrue(c.on())
        c.at(c.t + GRACE_MS - 1)
        self.assertTrue(c.on())
        c.at(c.t + 1)
        self.assertEqual((c.on(), c.last_view()), (False, (0, NO_STATE)))

    def test_a_late_state_inside_the_grace_keeps_it(self):
        c = started()
        c.run_to(c.t + FRESH_MS + 2000)                                      # 2 s into the grace
        self.assertTrue(c.on())
        c.rx(1, "COMMAND", op=10, arg=2)                                     # asked meanwhile: answered as on
        self.assertEqual(c.last_view(), (1, OK))
        c.state(1, flags=CAN_PLAY)                                           # the late STATE
        c.at(c.t + FRESH_MS - 1)
        self.assertTrue(c.on())
        c.run_to(c.t + GRACE_MS)                                             # a new grace, from its own start
        self.assertTrue(c.on())

    def test_the_safety_gates_stop_it_at_once_inside_the_grace(self):
        c = started()
        c.connect(3, resume=0)
        c.at(c.t + FRESH_MS + 1000)                                          # phone 1 stale: in its grace
        self.assertTrue(c.on())
        c.state(3, flags=SPEED_VALID, speed=200)                             # another phone: moving, no drive: no gate
        self.assertTrue(c.on())
        c.state(3, flags=DRIVE)                                              # another phone: a drive
        self.assertEqual((c.on(), c.last_view()), (False, (0, R_DRIVE)))
        c = started()
        c.device(camera=0)
        c.at(c.t + 1000)
        self.assertTrue(c.on())
        c.state(1, flags=DRIVE)
        self.assertEqual((c.on(), c.last_view()), (False, (0, R_DRIVE)))

    def test_mtu_drop_and_camera_stop_it(self):
        c = started()
        c.mtu(1, 90)
        self.assertEqual(c.last_view(), (0, MTU))
        c = started()
        c.device(camera=0)                                                   # a vision-board gap: ridden out ...
        self.assertTrue(c.on())
        c.keep(c.t + GRACE_MS - 1)
        self.assertTrue(c.on())
        c.device(camera=1)                                                   # ... back in time
        c.keep(c.t + 2 * GRACE_MS)
        self.assertTrue(c.on())
        c = started()
        c.device(camera=0)
        c.keep(c.t + GRACE_MS)                                               # ... or not
        self.assertEqual((c.on(), c.last_view()), (False, (0, CAMERA)))
        c = started()
        c.device(usb=1)
        self.assertEqual(c.last_view(), (0, BUSY))


class HoldEnds(unittest.TestCase):
    def test_commit_stops_it_first(self):
        c = started()
        m = c.mark()
        c.rx(1, "COMMAND", op=8, arg=0)
        self.assertEqual(setup_frames(c, m), ["VIEW_STATE", "SETUP_RESULT"])
        self.assertEqual((c.last_view(), c.on()), ((0, HOLD_ENDED), False))
        c.aim(START)                                                          # committed: a paired phone, it may re-aim
        self.assertEqual((c.last_view(), c.did("VIEW")[-1]), ((1, OK), ("VIEW", 1, 2)))

    def test_cancel_stops_it(self):
        c = started()
        m = c.mark()
        c.rx(1, "COMMAND", op=9, arg=0)
        self.assertEqual(setup_frames(c, m), ["SETUP_RESULT", "VIEW_STATE"])
        self.assertEqual((c.last_view(), c.on()), ((0, HOLD_ENDED), False))

    def test_expiry_tells_the_view_before_the_result(self):
        c = started()
        c.keep(1000 + 600_000 - 100)
        self.assertTrue(c.on())
        m = c.mark()
        c.keep(1000 + 600_000 + 100)
        self.assertEqual(setup_frames(c, m), ["VIEW_STATE", "SETUP_RESULT"])
        self.assertEqual(c.last_view(), (0, HOLD_ENDED))
        self.assertEqual(c.results(1)[-1][:2], (9, R_EXPIRED))

    def test_link_gone_stops_it_silently(self):
        for how in ("disconnect", "drop", "rekey"):
            c = started()
            m = c.mark()
            if how == "disconnect":
                c.disconnect(1)
            elif how == "drop":
                c.L.ble_link_drop_session(c.mem, c.t, 1)
            else:
                c.L.ble_link_on_rekey(c.mem, c.t, 1)
            c.flush()
            self.assertFalse(c.on(), how)
            self.assertEqual([n for n, f in c.since(m) if n == "VIEW_STATE"], [], how)
            self.assertEqual(c.did("VIEW")[-1], ("VIEW", 1, 0), how)

    def test_window_opening_undoes_and_stops(self):
        c = started()
        c.open_window(WSRC_BUTTON)                                           # 5 presses during the setup
        self.assertEqual((c.on(), c.last_view()), (False, (0, HOLD_ENDED)))


class Budget(unittest.TestCase):                                         # item 21
    def test_budget_across_holds_and_its_reset(self):
        c = started()
        c.keep(c.t + 300_000)
        self.assertTrue(c.on())
        self.assertEqual(c.info().used_ms // 1000, 300)
        c.aim(QUERY)
        self.assertLessEqual(c.views()[-1][2], 300)                           # left_s counts down
        c.rx(1, "COMMAND", op=9, arg=0)                                      # cancel: the window reopens, same budget
        c.keep(c.t + 1100)
        self.assertFalse(c.on())
        c.disconnect(1)
        c.held(3)                                                            # another hold, a new phone
        c.mtu(3, 247)
        c.state(3, flags=0)
        c.aim(START, conn=3)
        self.assertEqual(c.last_view(3)[0], 1)
        self.assertLessEqual(c.views(3)[-1][2], 300)
        c.keep(c.t + 300_000, conn=3)
        self.assertEqual((c.on(), c.last_view(3)), (False, (0, BUDGET)))
        c.aim(START, conn=3)
        self.assertEqual(c.last_view(3), (0, BUDGET))
        self.assertEqual(c.views(3)[-1][2], 0)
        # a console window ("ble pair") gives it again (and undoes this hold); the next setup may aim again
        c.open_window(WSRC_CONSOLE)
        c.keep(c.t + 1100, conn=3)
        c.disconnect(3)
        c.held(4)
        c.mtu(4, 247)
        c.state(4, flags=0)
        c.aim(START, conn=4)
        self.assertEqual(c.last_view(4), (1, OK))

    def test_an_undo_never_gives_it_back(self):
        c = started()
        c.keep(c.t + 550_000)
        c.rx(1, "COMMAND", op=9, arg=0)
        c.keep(c.t + 1100)
        c.disconnect(1)
        c.held(3)
        c.mtu(3, 247)
        c.state(3, flags=0)
        c.aim(START, conn=3)
        self.assertEqual(c.views(3)[-1][:2], (1, OK))
        self.assertLessEqual(c.views(3)[-1][2], 50)

    def test_left_s_is_the_hold_when_shorter(self):
        c = Cam()
        c.keep(c.t + 500_000)                                                 # the hold has 100 s left
        c.aim(START)
        self.assertEqual(c.views()[-1][:2], (1, OK))
        self.assertIn(c.views()[-1][2], (99, 100))


class PairedCam(Cam):
    """The link core with a view buffer and phone 2 paired before (no setup hold, no window): MTU 247, its STATE fresh."""

    def __init__(self, mtu: int = 247, state: bool = True):   # pylint: disable=super-init-not-called
        Dashcam.__init__(self, bonds=1, hooks=True)
        vlib()
        self.buf = ctypes.create_string_buffer(MAX_JPEG)
        self.L.ble_link_set_view_buffer(self.mem, self.buf, MAX_JPEG)
        self.V = self.L.ble_link_view(self.mem)
        self.records = []
        self.vblock = False
        self.at(1000)
        self.connect(2, resume=0)
        self.mtu(2, mtu)
        if state:
            self.state(2, flags=0)


def re_aiming(**kw) -> PairedCam:
    c = PairedCam(**kw)
    c.aim(START, conn=2)
    assert c.last_view(2) == (1, OK), c.views(2)
    return c


class ReAim(unittest.TestCase):
    """A paired phone's re-aim: the same picture outside setup, while no setup hold lasts (BLE_DO_VIEW arg 2: the device
    plays the camera-view sound), with the same gates but the hold's own."""

    def test_a_paired_phone_starts_it_outside_setup(self):
        c = re_aiming()
        self.assertTrue(c.on())
        self.assertEqual(c.did("VIEW"), [("VIEW", 2, 2)])                   # a re-aim stream: arg 2
        self.assertEqual(c.views(2)[-1][2], 600)                             # left_s: the aiming budget alone
        c.aim(START, conn=2)                                                 # still on
        self.assertEqual((c.last_view(2), len(c.did("VIEW"))), ((1, OK), 1))
        c.aim(STOP, conn=2)
        self.assertEqual((c.last_view(2), c.on()), ((0, OK), False))
        self.assertEqual(c.did("VIEW")[-1], ("VIEW", 2, 0))

    def test_query_never_starts(self):
        c = PairedCam()
        c.aim(QUERY, conn=2)
        self.assertEqual((c.last_view(2), c.on(), c.did("VIEW")), ((1, OK), False, []))

    def test_the_gates(self):
        cases = []
        c = PairedCam(mtu=99)
        c.aim(START, conn=2)
        cases.append((c.last_view(2), (0, MTU)))
        c = PairedCam(state=False)
        c.aim(START, conn=2)
        cases.append((c.last_view(2), (0, NO_STATE)))
        c = PairedCam()
        c.state(2, flags=DRIVE)
        c.aim(START, conn=2)
        cases.append((c.last_view(2), (0, R_DRIVE)))
        c = PairedCam()
        c.state(2, flags=SPEED_VALID, speed=5000)                            # a moving speed without a drive: no gate
        c.device(usb=1)
        c.aim(START, conn=2)
        cases.append((c.last_view(2), (0, BUSY)))
        c = PairedCam()
        c.device(camera=0)
        c.aim(START, conn=2)
        cases.append((c.last_view(2), (0, CAMERA)))
        for got, want in cases:
            self.assertEqual(got, want)

    def test_drive_and_keepalive_stop_it_a_speed_does_not(self):
        c = re_aiming()
        c.connect(3, resume=0)                                               # another phone reports a drive
        c.state(3, flags=DRIVE)
        self.assertEqual((c.on(), c.last_view(2)), (False, (0, R_DRIVE)))
        c = re_aiming()
        c.state(2, flags=SPEED_VALID, speed=200)
        self.assertTrue(c.on())
        c = re_aiming()
        c.at(c.t + FRESH_MS)
        self.assertTrue(c.on())
        c.at(c.t + GRACE_MS)
        self.assertEqual((c.on(), c.last_view(2)), (False, (0, NO_STATE)))

    def test_a_setup_hold_stops_it_and_refuses_it(self):
        c = re_aiming()
        c.open_window(WSRC_BUTTON)                                          # 5 presses, then a new phone sets up
        c.held(1)                                                            # at once, no link tick needed
        self.assertEqual((c.on(), c.last_view(2)), (False, (0, NOT_ALLOWED)))
        self.assertEqual(c.did("VIEW")[-1], ("VIEW", 2, 0))
        c.aim(START, conn=2)
        self.assertEqual(c.last_view(2), (0, NOT_ALLOWED))

    def test_the_link_gone_stops_it_silently(self):
        c = re_aiming()
        m = c.mark()
        c.disconnect(2)
        self.assertFalse(c.on())
        self.assertEqual([n for n, f in c.since(m) if n == "VIEW_STATE"], [])
        self.assertEqual(c.did("VIEW")[-1], ("VIEW", 2, 0))

    def test_the_setup_phone_may_re_aim_after_its_commit_on_the_same_budget(self):
        c = started()
        c.keep(c.t + 200_000)
        c.rx(1, "COMMAND", op=8, arg=0)                                      # the setup commits: its stream ends ...
        self.assertEqual((c.last_view(), c.on()), ((0, HOLD_ENDED), False))
        c.state(1, flags=0)
        c.aim(START)                                                         # ... and the paired phone re-aims
        self.assertEqual(c.last_view(), (1, OK))
        self.assertEqual(c.did("VIEW")[-1], ("VIEW", 1, 2))
        self.assertIn(c.views()[-1][2], (399, 400))                         # the budget is shared

    def test_the_budget_runs_out(self):
        c = re_aiming()
        c.keep(c.t + 600_000, conn=2)
        self.assertEqual((c.on(), c.last_view(2)), (False, (0, BUDGET)))
        c.aim(START, conn=2)
        self.assertEqual(c.views(2)[-1], (0, BUDGET, 0))


class Images(unittest.TestCase):
    def test_credits_and_pacing(self):                                     # item 22
        c = started()
        self.assertEqual(c.offer(), 1)
        self.assertEqual(c.offer(), 0)                                        # PERIOD_MS since the last capture
        c.drain()
        c.at(c.t + PERIOD_MS - 1)
        self.assertEqual(c.offer(), 0)
        c.at(c.t + 1)
        self.assertEqual(c.offer(), 2)
        c.drain()
        t2 = c.t                                                              # frame 2's last record went out then
        for fr in (3, 4):
            c.at(c.t + 250)
            self.assertEqual(c.offer(), fr)
            c.drain()
        self.assertEqual(c.info().unacked, CREDITS)                           # 4 unacknowledged
        c.at(c.t + 250)
        self.assertEqual(c.offer(), 5)                                        # taken: it waits for a credit
        self.assertEqual(c.drain(), [])
        c.at(c.t + 250)
        self.assertEqual(c.offer(), 5)                                        # the newer one replaces it, under its number
        self.assertEqual((c.run().r.replaced, c.run().r.credit_waits), (1, 1))
        c.vack(1)
        recs = c.drain()                                                      # a credit: the newest picture goes at once
        self.assertEqual({r[2] for r in recs}, {5})
        self.assertEqual(c.info().unacked, CREDITS)
        c.at(t2 + 1499)
        self.assertEqual(c.offer(), 6)
        self.assertEqual(c.drain(), [])
        c.at(t2 + 1500)                                                       # frame 2 lost after 1.5 s: its credit frees
        c.state(1, flags=0)
        self.assertEqual({r[2] for r in c.drain()}, {6})
        self.assertEqual(c.run().r.lost, 1)
        c.vack(99)                                                            # unknown: ignored
        self.assertEqual(c.info().unacked, CREDITS)

    def test_a_picture_being_sent_is_never_replaced(self):
        c = started(mtu=100)
        jpeg = dp.jpeg_gen(3000, 1)
        self.assertEqual(c.offer_jpeg(jpeg), 1)
        rec = ctypes.create_string_buffer(512)
        conn = U16()
        n = c.L.ble_view_next(c.V, c.t, rec, 512, ctypes.byref(conn))       # its first record out ...
        c.L.ble_view_sent(c.V, c.t, 1)
        c.at(c.t + 100)
        self.assertEqual(c.offer(500), 0)                                     # ... the buffer is busy: refused at the offer
        self.assertEqual(c.run().r.busy, 1)
        asm = dp.ViewAssembler()
        asm.put(rec.raw[:n])
        for r in c.drain():
            asm.put(r)
        self.assertEqual(asm.images, [(1, jpeg)])

    def test_records_match_the_vectors(self):                              # item 23
        for v in V3["view"]["chunks"]:
            c = Cam(mtu=v["mtu"])
            c.aim(START)
            jpeg = bytes.fromhex(v["jpeg"])
            want = [bytes.fromhex(r) for r in v["records"]]
            frame = 0
            while frame != v["frame"]:                                       # number the stream up to the vector's frame
                tok = c.L.ble_view_begin_frame(c.V, c.t)
                self.assertTrue(tok)
                img = jpeg if frame + 1 == v["frame"] else dp.jpeg_gen(100, 1)
                k = v["orient"] & 3 if v["orient"] else -1                   # the FRAME's quarter turns, or unknown
                frame = c.L.ble_view_put_image_k(c.V, c.t, tok, img, len(img), k)
                got = c.drain()
                c.vack(frame)
                c.keep(c.t + 250)
            self.assertEqual(got, want, v["desc"])
            self.assertEqual(len(want[0]) - 8, v["data_max"])

    def test_every_record_carries_its_pictures_orientation(self):
        c = started(mtu=185)
        for k, want in ((1, 0x81), (-1, 0x00), (3, 0x83), (0, 0x80), (7, 0x00)):
            tok = c.L.ble_view_begin_frame(c.V, c.t)
            self.assertTrue(tok)
            jpeg = dp.jpeg_gen(2000, 1)
            fr = c.L.ble_view_put_image_k(c.V, c.t, tok, jpeg, len(jpeg), k)
            recs = c.drain()
            self.assertGreater(len(recs), 1)
            self.assertEqual({r[3] for r in recs}, {want}, k)
            asm = dp.ViewAssembler()                                         # a receiver that ignores byte 3 still reassembles
            for r in recs:
                asm.put(r)
            self.assertEqual(asm.images, [(fr, jpeg)])
            c.vack(fr)
            c.keep(c.t + 100)

    def test_reassembly_and_wrap(self):
        c = started(mtu=185)
        asm = dp.ViewAssembler()
        seen = []
        for k in range(300):
            n = 1 + (k * 37) % MAX_JPEG
            tok = c.L.ble_view_begin_frame(c.V, c.t)
            jpeg = dp.jpeg_gen(n, k % 255 + 1)
            fr = c.L.ble_view_put_image(c.V, c.t, tok, jpeg, len(jpeg))
            seen.append(fr)
            for r in c.drain():
                asm.put(r)
            self.assertEqual(asm.images[-1], (fr, jpeg))                     # reassembled byte for byte
            self.assertTrue(all(len(r) <= 185 - 23 for _, _, r in c.records[-50:]))
            c.vack(fr)
            c.keep(c.t + 250)
        self.assertEqual(seen[:3], [1, 2, 3])
        self.assertEqual(seen[254:257], [255, 1, 2])                          # 255 wraps to 1, never 0

    def test_a_restarted_stream_numbers_from_1_and_the_phone_forgets(self):
        c = started()
        asm = dp.ViewAssembler()
        for _ in range(3):
            fr = c.offer(500)
            for r in c.drain():
                asm.put(r)
            c.vack(fr)
            c.keep(c.t + 250)
        self.assertEqual([f for f, _ in asm.images], [1, 2, 3])
        c.aim(STOP)
        self.assertEqual(c.last_view(), (0, 0))
        stale = dp.ViewAssembler()                                            # a phone that kept its completed frames
        stale.done[:] = asm.done
        asm.start()                                                           # section 3.4: before asking for a new stream
        c.aim(START)
        self.assertEqual(c.last_view(), (1, 0))
        fr = c.offer(700)
        self.assertEqual(fr, 1)                                               # every stream numbers its images from 1
        recs = c.drain()
        for r in recs:
            asm.put(r)
            stale.put(r)
        self.assertEqual(asm.images[-1], (1, dp.jpeg_gen(700, 1)))
        self.assertEqual(asm.acks[-1], 1)
        self.assertEqual((stale.images, stale.acks), ([], []))               # ignored: never acknowledged, no picture
        from tests.test_ble_proto import ROOT
        doc = (ROOT / "docs/BLE_PROTOCOL.md").read_text(encoding="utf-8")
        sec = " ".join(doc[doc.index("### 3.4 VIEW records"):doc.index("### 3.5 The aiming stream")].split())
        self.assertIn("each time it asks for a start (COMMAND 10 `arg` 1 or 3) while its stream is not on, the phone forgets "
                      "the frames it completed and drops its open images unacknowledged, and forgets the header it holds", sec)

    def test_refused_notify_offers_the_same_record(self):
        c = started()
        c.offer(1000)
        rec = ctypes.create_string_buffer(512)
        conn = U16()
        n1 = c.L.ble_view_next(c.V, c.t, rec, 512, ctypes.byref(conn))
        r1 = rec.raw[:n1]
        c.L.ble_view_sent(c.V, c.t, 0)
        n2 = c.L.ble_view_next(c.V, c.t, rec, 512, ctypes.byref(conn))
        self.assertEqual(rec.raw[:n2], r1)
        self.assertEqual(conn.value, 1)
        self.assertEqual(c.L.ble_view_next(c.V, c.t, rec, 50, ctypes.byref(conn)), 0)   # no room: nothing

    def test_acked_mid_image_sends_no_more_of_it(self):
        c = started(mtu=100)
        c.offer(3000)
        rec = ctypes.create_string_buffer(512)
        conn = U16()
        c.L.ble_view_next(c.V, c.t, rec, 512, ctypes.byref(conn))
        c.L.ble_view_sent(c.V, c.t, 1)
        c.vack(1)                                                             # the phone gave it up
        self.assertEqual(c.L.ble_view_next(c.V, c.t, rec, 512, ctypes.byref(conn)), 0)
        self.assertEqual(c.info().unacked, 0)

    def test_encoder_results_from_another_stream_are_ignored(self):
        c = started()
        tok = c.L.ble_view_begin_frame(c.V, c.t)
        c.aim(STOP)
        c.aim(START)
        jpeg = dp.jpeg_gen(500, 1)
        self.assertEqual(c.L.ble_view_put_image(c.V, c.t, tok, jpeg, len(jpeg)), 0)
        self.assertEqual(c.L.ble_view_put_image(c.V, c.t, 0, jpeg, len(jpeg)), 0)
        tok = c.L.ble_view_begin_frame(c.V, c.t)
        self.assertEqual(c.L.ble_view_put_image(c.V, c.t, tok, bytes(MAX_JPEG + 1), MAX_JPEG + 1), 0)   # too long: dropped
        c.at(c.t + 250)
        tok = c.L.ble_view_begin_frame(c.V, c.t)
        self.assertEqual(c.L.ble_view_put_image(c.V, c.t, tok, None, 0), 0)                              # the encoder dropped it
        c.at(c.t + 250)
        tok = c.L.ble_view_begin_frame(c.V, c.t)
        self.assertTrue(tok)
        c.at(c.t + 1000)                                                      # never handed back: given up
        c.state(1, flags=0)
        self.assertTrue(c.L.ble_view_wants_frame(c.V, c.t))

    def test_tx_frames_go_first(self):
        c = started()
        c.refuse.add(1)
        c.aim(QUERY)                                                          # a VIEW_STATE waits for the phone
        self.assertGreater(c.L.ble_link_tx_pending(c.mem, 1), 0)
        c.refuse.clear()
        c.flush()
        self.assertEqual(c.L.ble_link_tx_pending(c.mem, 1), 0)

    def test_stop_wipes_the_buffer(self):                                  # item 26
        for stop in ("command", "commit", "drive", "disconnect"):
            c = started()
            c.offer(MAX_JPEG)
            self.assertNotEqual(c.buf.raw, bytes(MAX_JPEG))
            if stop == "command":
                c.aim(STOP)
            elif stop == "commit":
                c.rx(1, "COMMAND", op=8, arg=0)
            elif stop == "drive":
                c.state(1, flags=DRIVE)
            else:
                c.disconnect(1)
            self.assertFalse(c.on(), stop)
            self.assertEqual(c.buf.raw, bytes(MAX_JPEG), stop)
            rec = ctypes.create_string_buffer(512)
            self.assertEqual(c.L.ble_view_next(c.V, c.t, rec, 512, ctypes.byref(U16())), 0, stop)
            self.assertFalse(c.L.ble_view_wants_frame(c.V, c.t), stop)


def pic(body: int = 300, seed: int = 1, hdr: int = 600, frame: int = 1) -> bytes:
    """a picture with a parseable header of hdr bytes (the simulator's VIEWJ stand-in) and body bytes behind it"""
    return dp.jpeg_gen_h(hdr + body, frame, hdr, seed)


class Compact(unittest.TestCase):
    """compact pictures (docs/BLE_PROTOCOL.md section 3.4): COMMAND 10 arg 3, the first and every 16th picture whole, a
    changed or unparseable or oversized header whole, kind 2's total and offset over the body, the header kept only inside
    the stream and wiped at its stop, the records per MTU, the run's diagnostics, and a randomized stream"""

    def send(self, c: Cam, jpeg: bytes, asm: dp.ViewAssembler | None = None, ack: bool = True) -> tuple[int, list[bytes]]:
        """offer jpeg PERIOD_MS after the last, drain it, the phone reassembles and acknowledges it"""
        c.at(c.t + PERIOD_MS)
        fr = c.offer_jpeg(jpeg)
        self.assertTrue(fr)
        recs = c.drain()
        if asm is not None:
            for r in recs:
                asm.put(r)
        if ack:
            c.vack(fr)
        return fr, recs

    def kinds(self, c: Cam, pictures: list[bytes], asm: dp.ViewAssembler | None = None) -> list[int]:
        return [self.send(c, p, asm)[1][0][0] for p in pictures]

    def test_arg_3_starts_as_arg_1_does_and_takes_compact_pictures(self):
        answers = []
        for arg, want in ((START, [1, 1, 1]), (START_COMPACT, [1, 2, 2])):
            c = Cam()
            c.aim(arg)
            answers.append(c.views())
            self.assertEqual(self.kinds(c, [pic(), pic(), pic()]), want, arg)
        self.assertEqual(answers[0], answers[1])                             # the same VIEW_STATE
        self.assertEqual(answers[0][0][:2], (1, OK))
        c = Cam(state=False)                                                 # the same gates: no STATE, refused
        c.aim(START_COMPACT)
        self.assertEqual(c.last_view(), (0, NO_STATE))
        c = Cam()
        c.aim(QUERY)
        self.assertFalse(c.on())

    def test_a_restart_with_the_other_arg_switches_the_mode(self):
        c = Cam()
        c.aim(START_COMPACT)
        asm = dp.ViewAssembler()
        self.assertEqual(self.kinds(c, [pic(), pic()], asm), [1, 2])
        c.aim(START)                                                         # whole pictures only from now
        self.assertEqual(c.last_view(), (1, OK))
        self.assertEqual(self.kinds(c, [pic(), pic()], asm), [1, 1])
        c.aim(START_COMPACT)                                                 # compact again: a whole one first
        self.assertEqual(self.kinds(c, [pic(), pic(), pic()], asm), [1, 2, 2])
        self.assertEqual([img for _, img in asm.images], [pic()] * 7)
        self.assertEqual(c.L.ble_view_on(c.V), 1)
        self.assertEqual(c.run().r.t0, 1000)                                 # one stream all along

    def test_the_first_and_every_16th_picture_go_whole(self):
        c = Cam()
        c.aim(START_COMPACT)
        asm = dp.ViewAssembler()
        got = self.kinds(c, [pic(frame=k % 200 + 1) for k in range(50)], asm)
        self.assertEqual(got, ([1] + [2] * (WHOLE_EVERY - 1)) * 3 + [1, 2])
        self.assertEqual([img for _, img in asm.images], [pic(frame=k % 200 + 1) for k in range(50)])

    def test_a_changed_header_goes_whole(self):
        c = Cam()
        c.aim(START_COMPACT)
        asm = dp.ViewAssembler()
        seq = [pic(seed=1), pic(seed=1), pic(seed=2), pic(seed=2), pic(seed=1), pic(hdr=601), pic(hdr=601), pic(seed=1)]
        self.assertEqual(self.kinds(c, seq, asm), [1, 2, 1, 2, 1, 1, 2, 1])
        self.assertEqual([img for _, img in asm.images], seq)
        one = bytearray(pic(seed=3))                                         # one byte of the table differs: compared, never assumed
        two = bytearray(one)
        two[300] ^= 0x01
        self.assertEqual(self.kinds(c, [bytes(one), bytes(two), bytes(two)]), [1, 1, 2])

    def test_an_unparseable_or_oversized_header_goes_whole(self):
        c = Cam()
        c.aim(START_COMPACT)
        bad = [dp.jpeg_gen(900, 1), pic(hdr=1025), pic(hdr=1100), b"\xff\xd8\xff\xd0" + pic()[4:], pic(body=0)[:-3] + b"\xff\xd9"]
        self.assertEqual([c.L.ble_view_jpeg_header_len(j, len(j)) for j in bad[:3]], [0, 0, 0])
        self.assertEqual(c.L.ble_view_jpeg_header_len(pic(hdr=1024), len(pic(hdr=1024))), 1024)
        for j in bad:
            self.assertEqual(self.kinds(c, [j, j]), [1, 1], j[:8].hex())
        self.assertEqual(self.kinds(c, [pic(), dp.jpeg_gen(900, 1), pic()]), [1, 1, 1])   # a whole one without a header: none kept
        self.assertEqual(self.kinds(c, [pic(hdr=1024), pic(hdr=1024)]), [1, 2])          # 1024 bytes: compact

    def test_header_parser(self):
        L = vlib()
        for want, j in ((18, bytes.fromhex("ffd8 ffdb0004 0102 ffda0008 010100003f00 55")),
                        (0, bytes.fromhex("ffd8 ffdb0004 0102 ffda0008 010100003f00")),          # no body byte
                        (0, bytes.fromhex("ffd8 ffdb0001 ffda0008010100003f0055")),             # a length below 2
                        (0, bytes.fromhex("ffd8 00db0004 0102 ffda0008010100003f0055")),        # no FF where a segment starts
                        (0, bytes.fromhex("ffd9 ffdb0004 0102 ffda0008010100003f0055")),        # no SOI
                        (0, bytes.fromhex("ffd8 ffdb0040 0102")),                               # it ends first
                        (0, bytes.fromhex("ffd8 ffd8 ffda0008010100003f0055"))):                 # a marker without a length
            self.assertEqual(L.ble_view_jpeg_header_len(j, len(j)), want, j.hex())
            self.assertEqual(dp.jpeg_header_len(j), want, j.hex())
        for n in (16, 17, 600, 1024):
            self.assertEqual(L.ble_view_jpeg_header_len(pic(hdr=n), len(pic(hdr=n))), n)
            self.assertEqual(dp.jpeg_header_len(pic(hdr=n)), n)

    def test_compact_records_count_the_body(self):
        c = Cam(mtu=185)
        c.aim(START_COMPACT)
        self.send(c, pic(body=500))
        fr, recs = self.send(c, pic(body=500, frame=2))
        step = dp.view_data_max(185)
        self.assertEqual([(r[0], r[2], int.from_bytes(r[4:6], "little"), int.from_bytes(r[6:8], "little")) for r in recs],
                         [(2, fr, 500, o) for o in range(0, 500, step)])
        self.assertEqual(b"".join(r[8:] for r in recs), pic(body=500, frame=2)[600:])
        self.assertEqual(recs, dp.view_records(pic(body=500, frame=2), fr, 185, compact=True))

    def test_record_counts_per_mtu(self):
        for mtu in (100, 185, 247, 517):
            for body in (300, 600):
                with self.subTest(mtu=mtu, body=body):
                    c = Cam(mtu=mtu)
                    c.aim(START_COMPACT)
                    _, whole = self.send(c, pic(body=body))
                    _, compact = self.send(c, pic(body=body))
                    room = dp.view_data_max(min(mtu, 511))                   # records sized for at most MTU 511
                    self.assertEqual(len(whole), -(-(600 + body) // room))
                    self.assertEqual(len(compact), -(-body // room))
                    want = {(100, 300): 5, (100, 600): 9, (185, 300): 2, (185, 600): 4, (247, 300): 2, (247, 600): 3,
                            (517, 300): 1, (517, 600): 2}[(mtu, body)]
                    self.assertEqual(len(compact), want)
                    self.assertTrue(all(len(r) + 23 <= min(mtu, 511) for r in whole + compact))

    def test_the_header_is_wiped_at_every_stop(self):
        for stop in ("command", "commit", "drive", "disconnect"):
            c = Cam()
            c.aim(START_COMPACT)
            j = pic(seed=9)
            marks = [j[i:i + 24] for i in range(4, 590, 24)]                 # runs of the stored header's table
            self.send(c, j)
            self.send(c, j)
            self.assertTrue(any(m in c.memory() for m in marks), stop)       # kept while the stream runs
            if stop == "command":
                c.aim(STOP)
            elif stop == "commit":
                c.rx(1, "COMMAND", op=8, arg=0)
            elif stop == "drive":
                c.state(1, flags=DRIVE)
            else:
                c.disconnect(1)
            self.assertFalse(c.on(), stop)
            mem = c.memory()
            self.assertFalse(any(m in mem for m in marks), stop)             # nothing of it outlives the stream
        c = Cam()
        c.aim(START_COMPACT)
        self.send(c, pic())
        c.aim(STOP)
        c.aim(START_COMPACT)                                                 # a new stream: whole first again
        self.assertEqual(self.kinds(c, [pic(), pic()]), [1, 2])

    def test_a_lost_whole_picture_sends_the_next_one_whole(self):
        c = Cam()
        c.aim(START_COMPACT)
        self.send(c, pic())
        self.send(c, pic(), ack=False)                                       # a compact one lost: nothing forced
        c.keep(c.t + 1600)
        self.assertEqual(c.run().r.lost, 1)
        self.assertEqual(self.kinds(c, [pic()]), [2])
        self.send(c, pic(seed=4), ack=False)                                 # a whole one lost
        c.keep(c.t + 1600)
        self.assertEqual(self.kinds(c, [pic(seed=4), pic(seed=4)]), [1, 2])

    def test_a_whole_picture_given_up_mid_way_sends_the_next_one_whole(self):
        c = Cam(mtu=100)
        c.aim(START_COMPACT)
        self.send(c, pic())
        c.at(c.t + PERIOD_MS)
        fr = c.offer_jpeg(pic(seed=6))                                       # a new header: whole, 13 records at MTU 100
        rec = ctypes.create_string_buffer(512)
        c.L.ble_view_next(c.V, c.t, rec, 512, ctypes.byref(U16()))
        c.L.ble_view_sent(c.V, c.t, 1)
        c.vack(fr)                                                           # the phone gave it up after its first record
        self.assertEqual(self.kinds(c, [pic(seed=6), pic(seed=6)]), [1, 2])

    def test_an_old_phone_ignores_compact_records(self):
        c = Cam()
        c.aim(START_COMPACT)
        old, new = dp.ViewAssembler(compact=False), dp.ViewAssembler()
        for _ in range(3):
            _, recs = self.send(c, pic())
            for r in recs:
                old.put(r)
                new.put(r)
        self.assertEqual((len(old.images), len(new.images)), (1, 3))
        late = dp.ViewAssembler()                                            # joined after the whole one: no header
        for r in self.send(c, pic())[1]:
            late.put(r)
        self.assertEqual((late.images, late.no_header, len(late.acks)), ([], 1, 1))   # acknowledged and dropped

    def test_the_runs_counters(self):
        c = Cam()
        c.aim(START_COMPACT)
        self.send(c, pic(body=300))
        for _ in range(3):
            self.send(c, pic(body=400))
        c.at(c.t + 5)
        self.assertEqual(c.offer_jpeg(pic()), 0)                             # inside the 28 ms: gated
        r = c.run()
        self.assertEqual((r.r.mtu, r.r.offered, r.r.gated, r.r.taken, r.r.sent, r.r.acked, r.r.whole, r.r.compact),
                         (247, 5, 1, 4, 4, 4, 1, 3))
        self.assertEqual((r.whole_mean_b, r.compact_mean_b, r.r.hdr_saved), (900, 400, 1800))
        self.assertEqual(r.r.records, 5 + 3 * 2)                             # 900 B in 216-byte records, 400 B in 2
        self.assertEqual(r.rec_x10, 28)
        self.assertEqual(r.on, 1)
        self.assertEqual(r.dur_ms, c.t - 1000)
        self.assertEqual(r.fps_x10, round(10000 * 4 / (c.t - 1000)))
        self.assertEqual(r.fps5_x10, r.fps_x10)                              # under 5 s: the same window
        c.aim(STOP)
        c.at(c.t + 60000)
        r2 = c.run()
        self.assertEqual((r2.on, r2.dur_ms, r2.r.sent, r2.fps_x10), (0, r.dur_ms, 4, r.fps_x10))   # the last stream's, kept

    def test_the_rate_over_the_last_5_s(self):
        c = Cam()
        c.aim(START_COMPACT)
        for k in range(300):                                                 # 10 s at 24 a second, then 5 s at 12
            c.keep(c.t + (42 if k < 240 else 83), step=42)
            fr = c.offer_jpeg(pic())
            for _ in c.drain():
                pass
            c.vack(fr)
        r = c.run()
        self.assertTrue(110 <= r.fps5_x10 <= 130, r.fps5_x10)
        self.assertTrue(180 <= r.fps_x10 <= 210, r.fps_x10)

    def test_a_randomized_stream_reassembles_what_was_offered(self):
        rnd = random.Random(20261209)
        seen: set[str] = set()
        for trial in range(6):
            mtu = rnd.choice((100, 185, 247, 517))
            c = Cam(mtu=mtu)
            c.aim(START_COMPACT)
            asm = dp.ViewAssembler()
            on_air: dict[int, bytes] = {}                                    # the picture each number stands for
            waiting: list[tuple[int, int]] = []                              # (when to ack, frame)
            sent_kinds = []
            for step in range(400):
                c.keep(c.t + rnd.choice((10, 20, 30, 42, 42, 42, 60)), step=30)
                for due, f in [w for w in waiting if w[0] <= c.t]:
                    waiting.remove((due, f))
                    c.vack(f)
                roll = rnd.random()
                hdr = rnd.choice((600, 600, 600, 610, 1100)) if roll > 0.05 else 0
                body = rnd.randint(1, 1500)
                seed = rnd.choice((1, 1, 1, 2))
                j = dp.jpeg_gen(body + 600, step % 255 + 1) if hdr == 0 else pic(body=body, seed=seed, hdr=hdr, frame=step % 255 + 1)
                fr = c.offer_jpeg(j)
                if fr:
                    on_air[fr] = j
                before = len(asm.images)
                for r in c.drain():
                    if r[6:8] == b"\x00\x00":
                        sent_kinds.append(r[0])
                    asm.put(r)
                for f, img in asm.images[before:]:
                    self.assertEqual(img, on_air[f], (trial, step, f))
                    if rnd.random() < 0.97:                                  # a few never acknowledged: lost after 1.5 s
                        waiting.append((c.t + rnd.choice((5, 20, 40, 120, 400)), f))
                self.assertLessEqual(c.info().unacked, CREDITS)
            r = c.run()
            self.assertGreater(r.r.compact, 30, trial)
            self.assertGreater(r.r.whole, 10, trial)
            self.assertEqual((r.r.whole, r.r.compact), (sent_kinds.count(1), sent_kinds.count(2)))
            self.assertEqual(len(asm.images) + asm.no_header, r.r.sent)
            self.assertEqual(asm.no_header, 0)
            seen.update(k for k in ("replaced", "credit_waits", "lost", "gated", "busy") if getattr(r.r, k))
        self.assertEqual(seen, {"replaced", "credit_waits", "lost", "gated"})   # every path taken (busy: drained at once)


class AimFrames(unittest.TestCase):                                      # item 25
    def put(self, c: Cam, flags: int = 1, score: int = 95, seq: int = 0) -> None:
        a = Aim(seq, score, 0, flags, 52, 3, -4)
        c.L.ble_link_view_aim(c.mem, c.t, ctypes.byref(a))
        c.flush()

    def test_period_face_change_and_only_while_on(self):
        c = Cam()
        self.put(c)
        self.assertEqual(c.frames(1, "AIM"), [])                             # off: none
        c.aim(START)
        self.put(c, seq=1)
        aims = c.frames(1, "AIM")
        self.assertEqual([(f["seq"], f["score"], f["flags"], f["iod"], f["yaw"], f["pitch"]) for f in aims], [(1, 95, 1, 52, 3, -4)])
        for k in range(2, 12):                                               # a result every 50 ms: an AIM every 200 ms
            c.at(c.t + 50)
            self.put(c, seq=k)
        times = [f["_t"] - aims[0]["_t"] for f in c.frames(1, "AIM")]
        self.assertEqual(times, [0, 200, 400])
        self.put(c, flags=0, score=0, seq=12)                                # the face went: at once
        self.assertEqual(c.frames(1, "AIM")[-1]["flags"], 0)
        self.assertEqual(c.frames(1, "AIM")[-1]["_t"], c.t)
        n = len(c.frames(1, "AIM"))
        c.at(c.t + 1000)                                                      # no new result: no AIM
        self.assertEqual(len(c.frames(1, "AIM")), n)
        c.aim(STOP)
        self.put(c, seq=13)
        c.at(c.t + 500)
        self.assertEqual(len(c.frames(1, "AIM")), n)

    def test_only_the_newest_waits(self):
        c = started()
        c.refuse.add(1)
        for k in range(5):
            self.put(c, seq=k, flags=k & 1)                                   # face toggles: each due at once
        c.refuse.clear()
        c.flush()
        self.assertEqual([f["seq"] for f in c.frames(1, "AIM")], [4])


class Pure(unittest.TestCase):
    def test_quality(self):
        q = vlib().ble_view_quality
        self.assertEqual(q(40, 3000, 0), 40)
        self.assertEqual(q(40, 3073, 0), 32)
        self.assertEqual(q(40, 1842, 0), 44)
        self.assertEqual(q(40, 1843, 0), 40)
        self.assertEqual(q(40, 6145, 0), 25)
        self.assertEqual(q(40, 100, 1), 25)
        self.assertEqual(q(16, 7000, 0), 15)
        self.assertEqual(q(58, 100, 0), 60)

    def test_score_byte_agrees_with_the_good_flag(self):
        b = vlib().ble_view_score_byte
        self.assertEqual(b(0.896, 0.90), 89)                                  # not good: below 90, never rounded up to it
        self.assertEqual(b(0.8999999, 0.90), 89)
        self.assertEqual(b(0.90, 0.90), 90)
        self.assertEqual(b(0.934, 0.90), 93)
        self.assertEqual(b(1.0, 0.90), 100)
        self.assertEqual(b(0.0, 0.90), 0)
        self.assertEqual(b(float("nan"), 0.90), 0)
        self.assertEqual(b(1.5, 0.90), 100)
        rng = random.Random(11)
        for g in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99):
            good_byte = math.ceil(round(100 * g, 6))
            near = [g, math.nextafter(g, 0.0), math.nextafter(g, 1.0), g - 0.004, g + 0.004]
            for s in near + [rng.random() for _ in range(2000)]:
                byte = b(s, g)
                self.assertEqual(byte >= good_byte, s >= g, (s, g, byte))
                self.assertLessEqual(abs(byte - 100 * s), 1.0)

    def test_downscale(self):
        rng = random.Random(7)
        for w, h, f in ((640, 480, 4), (320, 240, 2)):
            raw = bytes(rng.randrange(256) for _ in range(w * h * 2))
            out = ctypes.create_string_buffer(160 * 120)
            self.assertEqual(vlib().ble_view_downscale(raw, w, h, out), 0)

            def luma(i):
                hb, lb = raw[2 * i], raw[2 * i + 1]
                return (77 * (hb & 0xF8) + 150 * (((hb & 7) << 5) | ((lb & 0xE0) >> 3)) + 29 * ((lb & 0x1F) << 3)) >> 8
            for oy, ox in ((0, 0), (59, 80), (119, 159), (rng.randrange(120), rng.randrange(160))):
                s = sum(luma((oy * f + dy) * w + ox * f + dx) for dy in range(f) for dx in range(f))
                self.assertEqual(out.raw[oy * 160 + ox], (s + f * f // 2) // (f * f))
        self.assertEqual(vlib().ble_view_downscale(bytes(8), 2, 2, ctypes.create_string_buffer(4)), -1)


if __name__ == "__main__":
    unittest.main()
