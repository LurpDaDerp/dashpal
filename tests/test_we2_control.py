"""T6: the WE2 application's link handling, CONTROL state machine, HEALTH and stall watchdog (host build of the real code).

The core (firmware/we2/app/dashpal_vision/dpv_core.c and friends) runs in tests/we2app_lib.Sim with a host clock. Packets
leave through the same transmit queue the UART DMA drains on the board and are decoded with dms/dp_link.py.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import math  # noqa: E402
import random  # noqa: E402
import struct  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dms import dp_link as L  # noqa: E402
from tests.we2app_lib import ROOT, ERR, Sim, grey_i420  # noqa: E402


def types(pkts):
    return [t for t, _, _ in pkts]


def acks(pkts):
    return [(m.ack_seq, m.status) for t, _, m in pkts if t == L.T_ACK]


def test_hello_at_boot_then_every_second_until_control():
    s = Sim()
    s.start()
    p = s.take()
    assert types(p) == [L.T_HELLO]
    h = p[0][2]
    assert (h.fw_major, h.fw_minor, h.fw_patch, h.link_ver) == (4, 0, 0, 1)
    assert (h.img_w, h.img_h) == (640, 480)
    assert h.caps & L.CAP_VIEW and h.caps & L.CAP_ORIENT and h.caps & L.CAP_LENS
    assert not h.caps & L.CAP_GAZE          # gaze stage is the stub until the integration pass
    hellos = 0
    for _ in range(30):                     # 3 s in 100 ms steps
        s.advance(100)
        s.poll()
        hellos += types(s.take()).count(L.T_HELLO)
    assert hellos == 3
    s.send(L.Control(op=L.OP_RESET_TRACKER))
    s.poll()
    assert acks(s.take()) == [(0, L.ACK_OK)]
    for _ in range(30):
        s.advance(100)
        s.poll()
        assert L.T_HELLO not in types(s.take())


def test_every_control_op_and_its_ack():
    s = Sim()
    s.start()
    s.take()
    # RUN while running: no camera call; PAUSE: camera off; RUN: camera on
    seq = s.send(L.Control(op=L.OP_RUN))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)]
    assert s.state()["camera_run_calls"] == 0
    seq = s.send(L.Control(op=L.OP_PAUSE))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)]
    st = s.state()
    assert st["running"] == 0 and st["camera_on"] == 0 and st["camera_run_calls"] == 1
    seq = s.send(L.Control(op=L.OP_RUN))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)]
    st = s.state()
    assert st["running"] == 1 and st["camera_on"] == 1 and st["camera_run_calls"] == 2
    # VIEW_START / VIEW_STOP
    seq = s.send(L.Control(op=L.OP_VIEW_START, view_rate=3))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)] and s.state()["view_rate"] == 3
    seq = s.send(L.Control(op=L.OP_VIEW_STOP))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)] and s.state()["view_rate"] == 0
    # SET_ORIENT k and auto
    seq = s.send(L.Control(op=L.OP_SET_ORIENT, orient_k=2))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)]
    st = s.state()
    assert st["orient_k"] == 2 and st["orient_locked"] == 1
    seq = s.send(L.Control(op=L.OP_SET_ORIENT, orient_k=255))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)]
    st = s.state()
    assert st["orient_k"] == 2 and st["orient_locked"] == 0
    # SET_LENS
    lens = (512.5, 511.0, 320.25, 241.0, -0.12, 0.03)
    seq = s.send(L.Control(op=L.OP_SET_LENS, lens=lens))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)]
    assert np.allclose(s.lens(), lens, atol=1e-6)
    # RESET_TRACKER, HELLO_REQ (ACK then HELLO)
    seq = s.send(L.Control(op=L.OP_RESET_TRACKER))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)]
    seq = s.send(L.Control(op=L.OP_HELLO_REQ))
    s.poll()
    p = s.take()
    assert types(p) == [L.T_ACK, L.T_HELLO] and acks(p) == [(seq, L.ACK_OK)]


def raw_control(s: Sim, payload: bytes) -> int:
    seq = s.seq & 255
    s.rx(L.encode_packet(L.T_CONTROL, seq, payload))
    s.seq += 1
    return seq


def test_bad_controls_get_the_right_status():
    s = Sim()
    s.start()
    s.take()
    cases = [
        (bytes([9]), L.ACK_UNKNOWN_OP),                      # op 9 does not exist
        (bytes([0]), L.ACK_UNKNOWN_OP),
        (bytes([L.OP_RUN, 0]), L.ACK_BAD_ARG),               # wrong length
        (bytes([L.OP_VIEW_START, 0]), L.ACK_BAD_ARG),        # rate 0
        (bytes([L.OP_VIEW_START, 13]), L.ACK_BAD_ARG),       # rate over 12
        (bytes([L.OP_VIEW_START, 12]), L.ACK_OK),            # rate 12: the maximum
        (bytes([L.OP_VIEW_STOP]), L.ACK_OK),
        (bytes([L.OP_SET_ORIENT, 4]), L.ACK_BAD_ARG),
        (bytes([L.OP_SET_LENS]) + struct.pack("<6f", 0.0, 500, 320, 240, 0, 0), L.ACK_BAD_ARG),
        (bytes([L.OP_SET_LENS]) + struct.pack("<6f", 500, 500, math.nan, 240, 0, 0), L.ACK_BAD_ARG),
    ]
    for payload, want in cases:
        seq = raw_control(s, payload)
        s.poll()
        assert acks(s.take()) == [(seq, want)], payload
    st = s.state()
    assert st["view_rate"] == 0 and st["running"] == 1
    assert s.lens()[0] != 0.0


def test_view_start_without_encoder_is_busy():
    s = Sim(jpeg=False)
    s.start()
    h = s.take()[0][2]
    assert not h.caps & L.CAP_VIEW
    seq = s.send(L.Control(op=L.OP_VIEW_START, view_rate=2))
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_BUSY)]


def test_resync_after_xiao_rom_boot_text():
    """The XIAO's ROM prints boot text at 115200 baud on the line the WE2 reads at 921600 at every XIAO reset. Every
    CONTROL sent after the noise must be acknowledged."""
    from tests.test_dp_link import boot_noise
    s = Sim()
    s.start()
    s.take()
    rng = random.Random(7)
    sent, got = [], []
    for i in range(20):
        s.rx(boot_noise(rng))
        s.advance(1)
        sent.append(s.send(L.Control(op=L.OP_HELLO_REQ if i % 2 else L.OP_RESET_TRACKER)))
        for _ in range(4):                  # quiet line: 4 ms, the decoder gives up stale false syncs
            s.advance(1)
            s.poll()
        got += [a for a, st in acks(s.take()) if st == L.ACK_OK]   # the UART drains the queue between controls
    assert got == sent
    st = s.state()
    assert st["rx_packets"] == 20 and st["rx_skipped"] > 0


def test_quiet_line_releases_a_control_hidden_behind_a_false_sync():
    s = Sim()
    s.start()
    s.take()
    s.rx(bytes([0xA5, 0x5A, 0x01, 0x81, 0x00, 0xF0, 0x03]))   # false header claiming 1008 bytes
    seq = s.send(L.Control(op=L.OP_RESET_TRACKER))
    s.poll()
    assert acks(s.take()) == []                                # held back behind the false candidate
    s.advance(1)
    s.poll()
    assert acks(s.take()) == []                                # 1 ms is not a quiet line yet
    s.advance(2)
    s.poll()
    assert acks(s.take()) == [(seq, L.ACK_OK)]
    assert s.state()["rx_err_timeout"] == 1


def test_health_once_a_second():
    s = Sim()
    s.start()
    s.take()
    hs = []
    for _ in range(50):
        s.advance(100)
        s.poll()
        hs += [m for t, _, m in s.take() if t == L.T_HEALTH]
    assert len(hs) == 5
    h = hs[-1]
    assert h.temp_c == 42
    assert h.uptime_s == 5
    assert h.err_flags & ERR["GAZE_OFF"]                            # no gaze graphs wired in this test
    assert h.orient_k == 0 and h.orient_locked == 0
    s.lib.dpvh_set_temp_ok(0)
    s.advance(1000)
    s.poll()
    h = [m for t, _, m in s.take() if t == L.T_HEALTH][0]
    assert h.temp_c == -128 and h.err_flags & ERR["TEMP"]


def test_stall_watchdog_restarts_the_camera_then_lets_the_chip_reset():
    s = Sim()
    s.start()
    frame = grey_i420()
    s.frame(frame, 640, 480, 1)            # one frame, then the camera goes silent
    s.take()
    feeds = []
    for _ in range(60):                     # 6 s
        s.advance(100)
        feeds.append(s.poll())
    st = s.state()
    assert st["camera_restarts"] == 3
    assert feeds[0] == 1 and feeds[-1] == 0  # after 3 restarts the hardware watchdog is no longer fed
    hs = [m for t, _, m in s.take() if t == L.T_HEALTH]
    assert any(h.err_flags & ERR["CAM_STALL"] for h in hs)
    assert any(h.err_flags & ERR["CAM_RESTART"] for h in hs)
    # a frame brings it back
    s.frame(frame, 640, 480, 2)
    assert s.poll() == 1
    # paused: no stall
    s.send(L.Control(op=L.OP_PAUSE))
    s.poll()
    before = s.state()["camera_restarts"]
    for _ in range(50):
        s.advance(100)
        assert s.poll() == 1
    assert s.state()["camera_restarts"] == before


def test_a_camera_that_never_gave_a_frame_does_not_reboot_the_chip():
    """No frame since boot (a sensor or datapath setting the camera does not take): restarts, then the camera is reported
    failed in HEALTH and retried slowly, but the hardware watchdog stays fed, so the chip does not reboot in a loop."""
    s = Sim()
    s.start()
    s.take()
    feeds, pk = [], []
    for _ in range(300):                    # 30 s
        s.advance(100)
        feeds.append(s.poll())
        pk += s.take()
    assert all(f == 1 for f in feeds)
    assert s.state()["camera_restarts"] == 3 + 2    # 3 at 1 s, then every 10 s
    hs = [m for t, _, m in pk if t == L.T_HEALTH]
    assert hs[-1].err_flags & ERR["CAM_INIT"]
    logs = [m.text for t, _, m in pk if t == L.T_LOG]
    assert any((x if isinstance(x, str) else x.decode()).startswith("camera gave no frame since boot") for x in logs)


def test_frames_without_models_still_produce_frame_messages():
    """With no usable models (they are flashed separately), every camera frame still gives a FRAME (face not found,
    every float NaN), so the XIAO sees a live camera, and HEALTH reports the model error."""
    s = Sim()
    assert s.check_nets() != 0
    s.start()
    s.take()
    s.frame(grey_i420(), 640, 480, 77)
    p = [m for t, _, m in s.take() if t == L.T_FRAME]
    assert len(p) == 1
    f = p[0]
    assert f.frame_id == 77 and f.flags & L.FF_FACE == 0
    assert all(math.isnan(v) for v in f.gaze + f.ray + f.head_R + f.lid)
    assert (f.img_w, f.img_h, f.orient_k) == (640, 480, 0)
    assert s.state()["releases"] == 1        # the camera buffer was handed back
    s.advance(1000)
    s.poll()
    h = [m for t, _, m in s.take() if t == L.T_HEALTH][0]
    assert h.err_flags & ERR["MODEL"]


def test_log_rate_limit():
    s = Sim()
    s.start()
    s.take()
    for _ in range(10):
        s.lib.dpvh_poll()
    # the stall watchdog logs on each restart; restarts are 1 s apart, so every LOG passes the 250 ms limit
    s.frame(grey_i420(), 640, 480, 1)
    s.take()
    logs = []
    for _ in range(40):
        s.advance(100)
        s.poll()
        logs += [m for t, _, m in s.take() if t == L.T_LOG]
    assert 1 <= len(logs) <= 4
    assert all(m.text.startswith(b"camera stall") or m.text.startswith("camera stall") for m in logs)


def test_sha256_matches_hashlib():
    import hashlib
    s = Sim()
    rng = np.random.default_rng(1)
    for n in (0, 1, 55, 56, 63, 64, 65, 1000, 100_000):
        d = rng.integers(0, 256, n, dtype=np.uint8)
        out = np.zeros(32, np.uint8)
        import ctypes as C
        s.lib.dpvh_sha256(d.ctypes.data_as(C.POINTER(C.c_uint8)), n, out.ctypes.data_as(C.POINTER(C.c_uint8)))
        assert out.tobytes() == hashlib.sha256(d.tobytes()).digest()


def test_sram_budget_fits_the_linker_region():
    """The SRAM budget fits the linker region, and the arena holds the models' estimates from the manifests: the landmark
    model in the whole arena, the detector and the gaze graphs below the camera frame and the staging buffer (the same
    checks gen_models_info.py makes at build time)."""
    import json
    s = Sim()
    assert s.const(3) <= s.const(4)
    models = ROOT / "firmware" / "we2" / "models"
    est = {m["key"]: m["arena_estimate_bytes"] for m in json.loads((models / "models_manifest.json").read_text())["models"]}
    vela = json.loads((models / "gaze_manifest.json").read_text())["vela"]["results"]
    arena, shared = s.const(5), s.const(6)
    assert est["landmarks"] == 1573407 and est["landmarks"] <= arena          # 167 KB margin
    assert est["detector"] <= shared
    assert vela["A_flash"]["sram_kib"] * 1024 <= shared and vela["B_flash"]["sram_kib"] * 1024 <= shared


def test_after_one_watchdog_reset_a_dead_camera_does_not_reboot_the_chip():
    """Boot that follows the stall watchdog's reset (dpv_main.c clears wdt_reset_allowed from the reset marker): the camera
    stays dead, the hardware watchdog keeps being fed, HEALTH reports the camera as failed (bit 0, which the XIAO maps to
    camera error) and the camera is retried every 10 s. A frame clears the camera error."""
    s = Sim()
    s.lib.dpvh_set_wdt_reset_allowed(0)
    s.lib.dpvh_set_restart_rc(-1)
    s.start()
    s.take()
    feeds, pk = [], []
    for _ in range(300):                    # 30 s without a frame
        s.advance(100)
        feeds.append(s.poll())
        pk += s.take()                      # the UART drains the queue
    st = s.state()
    assert all(feeds)
    assert st["camera_restarts"] == 3 + 2    # 3 at 1 s, then every 10 s
    assert st["err_state"] & ERR["CAM_INIT"]
    hs = [m for t, _, m in pk if t == L.T_HEALTH]
    assert hs[-1].err_flags & ERR["CAM_INIT"]
    logs = [m.text for t, _, m in pk if t == L.T_LOG]
    assert any((x if isinstance(x, str) else x.decode()).startswith("camera dead") for x in logs)
    s.frame(grey_i420(), 640, 480, 1)
    assert not s.state()["err_state"] & ERR["CAM_INIT"]


def test_clock_counts_a_wrap_whose_systick_handler_is_pending():
    """dpv_clock.h, as read from an interrupt: SysTick has reloaded but its handler (lowest priority) has not run, so the
    wrap counter is one short. The reader adds the pending wrap; without it the time would jump back by 2^24 cycles."""
    s = Sim()
    f = s.lib.dpvh_clock_cycles
    assert f(7, 0xFFFFFF - 100, 0, 0) == (7 << 24) + 100                     # nothing pending
    assert f(7, 0xFFFFFF - 100, 1, 0) == (8 << 24) + 100                     # wrap pending: counted
    assert f(7, 3, 0, 1) == (8 << 24) + 5                                    # wrap between the reads: retried, counted


def test_health_error_bits_16_and_17_are_defined():
    assert ERR["RX_REARM"] == 1 << 16 and ERR["RESET_RUNNING"] == 1 << 17
    h = (ROOT / "firmware" / "we2" / "app" / "dashpal_vision" / "dpv_core.h").read_text()
    assert "DPV_ERR_RX_REARM = 1u << 16" in h and "DPV_ERR_RESET_RUNNING = 1u << 17" in h
