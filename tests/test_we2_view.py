"""T6: the aiming picture (VIEW) on the WE2 side: rate, frame pairing, the 4X -> 10X -> skip rule (4X kept while its
entropy-coded body is at most 430 bytes, 10X up to 6144 bytes in all), chunking, the square 128 x 128 picture at every
quarter-turn and
the buffer wipe at VIEW_STOP and PAUSE (host build of the real code; the JPEG encoder is a stand-in whose output length the
test chooses, the hardware encoder is only reachable on the board)."""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

from dms import dp_link as L  # noqa: E402
from tests.we2app_lib import FAKE_HDR, ROOT, Q4X, Q10X, Sim, grey_i420  # noqa: E402

W, H = 640, 480


def run(s: Sim, n: int, fps: float = 15.0, frame=None, w=W, h=H, start_id=0):
    frame = grey_i420(w, h) if frame is None else frame
    pk = []
    for i in range(n):
        s.frame(frame, w, h, start_id + i)
        s.advance(1000.0 / fps)
        s.poll()
        pk += s.take()
    return pk


def pictures(pk):
    """Reassemble VIEW chunks with dms/dp_link.py's reassembler; also check each picture follows its FRAME."""
    ra = L.ViewReassembler()
    out = []
    last_frame = None
    for t, _, m in pk:
        if t == L.T_FRAME:
            last_frame = m.frame_id
        elif t == L.T_VIEW:
            assert m.frame_id == last_frame          # the chunks come right after the FRAME of the same camera frame
            rc = ra.push(m)
            assert rc >= 0
            if rc == 1:
                out.append(ra.picture)
                ra.release()
    return out


def start(s, rate):
    s.start()
    s.take()
    s.send(L.Control(op=L.OP_VIEW_START, view_rate=rate))
    s.poll()
    s.take()


def test_rate_and_frame_pairing():
    for rate in (1, 2, 4):
        s = Sim(size4x=1000)
        start(s, rate)
        pk = run(s, 45)                           # 3 s at 15 fps
        pics = pictures(pk)
        assert rate * 3 - 1 <= len(pics) <= rate * 3, (rate, len(pics))
        for data, frame_id, pic_id in pics:
            assert len(data) == 1000 and data[:2] == b"\xFF\xD8" and data[-2:] == b"\xFF\xD9"
        assert [p[2] for p in pics] == list(range(len(pics)))     # pic_id counts up
        assert all(q == Q4X for _, _, q in s.jpeg_calls)
        assert s.jpegs == [p[0] for p in pics]                     # the bytes sent are the encoder's bytes



def test_rates_on_a_schedule():
    """12/s is honoured on average although frames (15 fps here) do not divide the 83 ms period: the next picture is due one
    period after the last one was due, not after the frame it was taken from. 30/s (the XIAO's request, the maximum) gives a
    picture with every frame slower than 30 fps."""
    for rate, lo, hi in ((12, 35, 36), (30, 45, 45)):
        s = Sim(size4x=1000)
        start(s, rate)
        pics = pictures(run(s, 45))               # 3 s at 15 fps
        assert lo <= len(pics) <= hi, (rate, len(pics))
        assert s.state()["view_rate"] == rate

def test_chunking_of_a_full_picture():
    s = Sim(size4x=5120, size10x=5120)          # 4X body over 430 bytes: 10X, which may fill the 5120-byte encoder buffer
    start(s, 1)
    pk = run(s, 2)
    views = [m for t, _, m in pk if t == L.T_VIEW]
    assert [len(v.data) for v in views] == [1000] * 5 + [120]
    assert [v.chunk for v in views] == list(range(6)) and {v.nchunks for v in views} == {6}
    assert pictures(pk)[0][0] == s.jpegs[-1]


def test_4x_then_10x_then_skip():
    s = Sim(size4x=FAKE_HDR + 431, size10x=3000)  # 4X body 431 bytes: the 10X table is used
    start(s, 2)
    pics = pictures(run(s, 8))
    assert len(pics) >= 1 and all(len(p[0]) == 3000 for p in pics)
    assert s.jpeg_calls[:2] == [(128, 128, Q4X), (128, 128, Q10X)]
    assert s.state()["qtable_used"] == Q10X
    s = Sim(size4x=FAKE_HDR + 430)                # 4X body 430 bytes (header found at its SOS): kept
    start(s, 2)
    pics = pictures(run(s, 8))
    assert pics and all(len(p[0]) == FAKE_HDR + 430 for p in pics) and all(q == Q4X for _, _, q in s.jpeg_calls)
    s = Sim(size4x=431, size10x=300)              # no SOS found: the whole file counts as the body
    start(s, 2)
    pics = pictures(run(s, 8))
    assert pics and all(len(p[0]) == 300 for p in pics) and s.state()["qtable_used"] == Q10X
    s = Sim(size4x=5000, size10x=5120)            # 10X may use the whole encoder buffer (5120 bytes at 128 x 128)
    start(s, 2)
    pics = pictures(run(s, 8))
    assert pics and all(len(p[0]) == 5120 for p in pics)
    assert s.state()["qtable_used"] == Q10X
    s = Sim(size4x=7000, size10x=6500)            # output larger than the buffer: an encoder failure, no picture
    start(s, 2)
    pk = run(s, 16)
    assert pictures(pk) == [] and s.state()["enc_errors"] >= 1
    assert all(t != L.T_VIEW for t, _, _ in pk)


def test_encoder_failure_is_reported():
    s = Sim()
    start(s, 4)
    s.jpeg_fail = True
    pk = run(s, 15)
    assert all(t != L.T_VIEW for t, _, _ in pk)
    hs = [m for t, _, m in pk if t == L.T_HEALTH]
    assert hs and hs[0].err_flags & (1 << 8)
    assert s.state()["enc_errors"] >= 1


def test_picture_is_the_upright_frame_downscaled():
    """The picture shows the centred square of the virtual upright image (the FRAME coordinates): a bright block at a known
    place in the upright image lands at the same place in the 128 x 128 picture (upright x 80..560, y 0..480, scale 0.267),
    for every mount quarter-turn. (tests/test_we2_aim.py checks every pixel against the definition.)"""
    import cv2
    up = np.full((H, W), 40, np.uint8)
    up[100:180, 400:520] = 220                    # bright block, upright coordinates
    for k in range(4):
        phys = up if k == 0 else cv2.rotate(up, [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE][k])
        ph, pw = phys.shape
        frame = np.concatenate([phys.reshape(-1), np.full(pw * ph // 2, 128, np.uint8)])
        s = Sim()
        s.start()
        s.take()
        s.send(L.Control(op=L.OP_SET_ORIENT, orient_k=k))
        s.send(L.Control(op=L.OP_VIEW_START, view_rate=1))
        s.poll()
        s.take()
        run(s, 1, frame=frame, w=pw, h=ph)
        w, h, q = s.jpeg_calls[0]
        assert (w, h) == (128, 128)
        grey = s.greys[0]
        sc, x0 = 128 / 480, 80
        inside = grey[int(110 * sc):int(170 * sc), int((410 - x0) * sc):int((510 - x0) * sc)]
        outside = grey[int(300 * sc):, :int((300 - x0) * sc)]
        assert inside.min() > 200 and outside.max() < 60, k


def test_portrait_mount_gives_a_square_picture():
    """A 480 x 640 physical frame at quarter-turn 0 is a portrait upright image: the picture is still the 128 x 128 centred
    square (of its middle 480 x 480)."""
    s = Sim()
    start(s, 1)
    run(s, 1, frame=grey_i420(480, 640), w=480, h=640)
    assert s.jpeg_calls[0][:2] == (128, 128)


def test_view_stop_wipes_every_picture_buffer():
    s = Sim(size4x=1000)
    start(s, 4)
    frame = grey_i420()
    # one frame whose picture is queued (3 packets) but not yet sent
    s.frame(frame, W, H, 1)
    jpeg = s.jpegs[-1]
    probe = jpeg[700:732]                         # 32 bytes from the middle of the picture
    assert s.memory_contains(probe)
    s.send(L.Control(op=L.OP_VIEW_STOP))
    s.poll()
    pk = s.take()
    assert [t for t, _, _ in pk].count(L.T_VIEW) == 0      # queued VIEW packets were voided, not sent
    assert any(t == L.T_ACK for t, _, _ in pk)
    assert not s.memory_contains(probe)
    # every wipe of the two DMA buffers went through the cache hook (dpv_main.c: D-cache clean, so the zeros reach SRAM),
    # and the buffer was already zero when the hook ran
    calls, dirty = s.wiped()
    assert calls >= 2 and dirty == 0
    st = s.state()
    assert st["view_rate"] == 0 and st["view_stops"] >= 1
    # no picture is made while stopped
    run(s, 10)
    assert len(s.jpegs) == 1


def test_sent_pictures_leave_nothing_behind():
    s = Sim(size4x=1000)
    start(s, 4)
    pk = run(s, 4)
    pics = pictures(pk)
    assert pics
    for data, _, _ in pics:
        assert not s.memory_contains(data[700:732])


def test_pause_stops_and_wipes_the_view():
    s = Sim(size4x=1000)
    start(s, 2)
    s.frame(grey_i420(), W, H, 1)
    probe = s.jpegs[-1][700:732]
    s.send(L.Control(op=L.OP_PAUSE))
    s.poll()
    s.take()
    assert not s.memory_contains(probe)
    st = s.state()
    assert st["view_rate"] == 0 and st["running"] == 0


def test_jpeg_output_buffer_cache_maintenance_in_the_we2_driver():
    """Static check of the WE2-only JPEG path (cannot run on the host): the output buffer is cleaned and invalidated before
    the WDMA2 job starts, so dirty lines left by a CPU wipe cannot be evicted over the encoder's bytes."""
    src = (ROOT / "firmware" / "we2" / "app" / "dashpal_vision" / "cis_sensor" / "cis_ov5647" / "dpv_cam.c").read_text()
    a = src.index("hx_CleanInvalidateDCache_by_Addr((volatile void *)out")
    b = src.index("setup_tpgdp_jpegenc_wdma2(jpeg_cfg")
    assert a < b
