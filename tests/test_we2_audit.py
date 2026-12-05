"""The WE2 application's audit fixes (docs/rewrite/tracks/AUDIT.md) on the host build of the real code (tests/we2app_lib.Sim):

- a failed detector or landmark Invoke is not a frame without a face: no FRAME, and after DPV_NPU_FAULT_FRAMES in a row the
  HEALTH state bit 18 (NPU fault), cleared by a good frame;
- FRAME bit 10 means "the gaze stage decided this frame": a face frame whose gaze stage is off (or judged the gaze
  unreadable) has bit 10 set, so the XIAO's engine never takes it for a rate skip;
- after the one deliberate watchdog reset, frames for 10 minutes since boot allow it again.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import pytest  # noqa: E402

from dms import dp_link as L  # noqa: E402
from tests.test_we2_pipeline import FloatNets, W, H, bench  # noqa: E402,F401
from tests.we2app_lib import ERR, NET_DET, Sim, grey_i420  # noqa: E402


def frames_of(pk):
    return [m for t, _, m in pk if t == L.T_FRAME]


def healths(pk):
    return [m for t, _, m in pk if t == L.T_HEALTH]


def test_failed_invokes_send_no_frame_and_raise_the_npu_fault_bit(bench):
    s = Sim()
    FloatNets(s)
    assert s.check_nets() == 0
    s.start()
    s.take()
    s.nets[NET_DET] = lambda: -1          # the detector's Invoke fails on every frame
    pk = []
    for i in range(12):
        s.frame(bench["i420"], W, H, i)
        s.advance(100)
        s.poll()
        pk += s.take()
    assert frames_of(pk) == []            # no fake "no face" FRAME
    assert s.state()["err_state"] & ERR["NPU_FAULT"]
    assert any(h.err_flags & ERR["NPU_FAULT"] for h in healths(pk))
    FloatNets(s)                          # rewire working nets: the next frame clears the fault
    s.frame(bench["i420"], W, H, 99)
    s.advance(100)
    s.poll()
    assert frames_of(s.take())
    assert not s.state()["err_state"] & ERR["NPU_FAULT"]


def test_gaze_stage_off_frames_have_bit_10_set(bench):
    """Detector and landmark models wired, no gaze graphs: the gaze stage is off, so its face frames are 'decided, invalid'
    (bit 10 set, bit 1 clear), never 'rate skip' (both clear)."""
    s = Sim()
    FloatNets(s)
    assert s.check_nets() == 0
    s.start()
    s.take()
    fr = []
    for i in range(5):
        s.frame(bench["i420"], W, H, i)
        s.advance(100)
        s.poll()
        fr += frames_of(s.take())
    face = [f for f in fr if f.flags & L.FF_FACE]
    assert face
    assert all(f.flags & L.FF_GAZE_RAN and not f.flags & L.FF_GAZE for f in face)


def test_watchdog_reset_allowed_again_after_ten_minutes_of_frames():
    s = Sim()
    s.lib.dpvh_set_wdt_reset_allowed(0)   # this boot follows the stall watchdog's deliberate reset
    s.start()
    s.take()
    for i in range(1210):                 # frames every 0.5 s for 10 min 5 s
        s.frame(grey_i420(), 640, 480, i)
        s.advance(500)
        s.poll()
        s.take()
    feeds = []
    for _ in range(80):                   # then the camera locks up for 8 s
        s.advance(100)
        feeds.append(s.poll())
        s.take()
    assert 0 in feeds                     # the deliberate reset is allowed again: the watchdog feed stops


def test_dead_camera_after_the_reset_still_never_resets():
    s = Sim()
    s.lib.dpvh_set_wdt_reset_allowed(0)
    s.lib.dpvh_set_restart_rc(-1)
    s.start()
    s.take()
    feeds = []
    for _ in range(6200):                 # 10 min 20 s with no frame at all
        s.advance(100)
        feeds.append(s.poll())
        s.take()
    assert all(feeds)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
