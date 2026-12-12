"""The tracking gate (firmware/xiao_esp32s3_sense/main/track_gate.c), on the host through ctypes: the rule that decides
whether the dashcam tracks the driver or stands by (pairing, the phone's drive, the camera's scene motion), the motion
filter (window, share, minimum samples, hold) and what happens when tracking starts again (new trip, recalibration)."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
BUILD = ROOT / "firmware/host/build"
LIB = BUILD / "libtrack_gate.so"

NONE, IDLE, ACTIVE = 0, 1, 2
ALWAYS, MOVING, DRIVE, PAIRING, NO_DRIVE, STILL, TEST = range(7)
RING = 64


def build() -> Path:
    src = [MAIN / "track_gate.c"]
    deps = src + [MAIN / "track_gate.h"]
    if LIB.exists() and all(LIB.stat().st_mtime >= d.stat().st_mtime for d in deps):
        return LIB
    BUILD.mkdir(parents=True, exist_ok=True)
    cc = shutil.which("cc") or shutil.which("gcc")
    tmp = LIB.with_suffix(".so.tmp")
    subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-Wconversion", "-Wno-sign-conversion", "-fPIC", "-shared",
                    f"-I{MAIN}", *map(str, src), "-o", str(tmp)], check=True)
    tmp.replace(LIB)
    return LIB


class Cfg(ctypes.Structure):
    _fields_ = [("motion_min_level", ctypes.c_int), ("motion_on_frac", ctypes.c_double), ("motion_window_ms", ctypes.c_uint32),
                ("motion_hold_ms", ctypes.c_uint32), ("new_trip_idle_ms", ctypes.c_uint32)]


class Gate(ctypes.Structure):
    _fields_ = [("cfg", Cfg), ("t_ms", ctypes.c_uint32 * RING), ("moved", ctypes.c_uint8 * RING), ("head", ctypes.c_uint8),
                ("n", ctypes.c_uint8), ("met", ctypes.c_uint8), ("met_ms", ctypes.c_uint32), ("level", ctypes.c_uint8),
                ("started", ctypes.c_uint8), ("on", ctypes.c_uint8), ("why", ctypes.c_uint8), ("off_ms", ctypes.c_uint32),
                ("off_pairing", ctypes.c_uint8), ("off_idle", ctypes.c_uint8), ("off_recal", ctypes.c_uint8), ("test", ctypes.c_uint8)]


class Step(ctypes.Structure):
    _fields_ = [("on", ctypes.c_int), ("why", ctypes.c_int), ("changed", ctypes.c_int), ("new_trip", ctypes.c_int),
                ("recalibrate", ctypes.c_int), ("off_for_ms", ctypes.c_uint32)]


lib = None


def setUpModule():
    global lib
    lib = ctypes.CDLL(str(build()))
    lib.track_cfg_defaults.argtypes = [ctypes.POINTER(Cfg)]
    lib.track_gate_init.argtypes = [ctypes.POINTER(Gate), ctypes.POINTER(Cfg)]
    lib.track_gate_level_of.argtypes = [ctypes.c_uint16]
    lib.track_gate_sample.argtypes = [ctypes.POINTER(Gate), ctypes.c_uint32, ctypes.c_int]
    lib.track_gate_moving.argtypes = [ctypes.POINTER(Gate), ctypes.c_uint32]
    lib.track_gate_frac_x100.argtypes = [ctypes.POINTER(Gate), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int)]
    lib.track_gate_update.argtypes = [ctypes.POINTER(Gate), ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Step)]
    lib.track_gate_note_recal.argtypes = [ctypes.POINTER(Gate)]
    lib.track_gate_set_test.argtypes = [ctypes.POINTER(Gate), ctypes.c_int]
    lib.track_gate_why_name.argtypes = [ctypes.c_int]
    lib.track_gate_why_name.restype = ctypes.c_char_p


class G:
    def __init__(self, **cfg):
        c = Cfg()
        lib.track_cfg_defaults(ctypes.byref(c))
        for k, v in cfg.items():
            setattr(c, k, v)
        self.g = Gate()
        lib.track_gate_init(ctypes.byref(self.g), ctypes.byref(c))

    def sample(self, t, level):
        lib.track_gate_sample(ctypes.byref(self.g), t, level)

    def frames(self, t0, t1, fps, level):
        """samples every 1/fps s from t0 (ms) up to t1 (excluded); returns t1"""
        step = 1000.0 / fps
        k = 0
        while t0 + k * step < t1:
            self.sample(int(t0 + k * step), level)
            k += 1
        return t1

    def moving(self, t):
        return lib.track_gate_moving(ctypes.byref(self.g), t)

    def update(self, t, pairing=0, drive=NONE, cap=1):
        s = Step()
        lib.track_gate_update(ctypes.byref(self.g), t, pairing, drive, cap, ctypes.byref(s))
        return s


class Defaults(unittest.TestCase):
    def test_defaults_and_names(self):
        c = Cfg()
        lib.track_cfg_defaults(ctypes.byref(c))
        self.assertEqual((c.motion_min_level, c.motion_on_frac, c.motion_window_ms, c.motion_hold_ms, c.new_trip_idle_ms),
                         (1, 0.5, 3000, 30000, 300000))
        self.assertEqual([lib.track_gate_why_name(i).decode() for i in range(7)],
                         ["always", "moving", "drive", "pairing", "no_drive", "still", "test"])
        self.assertEqual(lib.track_gate_why_name(9), b"?")

    def test_level_of_the_frame_flags(self):
        self.assertEqual(lib.track_gate_level_of(0x0000), -1)
        self.assertEqual(lib.track_gate_level_of(0x6000), -1)            # a level without MOTION_OK is no sample
        self.assertEqual(lib.track_gate_level_of(0x8000), 0)
        self.assertEqual(lib.track_gate_level_of(0x8000 | 0x2000), 1)
        self.assertEqual(lib.track_gate_level_of(0x8000 | 0x4000 | 0x0001), 2)
        self.assertEqual(lib.track_gate_level_of(0xE000), 3)


class Rule(unittest.TestCase):
    def test_order_of_the_rules(self):
        g = G()
        self.assertEqual((g.update(0, pairing=1, drive=ACTIVE).on, g.g.why), (0, PAIRING))   # pairing first
        self.assertEqual((g.update(1, drive=ACTIVE).on, g.g.why), (1, DRIVE))
        self.assertEqual((g.update(2, drive=IDLE, cap=0).on, g.g.why), (0, NO_DRIVE))       # the phone over the camera
        self.assertEqual((g.update(3, drive=NONE, cap=0).on, g.g.why), (1, ALWAYS))         # no motion measure: always
        self.assertEqual((g.update(4, drive=NONE, cap=1).on, g.g.why), (0, STILL))          # measured, no motion

    def test_changes_are_reported_once(self):
        g = G()
        s = g.update(0, drive=ACTIVE)
        self.assertTrue(s.changed)                                                          # the first decision is logged
        self.assertFalse(g.update(100, drive=ACTIVE).changed)
        self.assertTrue(g.update(200, drive=NONE, cap=0).changed)                           # on, but another reason
        self.assertFalse(g.update(300, drive=NONE, cap=0).changed)


class TestMode(unittest.TestCase):
    """Five presses of the button: the gate tracks whatever the pairing window, the phones and the camera say."""

    def test_it_tracks_whatever_the_other_rules_say(self):
        g = G()
        self.assertEqual(g.update(0, drive=IDLE).on, 0)
        self.assertEqual(g.g.test, 0)                                                       # off after init
        lib.track_gate_set_test(ctypes.byref(g.g), 1)
        s = g.update(1000, drive=IDLE)
        self.assertEqual((s.on, s.why, s.changed), (1, TEST, 1))
        for t, kw in enumerate([dict(pairing=1), dict(pairing=1, drive=ACTIVE), dict(drive=IDLE, cap=1), dict(cap=1),
                                dict(cap=0), dict(drive=ACTIVE)], 2):
            s = g.update(t * 1000, **kw)
            self.assertEqual((s.on, s.why, s.changed), (1, TEST, 0), kw)

    def test_a_restart_into_test_mode_keeps_the_restart_rules(self):
        g = G()
        g.update(0, drive=ACTIVE)
        g.update(1000, pairing=1, drive=ACTIVE)                                             # a pairing pause ...
        lib.track_gate_set_test(ctypes.byref(g.g), 1)
        s = g.update(5000, pairing=1, drive=ACTIVE)                                         # ... ended by test mode
        self.assertEqual((s.on, s.why, s.new_trip, s.recalibrate), (1, TEST, 0, 1))
        g = G()
        g.update(0, drive=IDLE)                                                             # standing by 5 minutes
        lib.track_gate_set_test(ctypes.byref(g.g), 1)
        s = g.update(300000, drive=IDLE)
        self.assertEqual((s.on, s.new_trip), (1, 1))

    def test_off_again_returns_to_the_rules(self):
        g = G()
        lib.track_gate_set_test(ctypes.byref(g.g), 1)
        self.assertEqual(g.update(0, drive=IDLE).why, TEST)
        lib.track_gate_set_test(ctypes.byref(g.g), 0)
        self.assertEqual((g.update(1000, drive=IDLE).on, g.g.why), (0, NO_DRIVE))


class Motion(unittest.TestCase):
    def test_moving_needs_the_share_and_the_samples(self):
        g = G()
        t = g.frames(0, 1000, 10, 2)                     # 10 samples moved: under the 12-sample minimum
        self.assertFalse(g.moving(t))
        t = g.frames(t, 1200, 10, 2)                     # 12 in the window
        self.assertTrue(g.moving(t))

    def test_half_of_the_window_is_enough(self):
        g = G()
        t = 0
        for k in range(30):                              # 10 fps, every other sample moved: 50 %
            g.sample(t, 1 if k % 2 else 0)
            t += 100
        self.assertTrue(g.moving(t))
        g = G()
        t = 0
        for k in range(30):                              # one in three: 33 %
            g.sample(t, 1 if k % 3 == 0 else 0)
            t += 100
        self.assertFalse(g.moving(t))

    def test_min_level(self):
        g = G(motion_min_level=2)
        t = g.frames(0, 3000, 10, 1)
        self.assertFalse(g.moving(t))
        t = g.frames(t, 6000, 10, 2)
        self.assertTrue(g.moving(t))

    def test_the_hold_and_its_end(self):
        g = G()
        t = g.frames(0, 3000, 10, 3)
        self.assertTrue(g.moving(t))
        last_met = t - 100
        t = g.frames(t, 20000, 10, 0)                    # stopped: still moving within the hold
        self.assertTrue(g.moving(t))
        # the windows kept meeting the rule while the moved samples still made half of them (1.5 s into the stop)
        self.assertTrue(g.moving(last_met + 1500 + 30000 - 200))
        self.assertFalse(g.moving(last_met + 1500 + 30000 + 200))

    def test_frames_without_a_level_are_no_samples(self):
        g = G()
        for k in range(40):
            g.sample(k * 100, -1)
        self.assertFalse(g.moving(4000))
        n = ctypes.c_int()
        self.assertEqual(lib.track_gate_frac_x100(ctypes.byref(g.g), 4000, ctypes.byref(n)), 0)
        self.assertEqual(n.value, 0)

    def test_the_window_is_3_s(self):
        g = G()
        g.frames(0, 2000, 10, 2)                         # 20 moved, then nothing for 2 s
        g.frames(4000, 5300, 10, 0)                      # 13 still: the moved ones left the window
        self.assertFalse(g.g.met and g.g.met_ms >= 4000)
        n = ctypes.c_int()
        self.assertEqual(lib.track_gate_frac_x100(ctypes.byref(g.g), 5200, ctypes.byref(n)), 0)
        self.assertEqual(n.value, 13)

    def test_a_fast_camera_fills_the_ring(self):
        g = G()
        t = g.frames(0, 3000, 30, 1)                     # 90 samples in 3 s: the ring keeps the last 64
        n = ctypes.c_int()
        self.assertEqual(lib.track_gate_frac_x100(ctypes.byref(g.g), t, ctypes.byref(n)), 100)
        self.assertEqual(n.value, 64)
        self.assertTrue(g.moving(t))

    def test_the_uptime_wraps(self):
        g = G()
        t0 = 0xFFFFFFFF - 1000
        for k in range(30):
            g.sample((t0 + k * 100) & 0xFFFFFFFF, 2)
        self.assertTrue(g.moving((t0 + 3000) & 0xFFFFFFFF))
        self.assertTrue(g.moving((t0 + 30000) & 0xFFFFFFFF))


class Restart(unittest.TestCase):
    def test_a_stop_at_a_light_keeps_the_calibration(self):
        g = G()
        t = g.frames(0, 5000, 10, 2)
        self.assertEqual(g.update(t).why, MOVING)
        t = g.frames(t, 60000, 10, 0)                    # 55 s still: standby once the hold ran out
        s = g.update(t)
        self.assertEqual((s.on, s.why), (0, STILL))
        t = g.frames(t, 65000, 10, 2)
        s = g.update(t)
        self.assertEqual((s.on, s.why, s.new_trip, s.recalibrate), (1, MOVING, 0, 0))

    def test_a_long_standby_is_a_new_trip(self):
        g = G()
        g.update(0, drive=ACTIVE)
        g.update(1000, drive=NONE)                       # the phone went: still (cap 1, no samples)
        s = g.update(301000, drive=ACTIVE)
        self.assertEqual((s.on, s.new_trip, s.off_for_ms), (1, 1, 300000))
        g.update(302000, drive=NONE)
        s = g.update(302000 + 299999, drive=ACTIVE)
        self.assertEqual((s.on, s.new_trip), (1, 0))

    def test_idle_to_drive_is_a_new_trip(self):
        g = G()
        g.update(0, drive=ACTIVE)
        g.update(1000, drive=IDLE)
        s = g.update(5000, drive=ACTIVE)
        self.assertEqual((s.on, s.why, s.new_trip, s.recalibrate), (1, DRIVE, 1, 0))
        # a phone that connects mid-standby already in a drive (no idle seen) carries on
        g.update(6000, drive=NONE)
        s = g.update(7000, drive=ACTIVE)
        self.assertEqual((s.on, s.new_trip), (1, 0))

    def test_idle_then_motion_is_not_a_new_trip_unless_long(self):
        g = G()
        g.update(0, drive=ACTIVE)
        g.update(1000, drive=IDLE)
        t = g.frames(1000, 5000, 10, 2)
        s = g.update(t, drive=NONE)                      # the phone went away, the camera sees motion
        self.assertEqual((s.on, s.why, s.new_trip), (1, MOVING, 0))

    def test_after_pairing_recalibrate(self):
        g = G()
        g.update(0, drive=ACTIVE)
        g.update(1000, pairing=1, drive=ACTIVE)
        s = g.update(60000, drive=ACTIVE)
        self.assertEqual((s.on, s.new_trip, s.recalibrate), (1, 0, 1))
        # the aiming stream's end recalibrated during the pause: not again
        g.update(61000, pairing=1)
        lib.track_gate_note_recal(ctypes.byref(g.g))
        s = g.update(70000, drive=ACTIVE)
        self.assertEqual((s.on, s.recalibrate), (1, 0))
        # a long pairing pause: a new trip, which calibrates afresh anyway
        g.update(71000, pairing=1)
        s = g.update(71000 + 300000, drive=ACTIVE)
        self.assertEqual((s.new_trip, s.recalibrate), (1, 0))

    def test_note_recal_while_tracking_is_ignored(self):
        g = G()
        g.update(0, drive=ACTIVE)
        lib.track_gate_note_recal(ctypes.byref(g.g))
        g.update(1000, pairing=1)
        s = g.update(2000, drive=ACTIVE)
        self.assertEqual(s.recalibrate, 1)

    def test_the_first_decision_does_nothing(self):
        for drive in (NONE, IDLE, ACTIVE):
            g = G()
            s = g.update(0, drive=drive)
            self.assertEqual((s.changed, s.new_trip, s.recalibrate), (1, 0, 0))
        g = G()
        g.update(0, drive=IDLE)                          # a boot with the phone idle, then its drive: a new trip
        self.assertEqual(g.update(4000, drive=ACTIVE).new_trip, 1)


if __name__ == "__main__":
    unittest.main()
