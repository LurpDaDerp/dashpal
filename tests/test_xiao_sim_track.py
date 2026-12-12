"""End to end on the host (firmware/host/xiao_sim: main.cpp, the engine, the vision-board link and the Bluetooth link cores):
the tracking gate and the buzzer rule as the dashcam lives them.

- a connected phone with no drive: the engine gets no FRAMEs (its ticks run paused), STATUS 5, the LED dim solid, silent;
- the phone's drive starts: tracking, and a new trip;
- the phone is lost: the dashcam's own rule at once (no motion level from the vision board: always);
- the vision board's scene motion: tracking while it moves, standing by after the hold;
- a pairing window opened on purpose pauses tracking; closing it resumes with a recalibration;
- every alert on the buzzer whatever the phone's STATE says (can_play, buzzer_too), and no ALERT frame to the phone;
- test mode (five presses, or the console's "test"): tracking whatever the phone says, the phone's speed ignored, the test sweep at calibration.
Skipped without the cryptography package or the mbedTLS tree (as tests/test_xiao_sim.py)."""
from __future__ import annotations

import json
import unittest

from dms import dp_link as DL
from tests import xiao_sim_harness as H
from tests.engine4_synth import Driver, Seg
from tests.test_ble_proto import ref_encode

CAN_PLAY, BUZZER_TOO, DRIVE, SPEED_VALID = 1, 2, 4, 8
LED_MONITORING = 3
STATE_PAUSED = 5
OFFSET_S, LATENCY_S = 1.5, 0.08        # the XIAO's clock ahead of the vision board's; the FRAME's way over the UART


def state(flags: int, speed_kmh: float | None = None) -> bytes:
    cms = int(round(speed_kmh / 0.036)) if speed_kmh is not None else 0
    return ref_encode("STATE", dict(flags=flags | (SPEED_VALID if speed_kmh is not None else 0), ttl_ds=30, speed_cms=cms,
                                    local_min=0xFFFF, boot_id=H.BOOT, ack_seq=0))


class Run:
    """One scenario: FRAMEs of a synthetic driver at fps, the phone's STATE every second (flags_at(t) -> flags or None:
    none sent), motion_at(t) -> the FRAME's scene-motion level (None: no level), extra simulator lines at XIAO times."""

    def __init__(self, segs, *, fps=10.0, caps=DL.CAP_GAZE | DL.CAP_VIEW | DL.CAP_ORIENT | DL.CAP_LENS, flags_at=lambda t: None,
                 speed_at=lambda t: None, motion_at=lambda t: None, extra=()):
        dr = Driver(fps=fps, seed=5)
        dr.segs = segs
        frames = [fr for fr, _ in dr.frames()]
        items = [(int((frames[0].t + OFFSET_S - 0.5) * 1e6), 0, "we2",
                  DL.encode(DL.Hello(fw_major=4, fw_minor=0, fw_patch=0, img_w=640, img_h=480, caps=caps), 0))]
        for i, fr in enumerate(frames):
            m = H.we2_frame(fr, i + 1, int(round(fr.t * 1e6)))
            lvl = motion_at(fr.t + OFFSET_S)
            if lvl is not None:
                m.flags |= DL.FF_MOTION_OK | (lvl << DL.FF_MOTION_SHIFT)
            items.append((int((fr.t + OFFSET_S + LATENCY_S) * 1e6), 1, "we2", DL.encode(m, (i + 1) & 0xFF)))
        self.end_us = items[-1][0] + 2_000_000
        t_us = items[0][0] + 100_000
        while t_us < self.end_us:
            f = flags_at(t_us * 1e-6)
            if f is not None:
                items.append((t_us, 0, "state", state(f, speed_at(t_us * 1e-6))))
            t_us += 1_000_000
        for t, line in extra:
            items.append((int(t * 1e6), 0, "line", line))
        items.sort(key=lambda x: (x[0], x[1]))
        self.sim = H.XSim()
        try:
            for t_us, _, kind, payload in items:
                if kind == "we2":
                    self.sim.send(f"WE2 {t_us} {payload.hex()}")
                elif kind == "state":
                    self.sim.send(f"TU {t_us}")
                    self.sim.rx(payload)
                else:
                    self.sim.send(f"TU {t_us}", payload)
            self.sim.send(f"TU {self.end_us}")
            self.status = self.json(self.sim.send("CMD status", f"TU {self.end_us + 300_000}"), "status")
        finally:
            self.sim.close()
        self.lines = self.sim.lines

    @staticmethod
    def json(lines, key):
        for ln in lines:
            if ln.startswith("{\"" + key + "\""):
                return json.loads(ln)[key]
        raise AssertionError(f"no {key} line in {lines[-10:]}")

    def eng(self, kind):
        """[(now_s, paused, calibrated)] of the ENG f / k lines"""
        out = []
        for ln in self.lines:
            p = ln.split()
            if ln.startswith(f"ENG {kind} "):
                o = p[p.index("|") + 1:]
                out.append((int(p[4]) * 1e-6, int(p[7]), int(o[7])))
        return out

    def times(self, prefix):
        """XIAO times (s) of the lines starting with prefix, from the ENG / NEWTRIP lines' clock"""
        out, now = [], 0.0
        for ln in self.lines:
            p = ln.split()
            if ln.startswith("ENG ") and len(p) > 4:
                now = int(p[4]) * 1e-6
            elif ln.startswith("NEWTRIP "):
                now = int(p[1]) * 1e-6
            if ln.startswith(prefix):
                out.append(now)
        return out

    def statuses(self):
        return [f["state"] for n, f in self.sim.rx_frames if n == "STATUS"]

    def last_live_status(self):
        """the last STATUS state before the FRAMEs end (then a camera stall, 6)"""
        return [s for s in self.statuses() if s != 6][-1]

    def audible(self, after_line=0):
        """True when the buzzer sounded an engine alert: a continuous request, or an engine one-shot"""
        heard = False
        for ln in self.lines[after_line:]:
            if ln.startswith(("BZ ", "BZ1 ")) and int(ln.split()[1]) != 0:
                heard = True
        return heard


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if H.dp is None:
            raise unittest.SkipTest("the cryptography package is not installed")
        H.build()


class PhoneDecides(Base):
    def test_phone_idle_stands_by(self):
        r = Run([Seg(20)], flags_at=lambda t: CAN_PLAY)
        self.assertEqual(r.eng("f"), [])                                      # no FRAME reached the engine
        ticks = r.eng("k")
        self.assertGreater(len(ticks), 40)                                    # its clock ticked (every 250 ms) ...
        self.assertTrue(all(p == 1 for t, p, _ in ticks if t > 1.2))          # ... paused from the phone's first STATE (1.17 s)
        self.assertEqual(r.last_live_status(), STATE_PAUSED)
        leds = [ln for ln in r.lines if ln.startswith("LED ")]
        self.assertEqual(leds[-2:], [f"LED {LED_MONITORING}", "LED 8"])       # dim solid, then the stall when the FRAMEs end
        self.assertFalse(r.audible(next(i for i, ln in enumerate(r.lines) if ln.startswith("ENG k"))))   # after the boot chime
        self.assertEqual([n for n, _ in r.sim.rx_frames if n == "EVENT"], [])
        self.assertEqual((r.status["track"]["on"], r.status["track"]["why"]), (0, "no_drive"))

    def test_drive_tracks_and_starts_a_new_trip(self):
        r = Run([Seg(25)], flags_at=lambda t: CAN_PLAY if t < 12.0 else CAN_PLAY | DRIVE)
        frames = r.eng("f")
        self.assertTrue(frames)
        self.assertGreaterEqual(frames[0][0], 12.0)                           # only once the drive started
        self.assertLess(frames[0][0], 12.5)
        self.assertEqual(len(r.times("NEWTRIP")), 1)                          # idle -> drive: a new trip
        self.assertGreaterEqual(r.times("NEWTRIP")[0], 12.0)
        self.assertNotEqual(r.last_live_status(), STATE_PAUSED)
        self.assertEqual((r.status["track"]["on"], r.status["track"]["why"]), (1, "drive"))

    def test_phone_lost_falls_back_to_the_dashcams_rule(self):
        for flags in (CAN_PLAY | DRIVE, CAN_PLAY):
            with self.subTest(flags=flags):
                r = Run([Seg(20)], flags_at=lambda t: flags if t < 10.0 else None, extra=[(10.0, "D 1")])
                after = [t for t, _, _ in r.eng("f") if t >= 10.0]
                self.assertTrue(after)
                self.assertLess(after[0], 10.3)                                # at once (no motion level: always)
                self.assertEqual((r.status["track"]["on"], r.status["track"]["why"]), (1, "always"))
                if flags == CAN_PLAY:
                    self.assertEqual([t for t, _, _ in r.eng("f") if t < 10.0], [])

    def test_drive_ends_mid_alert_stops_it_at_once(self):
        segs = [Seg(45), Seg(8, yaw=32)]                                       # calibration, then a long glance (warning)
        r = Run(segs, fps=15.0, flags_at=lambda t: CAN_PLAY | DRIVE if t < 51.0 else CAN_PLAY)
        self.assertIn("PLAY cont 1 0", r.lines, "the glance warning never started on the buzzer")
        self.assertEqual([n for n, _ in r.sim.rx_frames if n.startswith("ALERT")], [])   # nothing to the phone
        self.assertEqual(r.lines[len(r.lines) - r.lines[::-1].index("PLAY cont 1 0"):].count("STOP"), 1)   # stopped once
        bz = [ln for ln in r.lines if ln.startswith("BZ ")]
        self.assertEqual(bz[-1], "BZ 0")                                        # the buzzer off
        self.assertEqual([t for t, _, _ in r.eng("f") if t >= 51.3], [])       # the idle STATE arrives at ~51.17 s


class VisionDecides(Base):
    def test_motion_on_then_off_after_the_hold(self):
        caps = DL.CAP_GAZE | DL.CAP_VIEW | DL.CAP_ORIENT | DL.CAP_LENS | DL.CAP_MOTION
        r = Run([Seg(55)], caps=caps, motion_at=lambda t: 2 if t < 15.0 else 0)
        frames = [t for t, _, _ in r.eng("f")]
        self.assertTrue(frames)
        self.assertLess(frames[0], 4.5)                                         # the scene moves: tracking within ~1.2 s of frames
        # the last 3-s window with half its samples moved ends ~1.5 s after the motion stops; the 30-s hold from there
        self.assertGreater(frames[-1], 15.0 + 30.0)
        self.assertLess(frames[-1], 15.0 + 32.0)                               # then standing by
        self.assertEqual(r.last_live_status(), STATE_PAUSED)
        self.assertEqual((r.status["track"]["on"], r.status["track"]["why"]), (0, "still"))
        self.assertEqual(r.status["track"]["motion"]["cap"], 1)

    def test_no_motion_level_always_tracks(self):
        r = Run([Seg(10)])
        frames = r.eng("f")
        self.assertGreater(len(frames), 90)
        self.assertEqual((r.status["track"]["on"], r.status["track"]["why"], r.status["track"]["motion"]["cap"]), (1, "always", 0))


class Pairing(Base):
    def test_window_pauses_and_resumes_with_a_recalibration(self):
        r = Run([Seg(30)], flags_at=lambda t: CAN_PLAY | DRIVE, extra=[(10.0, "CMD blepair"), (20.0, "BTN single")])
        frames = [t for t, _, _ in r.eng("f")]
        self.assertTrue([t for t in frames if t < 10.0])
        self.assertEqual([t for t in frames if 10.1 <= t < 20.0], [])          # paused while the window is open
        after = [t for t in frames if t >= 20.0]
        self.assertTrue(after)
        self.assertLess(after[0], 20.5)
        self.assertTrue([t for t in r.times("ENG r ") if t >= 20.0])           # recalibrated when it resumed
        self.assertEqual(r.times("NEWTRIP"), [])                                # carried on: no new trip


class TestMode(Base):
    """Five presses of the button: monitoring whatever the phone reports, until the dashcam is turned off."""

    @staticmethod
    def snd(r, name):
        return [ln for ln in r.lines if ln.startswith(f"SND START {name} ")]

    def test_a_phone_with_no_drive_no_longer_stops_it(self):
        r = Run([Seg(45)], flags_at=lambda t: CAN_PLAY, extra=[(5.0, "BTN test")])
        frames = [t for t, _, _ in r.eng("f")]
        self.assertEqual([t for t in frames if t < 5.0], [])                    # standing by for the idle phone ...
        self.assertTrue(frames)
        self.assertLess(frames[0], 5.5)                                          # ... then tracking at once
        self.assertEqual((r.status["track"]["on"], r.status["track"]["why"]), (1, "test"))
        self.assertEqual(len(self.snd(r, "TEST_MODE")), 1)
        calib = self.snd(r, "TEST_CALIB")                                        # the sweep once the centre is learned
        self.assertEqual(len(calib), 1, calib)
        self.assertIn("trig=engine", calib[0])
        self.assertTrue([e for e in r.eng("f") if e[2]])                         # the engine reports calibrated

    def test_the_console_test_command_does_the_same(self):
        r = Run([Seg(45)], flags_at=lambda t: CAN_PLAY, extra=[(5.0, "CMD test")])
        frames = [t for t, _, _ in r.eng("f")]
        self.assertEqual([t for t in frames if t < 5.0], [])
        self.assertTrue(frames)
        self.assertLess(frames[0], 5.5)
        self.assertEqual((r.status["track"]["on"], r.status["track"]["why"]), (1, "test"))
        self.assertEqual(len(self.snd(r, "TEST_MODE")), 1)
        self.assertEqual(len(self.snd(r, "TEST_CALIB")), 1)

    def test_the_phones_speed_is_ignored(self):
        segs = [Seg(45), Seg(8, yaw=32)]                                         # calibration, then a long glance
        slow = dict(fps=15.0, flags_at=lambda t: CAN_PLAY | DRIVE, speed_at=lambda t: 10.0)
        r = Run(segs, **slow)
        self.assertNotIn("PLAY cont 1 0", r.lines)                              # 10 km/h: no distraction warning
        self.assertEqual(self.snd(r, "TEST_CALIB"), [])
        r = Run(segs, extra=[(2.0, "BTN test")], **slow)
        self.assertIn("PLAY cont 1 0", r.lines)                                 # test mode: the warning sounds
        self.assertEqual(len(self.snd(r, "TEST_CALIB")), 1)


class BuzzerSwitch(Base):
    """The phone's STATE bits can_play and buzzer_too change nothing: every engine alert sounds on the buzzer, and no
    ALERT, ALERT_STOP or ALERT_FALLBACK goes to the phone."""
    SEGS = [Seg(45), Seg(6, yaw=32), Seg(5), Seg(4.2, closed=True), Seg(5)]   # calibration, a glance, closed eyes

    def run_with(self, flags):
        return Run(self.SEGS, fps=15.0, flags_at=lambda t: flags, speed_at=lambda t: 60.0)

    def test_every_flag_combination_sounds_on_the_buzzer(self):
        played = {}
        for flags in (CAN_PLAY | DRIVE, CAN_PLAY | DRIVE | BUZZER_TOO, DRIVE, DRIVE | BUZZER_TOO):
            with self.subTest(flags=flags):
                r = self.run_with(flags)
                first = next(i for i, ln in enumerate(r.lines) if ln.startswith("ENG f"))
                self.assertTrue(r.audible(first))
                self.assertEqual([n for n, _ in r.sim.rx_frames if n.startswith("ALERT")], [])
                self.assertFalse([ln for ln in r.lines if ln.startswith("BZGATE")])   # no gate: nothing held for the phone
                played[flags] = [ln for ln in r.lines if ln.startswith(("PLAY cont", "BZ "))]
        self.assertEqual(len({tuple(v) for v in played.values()}), 1, played)         # the same sounds whatever the bits


if __name__ == "__main__":
    unittest.main()
