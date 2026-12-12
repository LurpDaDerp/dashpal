"""The button's gestures through the XIAO app's own main.cpp (firmware/host/xiao_sim): what each one does, the sounds it
plays, and turning off refused while a connected phone reports the car moving (PROD_SPEC section 7).

The gesture timing itself (button_seq.c) is tested in tests/test_fw_pure.py ButtonSequence; here the simulator's BTN lines
inject what button_seq reports: single (one press), pair (a double press), hold (3 s reached), off (released after it),
wipe (10 s reached), test (five presses: test mode)."""
from __future__ import annotations

import subprocess
import unittest

from tests import xiao_sim_harness as h

EV_POWER_OFF, EV_POWER_OFF_REFUSED = 33, 34
LED_OFF_ARMED = 13


def sounds(lines):
    return [ln.split()[2] for ln in lines if ln.startswith("SND START ")]


class ButtonGestures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if h.dp is None:
            raise unittest.SkipTest("no dp_phone")
        h.build()

    def setUp(self):
        self.sim = h.XSim()
        self.t = 5_000_000

    def tearDown(self):
        if self.sim.p.poll() is None:
            self.sim.close()

    def at(self, dt_ms, *lines):
        self.t += dt_ms * 1000
        return self.sim.send(f"TU {self.t}", *lines)

    def phone_speed(self, kmh):
        self.at(10)
        return self.sim.rx(h.state_frame(kmh))

    def events(self):
        return [e[0] for e in h.got_events(self.sim)]

    def test_double_press_opens_pairing(self):
        out = self.at(100, "BTN pair") + self.at(100)
        self.assertIn("PAIR_OPEN", sounds(out))

    def status_track(self):
        import json
        out = self.at(10, "CMD status") + self.at(300)
        return next(json.loads(ln)["status"]["track"] for ln in out if ln.startswith('{"status"'))

    def test_five_presses_turn_on_test_mode(self):
        self.at(10, "CMD mute")
        out = self.at(100, "BTN test") + self.at(100)
        self.assertEqual(sounds(out), ["TEST_MODE"])                 # heard also when muted
        self.assertTrue(any(ln.startswith("SND START TEST_MODE") and "outcome=played" in ln for ln in out), out)
        self.assertEqual((self.status_track()["on"], self.status_track()["why"]), (1, "test"))
        # a pairing window opened on purpose does not stop it; five presses again change nothing but the sound
        out = self.at(100, "BTN pair") + self.at(100)
        self.assertEqual(sounds(out), ["PAIR_OPEN"])
        self.assertEqual((self.status_track()["on"], self.status_track()["why"]), (1, "test"))
        out = self.at(100, "BTN test") + self.at(100)
        self.assertEqual(sounds(out), ["TEST_MODE"])
        self.assertEqual(self.status_track()["why"], "test")

    def test_hold_10s_forgets_every_phone(self):
        out = self.at(100, "BTN hold") + self.at(100, "BTN wipe") + self.at(100)
        self.assertEqual(sounds(out), ["POWER_OFF", "FORGET"])   # the turn-off cue at 3 s, then the forget at 10 s
        self.assertNotIn("DEEPSLEEP", out)

    def test_the_3s_mark_is_the_turn_off_cue(self):
        out = self.at(100, "BTN hold") + self.at(100)
        self.assertEqual(sounds(out), ["POWER_OFF"])              # at the mark, while still held
        self.assertIn(f"LEDBTN {LED_OFF_ARMED}", out)            # the LED dark at once
        self.assertNotIn("DEEPSLEEP", out)
        self.sim.p.stdin.write(f"TU {self.t + 100_000}\nBTN off\nTU {self.t + 200_000}\n")
        self.sim.p.stdin.flush()
        rest, _ = self.sim.p.communicate(timeout=30)
        self.assertEqual(sounds(rest.splitlines()), [])          # the release turns off with no second sound
        self.assertIn("DEEPSLEEP", rest)
        self.assertNotIn("LEDBTN 14", rest)                      # no fade: the LED stays dark

    def ticks(self, lines):
        return sounds(lines).count("PAIR_TICK")

    def test_no_window_no_tick(self):
        out = self.at(10_000)                                     # a phone paired: no window at power-on, no tick
        self.assertEqual(self.ticks(out), 0)

    def test_double_press_window_ticks_every_3s_and_a_single_press_ends_it(self):
        out = self.at(100, "BTN pair") + self.at(100)
        self.assertEqual(sounds(out), ["PAIR_OPEN"])
        out = self.at(2700)
        self.assertEqual(self.ticks(out), 0)                      # the first tick one period after the opening
        out = self.at(600)
        self.assertEqual(sounds(out), ["PAIR_TICK"])              # 3.0 s (the engine loop serves it within 250 ms here)
        out = self.at(9000)
        self.assertEqual(self.ticks(out), 3)                      # every 3 s
        out = self.at(100, "BTN single") + self.at(100)
        self.assertEqual(sounds(out), ["PAIR_EXIT"])
        out = self.at(10_000)
        self.assertEqual(sounds(out), [])                         # closed: no tick, and no reopening
        out = self.at(100, "BTN single") + self.at(100)
        self.assertEqual(sounds(out), [])                         # a single press with the window closed: nothing

    def test_console_pairing_ticks(self):
        out = self.at(100, "CMD blepair") + self.at(3100)
        self.assertEqual(self.ticks(out), 1)

    def test_turning_off_is_refused_while_moving(self):
        self.phone_speed(60.0)
        out = self.at(100, "BTN hold") + self.at(100, "BTN off") + self.at(500)
        self.assertEqual(sounds(out), ["REFUSED"])            # at the 3-s mark; its release does nothing more
        self.assertNotIn("DEEPSLEEP", out)
        self.assertIn(EV_POWER_OFF_REFUSED, self.events())  # logged to the phone
        # stopped: the same gesture turns it off
        self.phone_speed(0.0)
        out = self.at(100, "BTN hold") + self.at(100)
        self.assertEqual(sounds(out), ["POWER_OFF"])
        self.sim.p.stdin.write(f"TU {self.t + 100_000}\nBTN off\nTU {self.t + 200_000}\n")
        self.sim.p.stdin.flush()
        rest, _ = self.sim.p.communicate(timeout=30)
        self.assertIn("DEEPSLEEP", rest)
        self.assertNotIn("WE2RESET", rest)   # the vision board is paused, never held in reset (D1 could not wake it)

    def test_moving_after_the_3s_mark_still_refuses(self):
        out = self.at(100, "BTN hold") + self.at(100)
        self.assertEqual(sounds(out), ["POWER_OFF"])
        self.phone_speed(40.0)
        out = self.at(100, "BTN off") + self.at(200)
        self.assertEqual(sounds(out), ["REFUSED"])
        self.assertNotIn("DEEPSLEEP", out)


class SleepCommand(unittest.TestCase):
    def test_sleep_command_turns_off_like_the_button(self):
        h.build()
        p = subprocess.run([str(h.BUILD / "xiao_sim")], input="T 2000\nCMD sleep\nT 3000\n", capture_output=True, text=True,
                           timeout=60)
        self.assertIn("POWER_OFF", sounds(p.stdout.splitlines()))
        self.assertIn("DEEPSLEEP", p.stdout)
        self.assertNotIn("WE2RESET", p.stdout)
        self.assertNotIn("WAKETIMER", p.stdout)                  # a bare "sleep": only the buttons wake it

    def test_sleep_seconds_also_wakes_by_timer(self):
        h.build()
        p = subprocess.run([str(h.BUILD / "xiao_sim")], input="T 2000\nCMD sleep 30\nT 3000\n", capture_output=True,
                           text=True, timeout=60)
        self.assertIn("WAKETIMER 30", p.stdout)
        self.assertLess(p.stdout.index("WAKETIMER 30"), p.stdout.index("DEEPSLEEP"))


class SleepSecondsParse(unittest.TestCase):
    def test_sleep_seconds_is_read_before_the_line_is_cut(self):
        """console_fs_handle cuts the console line at its first space: "sleep 20" read after it was a bare "sleep", and the
        dashcam stayed off with no timer (seen on the board). The simulator's CMD line does not pass through serial_io.c."""
        src = (h.ROOT / "firmware/xiao_esp32s3_sense/main/serial_io.c").read_text()
        parse = src.index('!strncmp(line, "sleep ", 6)')
        cut = src.index("console_fs_handle(&CONSOLE_ENV, line)) continue;")
        self.assertLess(parse, cut)
        self.assertIn("if (!sleep_cmd && console_fs_handle(&CONSOLE_ENV, line)) continue;", src)
        self.assertEqual(src.count('!strcmp(line, "sleep")'), 1)


if __name__ == "__main__":
    unittest.main()
