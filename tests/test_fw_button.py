"""The button's gestures through the XIAO app's own main.cpp (firmware/host/xiao_sim): what each one does, the sounds it
plays, and turning off refused while a connected phone reports the car moving (PROD_SPEC section 7).

The gesture timing itself (button_seq.c) is tested in tests/test_fw_pure.py ButtonSequence; here the simulator's BTN lines
inject what button_seq reports: pair (a double press), hold (3 s reached), off (released after it), wipe (10 s reached)."""
from __future__ import annotations

import subprocess
import unittest

from tests import xiao_sim_harness as h

EV_POWER_OFF, EV_POWER_OFF_REFUSED = 33, 34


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

    def test_hold_10s_forgets_every_phone(self):
        out = self.at(100, "BTN hold") + self.at(100, "BTN wipe") + self.at(100)
        self.assertEqual(sounds(out), ["TAG_ACK", "FORGET"])
        self.assertNotIn("DEEPSLEEP", out)

    def test_turning_off_is_refused_while_moving(self):
        self.phone_speed(60.0)
        out = self.at(100, "BTN hold") + self.at(100, "BTN off") + self.at(500)
        self.assertEqual(sounds(out), ["REFUSED"])            # at the 3-s mark; its release does nothing more
        self.assertNotIn("DEEPSLEEP", out)
        self.assertIn(EV_POWER_OFF_REFUSED, self.events())  # logged to the phone
        # stopped: the same gesture turns it off
        self.phone_speed(0.0)
        out = self.at(100, "BTN hold") + self.at(100)
        self.assertEqual(sounds(out), ["TAG_ACK"])
        self.sim.p.stdin.write(f"TU {self.t + 100_000}\nBTN off\nTU {self.t + 200_000}\n")
        self.sim.p.stdin.flush()
        rest, _ = self.sim.p.communicate(timeout=30)
        self.assertIn("POWER_OFF", sounds(rest.splitlines()))
        self.assertLess(rest.index("WE2RESET hold"), rest.index("DEEPSLEEP"))   # the vision board held in reset, then off

    def test_moving_after_the_3s_mark_still_refuses(self):
        out = self.at(100, "BTN hold") + self.at(100)
        self.assertEqual(sounds(out), ["TAG_ACK"])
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
        self.assertLess(p.stdout.index("WE2RESET hold"), p.stdout.index("DEEPSLEEP"))


if __name__ == "__main__":
    unittest.main()
