"""main.cpp app_sound_set, checked on the source: the order of the Bluetooth link's view of the continuous sound
(ble_gatt_on_sound, for STATUS bit 5) and the buzzer's.  An ending sound is cleared on the buzzer first; a new sound
reaches the link before the buzzer.  No gate: every alert sound plays on the buzzer whether or not a phone is live (the
no-face alert, which a gate held silent without a live phone, is gone)."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main/main.cpp"


class SoundOrder(unittest.TestCase):
    def setUp(self) -> None:
        src = MAIN.read_text(encoding="utf-8")
        start = src.index("static void app_sound_set(")
        end = src.index("\n}\n", start)
        self.body = src[src.index("{", start):end]

    def positions(self, pattern: str) -> list[int]:
        found = [m.start() for m in re.finditer(pattern, self.body)]
        self.assertTrue(found, pattern)
        return found

    def test_an_ending_sound_is_cleared_on_the_buzzer_first(self):
        clear = self.positions(r"if \(cont == SOUND_NONE\) alerts_set_continuous\(SOUND_NONE\);")
        self.assertEqual(len(clear), 1)
        for p in self.positions(r"ble_gatt_on_sound\("):
            self.assertLess(clear[0], p)

    def test_a_new_sound_reaches_the_link_before_the_buzzer(self):
        last = self.positions(r"alerts_set_continuous\(cont\);")
        self.assertEqual(len(last), 1)
        for p in self.positions(r"ble_gatt_on_sound\("):
            self.assertLess(p, last[0])

    def test_no_gate(self):
        self.assertNotRegex(self.body, r"gate|NO_FACE")                 # nothing holds a sound silent for the phone
        self.assertRegex(self.body, r"(?m)^\s*ble_gatt_on_sound\(monitored && cont != SOUND_NONE \? code : 0\);")


if __name__ == "__main__":
    unittest.main()
