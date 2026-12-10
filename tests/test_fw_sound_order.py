"""main.cpp app_sound_set, checked on the source: the order of the Bluetooth gate and the buzzer's
continuous sound.  A new sound: the gate first (ble_gatt_on_sound may close it: the no-face alert while
no phone is live), then the sound, so a held sound never starts on the buzzer.  An ending sound: cleared
on the buzzer first, so the gate opening (ble_gatt_on_sound with no sound, or the device.ble 0 case)
cannot let the last of a held rhythm sound on the buzzer (the alerts task runs above the back end)."""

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

    def test_an_ending_sound_is_cleared_before_the_gate_can_open(self):
        clear = self.positions(r"if \(cont == SOUND_NONE\) alerts_set_continuous\(SOUND_NONE\);")
        self.assertEqual(len(clear), 1)
        for p in self.positions(r"ble_gatt_on_sound\(") + self.positions(r"alerts_set_cont_gate\("):
            self.assertLess(clear[0], p)

    def test_a_new_sound_reaches_the_buzzer_after_the_gate(self):
        last = self.positions(r"alerts_set_continuous\(cont\);")
        self.assertEqual(len(last), 1)
        for p in self.positions(r"ble_gatt_on_sound\(") + self.positions(r"alerts_set_cont_gate\("):
            self.assertLess(p, last[0])


if __name__ == "__main__":
    unittest.main()
