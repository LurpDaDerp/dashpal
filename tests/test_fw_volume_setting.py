"""config.json device.buzzer_volume (app_settings.c) through the firmware's own loader on the host (console_host.c, as
tests/test_fw_console.py): the default is the buzzer's own (buzzer_tones.h), whole numbers 0-100 are taken, anything
else is rejected; and the start-up code hands the value to the buzzer."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from tests import test_fw_console as C

dms_device = C.dms_device
MAIN = Path(__file__).resolve().parents[1] / "firmware" / "xiao_esp32s3_sense" / "main"


def default_volume() -> int:
    return int(re.search(r"#define\s+BUZZER_VOLUME_DEFAULT\s+(\d+)", (MAIN / "buzzer_tones.h").read_text()).group(1))


class VolumeSetting(unittest.TestCase):   # ConsoleTest's fixture, not its tests
    setUpClass = C.ConsoleTest.__dict__["setUpClass"]
    setUp = C.ConsoleTest.setUp
    tearDown = C.ConsoleTest.tearDown
    load = C.ConsoleTest.load

    def test_default_is_the_buzzers_own(self):
        self.assertEqual(self.load()["buzzer_volume"], default_volume())

    def test_whole_numbers_0_to_100(self):
        for v in (0, 35, 100):
            self.dev.put("config.json", json.dumps({"device": {"buzzer_volume": v}}).encode())
            r = self.load()
            self.assertEqual((r["buzzer_volume"], r["rejected"]), (v, 0))

    def test_anything_else_is_rejected(self):
        for v in (-1, 101, 50.5):
            self.dev.put("config.json", json.dumps({"device": {"buzzer_volume": v}}).encode())
            r = self.load()
            self.assertEqual((r["buzzer_volume"], r["rejected"]), (default_volume(), 1), v)

    def test_start_up_hands_the_value_to_the_buzzer(self):
        src = (MAIN / "main.cpp").read_text()
        init = src.index("alerts_init(dev->buzzer_gpio")
        self.assertIn("alerts_set_volume(dev->buzzer_volume);", src[init:init + 400])


if __name__ == "__main__":
    unittest.main()
