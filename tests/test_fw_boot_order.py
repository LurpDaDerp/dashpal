"""The firmware's boot order (main/main.cpp app_main, DashPal 4.0), checked on the source:

- NVS is up before anything reads it: the re-aim flag (dms_aim/need) and, inside app_link_start, the stored mount orientation
  (dp_we2/orient) that goes to the vision board as SET_ORIENT;
- the settings are loaded before the buzzer, the engine and the link use them;
- the Bluetooth link state is prepared before anything can sound (app_sound_set tells it of every continuous sound), the radio
  starts once, and STATUS says "booting" with the kept re-aim flag from then on;
- the engine is initialised before the vision board link starts, and the link starts before the engine task, so no FRAME
  can reach an engine that is not set up, and frames that arrive first wait in the link's queue;
- no camera, model or pipeline code is left in the boot."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main/main.cpp"


class BootOrder(unittest.TestCase):
    def setUp(self) -> None:
        src = MAIN.read_text(encoding="utf-8")
        start = src.index('extern "C" void app_main(void)')
        self.boot = src[start:]

    def pos(self, pattern: str) -> int:
        m = re.search(pattern, self.boot)
        self.assertIsNotNone(m, pattern)
        return m.start()

    def once(self, pattern: str) -> int:
        self.assertEqual(len(re.findall(pattern, self.boot)), 1, pattern)
        return self.pos(pattern)

    def test_nvs_before_its_readers(self):
        nvs = self.pos(r"nvs_flash_init\(\)")   # (again after an erase of a full or old NVS)
        self.assertLess(nvs, self.once(r"aim_flag_load\(\);"))
        self.assertLess(nvs, self.once(r"app_link_start\(&s_settings\)"))

    def test_settings_before_their_users(self):
        load = self.once(r"app_settings_load\(&s_settings\);")
        for user in (r"alerts_init\(", r"app_engine_init\(&s_settings\)", r"app_link_start\(&s_settings\)", r"ble_gatt_prepare\(&bc\)"):
            self.assertLess(load, self.once(user), user)

    def test_bluetooth_prepared_before_anything_sounds_and_started_once(self):
        prepare = self.once(r"ble_gatt_prepare\(&bc\)")
        start = self.once(r"ble_gatt_start\(APP_BLE_INTERNAL_BUDGET, APP_BLE_INTERNAL_FLOOR\)")
        booting = self.once(r"ble_state_paused\(BLE_STATE_BOOTING\);")
        self.assertLess(prepare, start)
        self.assertLess(start, booting)
        self.assertLess(start, self.once(r"app_link_start\(&s_settings\)"))
        self.assertLess(start, self.once(r"alerts_play_once\(SOUND_BOOT\);"))
        self.assertLess(start, self.once(r'xTaskCreateStaticPinnedToCore\(engine_task'))

    def test_engine_then_link_then_engine_task(self):
        engine = self.once(r"app_engine_init\(&s_settings\)")
        link = self.once(r"app_link_start\(&s_settings\)")
        task = self.once(r'xTaskCreateStaticPinnedToCore\(engine_task')
        self.assertLess(engine, link)
        self.assertLess(link, task)
        self.assertLess(self.once(r"trip_log_open\("), task)

    def test_no_camera_or_model_left(self):
        src = MAIN.read_text(encoding="utf-8")
        for gone in ("camera_xiao", "tflm_", "pipeline_", "gaze_worker", "models_store", "behavior_", "clips_", "hil_", "stream_",
                     "camcheck", "image_quality", "dms_core_step", "dms_frontend"):
            self.assertNotIn(gone, src, gone)


if __name__ == "__main__":
    unittest.main()
