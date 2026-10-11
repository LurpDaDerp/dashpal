"""The firmware's boot order around the model arenas (main/main.cpp app_main), checked on the source:
tflm_models_promote rebuilds interpreters, so it must run after Bluetooth has taken its internal RAM
and before any task can run a model (the pipeline / back-end tasks; the helper task created by
pipeline_init only waits for a job then)."""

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

    def test_arenas_move_after_bluetooth_before_the_frame_tasks(self):
        models = self.pos(r"tflm_models_init\(\)")
        pipeline = self.pos(r"pipeline_init\(\)")
        ble = self.pos(r"ble_gatt_start\(")
        promote = self.pos(r"tflm_models_promote\(")
        backend_task = self.pos(r'xTaskCreateStaticPinnedToCore\(backend_task')
        pipeline_task = self.pos(r'xTaskCreateStaticPinnedToCore\(pipeline_task')
        self.assertLess(models, ble)
        self.assertLess(pipeline, promote)
        self.assertLess(ble, promote)
        self.assertLess(promote, backend_task)
        self.assertLess(promote, pipeline_task)
        self.assertEqual(len(re.findall(r"tflm_models_promote\(", self.boot)), 1)
        self.assertEqual(len(re.findall(r"ble_gatt_start\(", self.boot)), 1)

    def test_the_boot_reserve_keeps_room_for_bluetooth(self):
        # the arenas leave APP_BLE_INTERNAL_BUDGET free at the boot; the promotion only the base reserve
        self.assertRegex(self.boot, r"tflm_models_set_internal_reserve\(APP_INTERNAL_RESERVE_BYTES \+ \(dev->ble \? APP_BLE_INTERNAL_BUDGET : 0\)\)")
        self.assertRegex(self.boot, r"tflm_models_promote\(APP_INTERNAL_RESERVE_BYTES\)")


if __name__ == "__main__":
    unittest.main()
