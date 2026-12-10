"""config.json track.* (the tracking gate's knobs, app_settings.c) through the firmware's own loader on the host
(firmware/host/console_host.c, as tests/test_fw_console.py): the defaults, a value inside its range, a value clamped
to its range, a non-finite one rejected; accepted keys count as having an effect."""
from __future__ import annotations

import json
import unittest

from tests import test_fw_console as C

dms_device = C.dms_device

DEFAULTS = [1, 0.5, 3, 30, 300]   # motion_min_level, motion_on_frac, motion_window_s, motion_hold_s, new_trip_idle_s


class TrackSettings(unittest.TestCase):   # ConsoleTest's fixture, not its tests
    setUpClass = C.ConsoleTest.__dict__["setUpClass"]
    setUp = C.ConsoleTest.setUp
    tearDown = C.ConsoleTest.tearDown
    load = C.ConsoleTest.load

    def test_defaults(self):
        self.assertEqual(self.load()["track"], DEFAULTS)

    def test_values_and_clamps(self):
        self.dev.put("config.json", json.dumps({"track": {"motion_min_level": 2, "motion_on_frac": 0.3, "motion_window_s": 5,
                                                          "motion_hold_s": 60, "new_trip_idle_s": 120}}).encode())
        r = self.load()
        self.assertEqual(r["track"], [2, 0.3, 5, 60, 120])
        self.assertEqual((r["ignored"], r["rejected"]), (0, 0))
        self.dev.put("config.json", json.dumps({"track": {"motion_min_level": 9, "motion_on_frac": 0, "motion_window_s": 0.1,
                                                          "motion_hold_s": 1e6, "new_trip_idle_s": 1}}).encode())
        self.assertEqual(self.load()["track"], [3, 0.05, 1, 600, 30])

    def test_unknown_or_bad_track_keys_are_rejected(self):
        self.dev.put("config.json", json.dumps({"track": {"motion_hold": 5}}).encode())
        self.assertEqual(self.load()["rejected"], 1)
        with self.assertRaises(dms_device.DeviceError):
            self.dev.set("track.motion_hold_s", '"long"')
        self.assertEqual(self.dev.set("track.motion_hold_s", "45")["set"], "track.motion_hold_s")
        self.assertEqual(self.load()["track"][3], 45)


if __name__ == "__main__":
    unittest.main()
