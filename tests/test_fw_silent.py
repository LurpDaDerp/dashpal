"""DASHPAL_DEV_SILENT: in the development build no code path can configure or drive the buzzer pin.

Checked three ways:
1. dev_silent.h maps CONFIG_DASHPAL_DEV_SILENT (main/Kconfig.projbuild, sdkconfig.dev_silent) to DASHPAL_DEV_SILENT.
2. The preprocessed sources of a DEV_SILENT build (tests/test_pin_safety.py's preprocessor): alerts.c has no LEDC call
   and no buzzer pin variable, every GPIO call in it names the on-board LED or a button, and no other file names the
   buzzer pin (GPIO1) in a GPIO / LEDC / RTC call.  The only other LEDC user is status_led.c, on the status LED's own
   pin, timer and channel (not the buzzer's).  The same scan of a normal build does find the buzzer code (so the scan
   is not blind).
3. The built images, when present (firmware/xiao_esp32s3_sense/build_devsilent and build_prod): the DEV_SILENT alerts.c
   object references no LEDC symbol, its sdkconfig has CONFIG_DASHPAL_DEV_SILENT=y and its app image carries the
   DASHPAL-BUILD:DEV-SILENT marker; the normal build has LEDC, the option off and no marker."""
from __future__ import annotations

import glob
import re
import subprocess
import unittest
from pathlib import Path

from tests.test_pin_safety import MAIN, FW, cc, pin_calls, preprocess, sources

ALERTS = MAIN / "alerts.c"
BUZZER_NAMES = re.compile(r"\b(s_buzzer_gpio|buzzer_gpio|s_cfg_gpio|alerts_buzzer_gpio|BZ_CHANNEL|BZ_TIMER)\b")


class DevSilentHeader(unittest.TestCase):
    def value(self, *defs: str) -> str:
        src = '#include "dev_silent.h"\nint v = DASHPAL_DEV_SILENT;\n'
        p = subprocess.run([cc(), "-E", "-P", "-x", "c", f"-I{MAIN}", *defs, "-"], input=src, text=True, capture_output=True, check=True)
        return re.search(r"int v = (\d+);", p.stdout).group(1)

    def test_mapping(self):
        self.assertEqual(self.value(), "0")
        self.assertEqual(self.value("-DCONFIG_DASHPAL_DEV_SILENT=1"), "1")
        self.assertEqual((FW / "sdkconfig.dev_silent").read_text().strip(), "CONFIG_DASHPAL_DEV_SILENT=y")
        self.assertIn("config DASHPAL_DEV_SILENT", (MAIN / "Kconfig.projbuild").read_text())
        for f in ("alerts.c",):
            self.assertIn('#include "dev_silent.h"', (MAIN / f).read_text())


class DevSilentSources(unittest.TestCase):
    def test_alerts_has_no_buzzer_hardware_code(self):
        text = preprocess(ALERTS, True)
        self.assertNotRegex(text, r"\bledc_\w+\s*\(")
        self.assertNotRegex(text, r"\bs_buzzer_gpio\b")
        self.assertNotIn("gpio_set_drive_capability", text)
        calls = pin_calls(text, "alerts.c")
        self.assertTrue(calls)
        for fn, args, pins, problem, _ctx in calls:
            with self.subTest(call=f"{fn}({', '.join(args)})"):
                self.assertIsNone(problem)
                # the on-board LED (none here now) and the buttons only; RESETN (4) is read, never driven, here: D1 is
                # not taken for pressed while the vision board is in reset (button_seq.h)
                self.assertTrue(pins <= {21, 0, 2} or (fn == "gpio_get_level" and pins == {4}), pins)
        # the pin-holding call for deep sleep only holds what was configured: the buzzer pad never is
        self.assertNotRegex(text, r"gpio_hold_en\(\s*(?!21\b)")

    def test_normal_build_does_drive_the_buzzer(self):
        text = preprocess(ALERTS, False)
        self.assertRegex(text, r"\bledc_channel_config\s*\(")
        self.assertTrue(any(pins & {1} for _f, _a, pins, _p, _c in pin_calls(text, "alerts.c")))

    def test_no_other_file_names_the_buzzer_pin_in_a_pin_call(self):
        for path in sources():
            if path.name == "alerts.c":
                continue
            text = preprocess(path, True)
            for fn, args, pins, problem, _ctx in pin_calls(text, path.name):
                with self.subTest(file=path.name, call=fn):
                    self.assertFalse(any(BUZZER_NAMES.search(a) for a in args), args)
                    self.assertFalse(pins & {1}, pins)
            if path.name == "status_led.c":   # the status LED's PWM: its own pin, timer and channel
                for fn, args, pins, _p, _c in pin_calls(text, path.name):
                    if fn == "ledc_channel_config":
                        self.assertEqual(pins, {3})
                self.assertNotRegex(text, r"\(\(ledc_(timer|channel)_t\)\s*1\)")   # the buzzer's timer / channel 1
                self.assertIn("((ledc_channel_t)2)", text)
            else:
                self.assertNotRegex(text, r"\bledc_\w+\s*\(", path.name)

    def test_every_sound_path_still_runs(self):
        """The players and the log run in both builds: only pin_out and the init / sleep pin code are compiled out."""
        silent, normal = preprocess(ALERTS, True), preprocess(ALERTS, False)
        for name in ("static void alerts_task(", "void alerts_play_system_t(", "static void play_once(", "void alerts_play_engine_once(",
                     "void alerts_log_drain(", "sound_tick(&cont, drive)", "sound_tick(&once, drive)", "sound_tick(&sys, drive)"):
            self.assertIn(name, silent)
            self.assertIn(name, normal)
        body = silent[silent.index("static void pin_out("):]
        body = body[:body.index("}")]
        self.assertNotRegex(body, r"\b(tone|buzzer)\s*\(")
        self.assertIn('"DASHPAL-BUILD:DEV-SILENT"', silent)
        self.assertNotIn("DASHPAL-BUILD:DEV-SILENT", normal)


def _nm() -> str | None:
    found = sorted(glob.glob(str(Path.home() / ".espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/xtensa-esp32s3-elf-nm")))
    return found[-1] if found else None


class DevSilentImages(unittest.TestCase):
    def build(self, name: str) -> Path:
        d = FW / name
        if not (d / "dms_xiao_esp32s3_sense.elf").is_file():
            self.skipTest(f"{name} not built")
        return d

    def symbols(self, elf: Path) -> str:
        nm = _nm()
        if not nm:
            self.skipTest("no xtensa nm")
        return subprocess.run([nm, str(elf)], capture_output=True, text=True, check=True).stdout

    def test_dev_silent_image(self):
        d = self.build("build_devsilent")
        self.assertIn("CONFIG_DASHPAL_DEV_SILENT=y", (d / "sdkconfig").read_text().splitlines())
        obj = d / "esp-idf/main/CMakeFiles/__idf_main.dir/alerts.c.obj"
        if obj.is_file():
            self.assertNotRegex(self.symbols(obj), r"(?i)\bledc_")   # the buzzer code: no LEDC (the LED's is elsewhere)
        self.assertIn(b"DASHPAL-BUILD:DEV-SILENT", (d / "dms_xiao_esp32s3_sense.bin").read_bytes())

    def test_normal_image(self):
        d = self.build("build_prod")
        self.assertIn("# CONFIG_DASHPAL_DEV_SILENT is not set", (d / "sdkconfig").read_text().splitlines())
        self.assertRegex(self.symbols(d / "dms_xiao_esp32s3_sense.elf"), r"\bledc_channel_config\b")
        self.assertNotIn(b"DASHPAL-BUILD:DEV-SILENT", (d / "dms_xiao_esp32s3_sense.bin").read_bytes())


if __name__ == "__main__":
    unittest.main()
