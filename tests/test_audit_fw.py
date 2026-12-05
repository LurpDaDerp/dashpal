"""Firmware-side audit fixes (docs/rewrite/tracks/AUDIT.md) that are not engine behaviour.

The C checks (firmware/host/audit/audit_host.c, built here with the host compiler against the shipped sources): the XIAO's
camera-error and reset-hold masks against the WE2's HEALTH bits, a gaze-off HEALTH is no camera error, an NPU fault is
one (RESETN rule kept), models hashed before they load, a locked mount quarter-turn needs a long roll, the UART drain
survives a dropped driver event, and the engine task's clock never runs backwards. The source checks cover the
configuration fixes that only the device build can exercise (task watchdog, brownout level, the Ethos-U cache order).
"""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
XIAO = ROOT / "firmware/xiao_esp32s3_sense"
APP = ROOT / "firmware/we2/app/dashpal_vision"
OUT = ROOT / "build_review" / "AUDIT"


def build_audit_host() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    exe = OUT / "audit_host"
    inc = [MAIN, ROOT / "firmware/common/dp_link", ROOT / "firmware/components/dms_core/include", APP, ROOT / "firmware/we2/mpgraph/include"]
    src = [ROOT / "firmware/host/audit/audit_host.c", MAIN / "we2_link.c", MAIN / "link_clock.c", MAIN / "uart_drain.c", MAIN / "engine_clock.c",
           ROOT / "firmware/common/dp_link/dp_link.c", APP / "dpv_orient.c", APP / "dpv_models.c"]
    cmd = ["cc", "-O1", "-std=c99", "-Wall", "-Wextra", "-Werror"] + [f"-I{p}" for p in inc] + [str(s) for s in src] + ["-lm", "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    return exe


def strip_comments(s: str) -> str:
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", s, flags=re.S)


def body(src: str, head: str) -> str:
    i = src.index(head)
    j = src.index("{", i)
    depth, k = 0, j
    while True:
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[j:k + 1]
        k += 1


class AuditHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        exe = build_audit_host()
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
        cls.lines = r.stdout.splitlines()
        cls.rc = r.returncode

    def case(self, name):
        hit = [ln for ln in self.lines if ln.split()[1:2] == [name] or ln.startswith(f"FAIL {name}:")]
        self.assertEqual(len(hit), 1, self.lines)
        self.assertTrue(hit[0].startswith("ok "), hit[0])

    def test_err_mask_pairs_with_we2_bits(self):
        self.case("err_mask_pairs_with_we2_bits")

    def test_gaze_off_is_not_camera_error(self):
        self.case("gaze_off_is_not_camera_error")

    def test_npu_fault_is_camera_error(self):
        self.case("npu_fault_is_camera_error")

    def test_models_hash_before_load(self):
        self.case("models_hash_before_load")

    def test_locked_k_needs_a_long_roll(self):
        self.case("locked_k_needs_a_long_roll")

    def test_uart_drain_survives_lost_event(self):
        self.case("uart_drain_survives_lost_event")

    def test_engine_clock_never_backwards(self):
        self.case("engine_clock_never_backwards")

    def test_exit_code(self):
        self.assertEqual(self.rc, 0, self.lines)


class XiaoSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = strip_comments((MAIN / "main.cpp").read_text())
        cls.link = strip_comments((MAIN / "app_link.c").read_text())
        cls.cfg = (MAIN / "app_config.h").read_text()
        cls.sdk = (XIAO / "sdkconfig").read_text()
        cls.sdk_def = (XIAO / "sdkconfig.defaults").read_text()

    def test_link_task_drains_every_buffered_byte(self):
        lt = body(self.link, "static void link_task(void *arg)")
        self.assertIn("ud_on_data_event(", lt)
        self.assertIn("ud_drain(", lt)
        self.assertNotIn("ev.size", lt)
        n = int(re.search(r"#define APP_WE2_EVQ_LEN (\d+)", self.cfg).group(1))
        self.assertGreaterEqual(n, 128)

    def test_orientation_nvs_write_left_to_the_engine_task(self):
        self.assertNotIn("orient_store(", body(self.link, "static void cb_orient(void *user, uint8_t k)"))
        self.assertNotIn("orient_store(", body(self.link, "static void serve_requests(int64_t t)"))
        self.assertIn("app_link_service();", body(self.main, "static void engine_task(void *arg)"))

    def test_both_tasks_watched_by_the_task_watchdog(self):
        for src, head in ((self.main, "static void engine_task(void *arg)"), (self.link, "static void link_task(void *arg)")):
            b = body(src, head)
            self.assertIn("esp_task_wdt_add(NULL)", b)
            self.assertIn("esp_task_wdt_reset()", b)
        for s in (self.sdk, self.sdk_def):
            self.assertIn("CONFIG_ESP_TASK_WDT_PANIC=y", s)
            self.assertIn("CONFIG_ESP_TASK_WDT_CHECK_IDLE_TASK_CPU1=y", s)
            self.assertLessEqual(int(re.search(r"CONFIG_ESP_TASK_WDT_TIMEOUT_S=(\d+)", s).group(1)), 10)

    def test_brownout_resets_above_3_volts_minus_margin(self):
        # Espressif ESP32-S3 schematic checklist: VDD3P3_RTC above 3.0 V for in-package flash / PSRAM; level 3 = 2.98 V
        for s in (self.sdk, self.sdk_def):
            self.assertIn("CONFIG_ESP_BROWNOUT_DET_LVL_SEL_3=y", s)
            self.assertNotIn("CONFIG_ESP_BROWNOUT_DET_LVL_SEL_7=y", s)
        self.assertIn("CONFIG_ESP_BROWNOUT_DET_LVL=3", self.sdk)

    def test_xiao_temperature_promises_no_protection(self):
        for p in MAIN.glob("*.[ch]"):
            t = p.read_text()
            self.assertNotIn("power_overheated", t, p.name)
            self.assertNotIn("overheat protection off", t, p.name)

    def test_camera_error_frames_skip_the_engine_and_the_aim_flag(self):
        et = body(self.main, "static void engine_task(void *arg)")
        self.assertRegex(et, r"const bool fault = st\.camera_err \|\| st\.mismatch;")
        self.assertIn("if (got && !fault)", et)
        fo = body(self.main, "static void finish_output(")
        self.assertRegex(fo, r"aim_watched = monitoring && !st\.camera_err")
        self.assertIn("aim_flag_update(&s_aim, aim_watched ?", fo)


class We2Sources(unittest.TestCase):
    def test_ethos_u_invalidation_after_the_job(self):
        src = strip_comments((APP / "dpv_tflm.cc").read_text())
        inv = body(src, 'extern "C" void ethosu_invalidate_dcache(uint32_t* p, size_t bytes)')
        self.assertNotIn("InvalidateDCache", inv)          # only recorded before the wait
        end = body(src, 'extern "C" void ethosu_inference_end(')
        self.assertIn("hx_InvalidateDCache_by_Addr", end)  # done after it

    def test_models_hashed_before_tflm(self):
        src = strip_comments((APP / "dpv_main.c").read_text())
        self.assertNotIn("load_models()", src)
        self.assertIn("dpv_models_bringup(", src)
