"""The XIAO's side of the WE2-XIAO link (DashPal 4.0 platform layer), on the host.

The portable C (firmware/xiao_esp32s3_sense/main/we2_link.c, link_clock.c, view_relay.c) is built with the dp_link codec
(firmware/common/dp_link), dms_aim.c and ble_view.c into firmware/host/build/xiao_link_test (with AddressSanitizer and
UBSan when the compiler has them) and each of its tests runs as a subtest: the receive path through ROM boot noise,
HELLO handling and the boot CONTROLs, CONTROL ACK tracking and retry, the clock mapping's smallest-delay filter, liveness
(1 s stall, 5 s RESETN, pauses, version mismatch), HEALTH (overheat 80 / 70 C, camera error, orientation), and the
aiming-picture relay (same frame_id's AIM, wipes at every stop, refused chunks).

The ESP-IDF glue (app_link.c) cannot run on a host; its rules are checked in the source."""

from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
CORE = ROOT / "firmware/components/dms_core"
DPL = ROOT / "firmware/common/dp_link"
BUILD = ROOT / "firmware/host/build"
HARNESS = ROOT / "firmware/host/xiao_link_test.c"
EXE = BUILD / "xiao_link_test"
SOURCES = [HARNESS, MAIN / "we2_link.c", MAIN / "link_clock.c", MAIN / "view_relay.c", MAIN / "ble_view.c", DPL / "dp_link.c",
           CORE / "src/dms_aim.c", CORE / "src/dms_config_gen.c"]
HEADERS = [MAIN / "we2_link.h", MAIN / "link_clock.h", MAIN / "view_relay.h", MAIN / "ble_view.h", DPL / "dp_link.h",
           CORE / "include/dms_aim.h", CORE / "include/dms_config_gen.h"]


def build() -> Path:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise unittest.SkipTest("no C compiler")
    deps = SOURCES + HEADERS + [Path(__file__)]
    if EXE.is_file() and EXE.stat().st_mtime >= max(d.stat().st_mtime for d in deps):
        return EXE
    BUILD.mkdir(parents=True, exist_ok=True)
    base = [cc, "-O1", "-g", "-std=c99", "-Wall", "-Wextra", "-Werror", "-Wshadow", f"-I{MAIN}", f"-I{DPL}", f"-I{CORE / 'include'}",
            *map(str, SOURCES), "-lm", "-o", str(EXE)]
    san = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
    r = subprocess.run(base[:1] + san + base[1:], capture_output=True, text=True)
    if r.returncode != 0:   # no sanitizer runtime: a plain build (warnings are still errors)
        r = subprocess.run(base, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"xiao_link_test build failed:\n{r.stdout}{r.stderr}")
    return EXE


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def body(src: str, head: str) -> str:
    i = src.index(head)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += src[k] == "{"
        depth -= src[k] == "}"
        if depth == 0:
            return src[j:k + 1]
    raise AssertionError(head)


class LinkCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exe = build()
        cls.names = subprocess.run([str(cls.exe), "list"], capture_output=True, text=True, check=True).stdout.split()

    def test_every_case(self):
        expected = {"boot_sequence", "boot_auto_no_lens", "ctl_retry", "ctl_queue_and_coalesce", "boot_noise", "clock_filter",
                    "clock_through_link", "liveness_stall_reset", "liveness_boot_silent", "liveness_pause", "mismatch", "overheat",
                    "health_orient_camera_err", "view_relay", "view_rate_fallback", "view_stop_wipes", "view_restart_on_hello", "hello_lost", "aim_record", "aim_square", "view_orient",
                    "wipe_flags", "fuzz",
                    # review fixes
                    "liveness_dead_no_flicker", "liveness_camera_error_holds_reset", "liveness_hello_restarts_reset",
                    "mismatch_needs_growing_errors", "state_fix_pause", "state_fix_view_stop", "state_fix_run",
                    "pause_end_restarts_view", "orient_in_flight", "orient_auto_at_aim_start", "overheat_temp_lost",
                    "hello_req_on_reboot", "health_age"}
        self.assertEqual(set(self.names), expected)
        for name in self.names:
            with self.subTest(case=name):
                r = subprocess.run([str(self.exe), name], capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertEqual(r.stdout.strip(), f"ok {name}")


class Contract(unittest.TestCase):
    """the numbers of docs/rewrite/ARCHITECTURE.md section 6 in the code"""

    def test_constants(self):
        h = (MAIN / "we2_link.h").read_text(encoding="utf-8")
        self.assertRegex(h, r"#define WE2_STALL_US 1000000LL")
        self.assertRegex(h, r"#define WE2_RESET_US 5000000LL")
        self.assertRegex(h, r"#define WE2_VIEW_RATE 30u")
        self.assertRegex(h, r"#define WE2_VIEW_RATE_MID 12u")
        self.assertRegex(h, r"#define WE2_VIEW_RATE_OLD 4u")
        c = (MAIN / "link_clock.h").read_text(encoding="utf-8")
        self.assertRegex(c, r"#define LINK_CLOCK_WINDOW_US 10000000LL")
        cfg = (MAIN / "app_config.h").read_text(encoding="utf-8")
        for pat in (r"#define APP_WE2_UART UART_NUM_1\b", r"#define APP_WE2_BAUD 921600\b", r"#define APP_WE2_TX_GPIO 43\b",
                    r"#define APP_WE2_RX_GPIO 44\b", r"#define APP_WE2_RESETN_GPIO 4\b"):
            self.assertRegex(cfg, pat)


class Glue(unittest.TestCase):
    """app_link.c (ESP-IDF): the rules the host cannot run"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = strip_comments((MAIN / "app_link.c").read_text(encoding="utf-8"))

    def test_one_write_per_packet(self):
        w = body(self.src, "static void cb_write(")
        self.assertEqual(w.count("uart_write_bytes("), 1)
        self.assertIn("uart_write_bytes(APP_WE2_UART, buf, n);", w)
        self.assertEqual(self.src.count("uart_write_bytes("), 1)

    def test_quiet_line_from_the_uart_timeout(self):
        task = body(self.src, "static void link_task(")
        # every buffered byte is read first (uart_drain.h); the quiet-line rule runs only with the ring empty
        self.assertIn("if (ud_on_data_event(&port, buf, sizeof buf, ev.timeout_flag)) we2_link_rx_idle(s_L, now_us());", task)
        self.assertIn("uart_set_rx_timeout(APP_WE2_UART, APP_WE2_RX_TOUT_SYMBOLS)", self.src)
        self.assertIn("we2_link_tick(s_L, t);", task)

    def test_resetn_is_an_input_except_the_pulse(self):
        pulse = body(self.src, "static void resetn_pulse(")
        out = pulse.index("GPIO_MODE_OUTPUT")
        self.assertLess(pulse.index("gpio_set_level((gpio_num_t)APP_WE2_RESETN_GPIO, 0);"), out)
        self.assertLess(out, pulse.index("vTaskDelay("))
        self.assertGreater(pulse.rindex("GPIO_MODE_INPUT"), out)
        self.assertIn("GPIO_MODE_INPUT", body(self.src, "static void resetn_input("))
        self.assertEqual(self.src.count("GPIO_MODE_OUTPUT"), 2)   # the pulse, and the hold while the dashcam is off
        hold = body(self.src, "static void resetn_hold_low(")
        self.assertLess(hold.index("gpio_set_level((gpio_num_t)APP_WE2_RESETN_GPIO, 0);"), hold.index("GPIO_MODE_OUTPUT_OD"))
        self.assertLess(hold.index("GPIO_MODE_OUTPUT_OD"), hold.index("gpio_hold_en("))
        start = body(self.src, "int app_link_start(")
        self.assertLess(start.index("resetn_input();"), start.index("uart_install_on_core1()"))

    def test_uart_receive_headroom(self):
        """the UART ISR in IRAM, installed from core 1 (away from Bluetooth on core 0), with a 64-byte FIFO margin"""
        inst = body(self.src, "static void uart_install_task(")
        self.assertIn("&s_uart_q, ESP_INTR_FLAG_IRAM)", inst)
        self.assertEqual(self.src.count("uart_driver_install("), 1)
        self.assertIn("APP_WE2_TASK_CORE", body(self.src, "static int uart_install_on_core1("))
        cfg = (MAIN / "app_config.h").read_text(encoding="utf-8")
        self.assertRegex(cfg, r"#define APP_WE2_TASK_CORE 1\b")
        self.assertRegex(cfg, r"#define APP_WE2_RX_FULL_THRESH 64\b")
        self.assertIn("uart_set_rx_full_threshold(APP_WE2_UART, APP_WE2_RX_FULL_THRESH)", body(self.src, "int app_link_start("))
        defaults = (MAIN.parent / "sdkconfig.defaults").read_text(encoding="utf-8")
        self.assertRegex(defaults, r"(?m)^CONFIG_UART_ISR_IN_IRAM=y$")

    def test_receive_buffer_wiped(self):
        """the link task's stack buffer may hold VIEW chunk bytes: wiped after every read burst"""
        task = body(self.src, "static void link_task(")
        self.assertIn("we2_link_rx(s_L, now_us(), buf, n);", body(self.src, "static void port_sink("))
        drain = (MAIN / "uart_drain.c").read_text(encoding="utf-8")
        d = body(drain, "size_t ud_drain(")
        self.assertLess(d.index("p->sink(p->user, scratch, (size_t)got);"), d.index("w[i] = 0;"))   # wiped after the reads
        self.assertIn("volatile uint8_t *w = scratch;", d)
        self.assertIn("ud_drain(&port, buf, sizeof buf, UD_MAX_ROUNDS);", task)

    def test_lens_principal_point_defaults_to_the_centre(self):
        start = body(self.src, "int app_link_start(")
        self.assertIn("d->lens_cx > 0.0 ? d->lens_cx : APP_WE2_LENS_CX_DEFAULT", start)
        self.assertIn("d->lens_cy > 0.0 ? d->lens_cy : APP_WE2_LENS_CY_DEFAULT", start)
        cfg = (MAIN / "app_config.h").read_text(encoding="utf-8")
        self.assertRegex(cfg, r"#define APP_WE2_LENS_CX_DEFAULT 320\.0\b")
        self.assertRegex(cfg, r"#define APP_WE2_LENS_CY_DEFAULT 240\.0\b")

    def test_storage_partition_kept_where_3x_had_it(self):
        """an update from firmware 3.x keeps config.json and the trip logs: storage at its old offset and size"""
        rows = [[c.strip() for c in line.split(",")] for line in (MAIN.parent / "partitions.csv").read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        parts = {r[0]: r for r in rows}
        self.assertNotIn("models", parts)
        self.assertEqual((parts["storage"][3], parts["storage"][4]), ("0x690000", "0x170000"))
        self.assertEqual((parts["nvs"][3], parts["nvs"][4]), ("0x9000", "0x6000"))
        self.assertNotIn('partition_offset("models")', (ROOT / "tools/release_firmware.py").read_text(encoding="utf-8"))

    def test_view_follows_the_phone_and_every_stop_wipes(self):
        task = body(self.src, "static void link_task(")
        self.assertIn("const int want_view = ble_gatt_view_on() || s_view_test;", task)
        self.assertIn("if (view_relay_take_wipe()) we2_link_view_wipe(s_L);", task)
        self.assertIn("if (want_view != s_L->view_on) we2_link_view(s_L, t, want_view);", task)
        pic = body(self.src, "static void cb_picture(")
        self.assertLess(pic.index("ble_gatt_aim_put(aim);"), pic.index("ble_gatt_view_offer(jpeg, len, orient_k);"))
        self.assertNotRegex(pic, r"ESP_LOG\w*\(|printf\(")   # nothing of the picture is logged
        gatt = strip_comments((MAIN / "ble_gatt.c").read_text(encoding="utf-8"))
        self.assertRegex(body(gatt, "static void service_pending("), r"if \(p & P_VIEW_WIPE\) \{\s*view_relay_wipe\(\);")

    def test_the_orientation_lives_in_nvs(self):
        self.assertIn('#define ORIENT_NVS_NS "dp_we2"', (MAIN / "app_link.c").read_text(encoding="utf-8"))
        start = body(self.src, "int app_link_start(")
        self.assertLess(start.index("orient_load();"), start.index("we2_link_init("))
        # the NVS write waits for the engine task (app_link_service): an NVS commit must not stall the UART drain (audit)
        self.assertIn("orient_store_later(k);", body(self.src, "static void cb_orient("))
        self.assertIn("orient_store((uint8_t)k);", body(self.src, "void app_link_service("))

    def test_frames_reach_the_engine_with_the_mapped_time(self):
        f = body(self.src, "static void cb_frame(")
        self.assertIn("af.t_us = t_us;", f)
        self.assertIn("xQueueSend(s_frame_q, &af, 0)", f)
        self.assertIn("we2_link_note_aim(s_L, f->frame_id, &a);", f)


if __name__ == "__main__":
    unittest.main()
