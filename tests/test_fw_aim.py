"""The setup's aiming picture on the device (main/view_jpeg.c, main/ble_gatt.c, main/main.cpp, main/stream.c, main/alerts.c;
docs/BLE_PROTOCOL.md section 3.5), pinned in the source: its buffers and the encoder's stack only in PSRAM, both wiped when
the stream stops, no picture or face value in any log, its records only after every TX frame and only while NimBLE has
buffers to spare, sealed in direction 3 on the VIEW characteristic, the LED's dash-dot checked before every other pattern,
the score computed after the engine step from the frame's own result, and the USB viewer and the picture never at once."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def body(src: str, head: str) -> str:
    """the braces of the definition that starts with head (a declaration ending in ';' is skipped)"""
    i = src.index(head)
    while ";" in src[i:src.index("{", i)]:
        i = src.index(head, i + 1)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += src[k] == "{"
        depth -= src[k] == "}"
        if depth == 0:
            return src[j:k + 1]
    raise AssertionError(head)


def read(name: str) -> str:
    return strip_comments((MAIN / name).read_text(encoding="utf-8"))


class Memory(unittest.TestCase):
    def test_psram_only(self):
        enc = read("view_jpeg.c")
        allocs = re.findall(r"heap_caps_\w*alloc\w*\([^;]*\)", enc)
        self.assertEqual(len(allocs), 2)
        for a in allocs:
            self.assertIn("MALLOC_CAP_SPIRAM", a)
        self.assertNotRegex(enc, r"\b(malloc|calloc|realloc)\s*\(")
        task = re.search(r"xTaskCreatePinnedToCoreWithCaps\(encoder_task,[^;]*\)", enc)
        self.assertIsNotNone(task)
        self.assertIn("APP_VIEW_TASK_PRIORITY", task.group(0))
        self.assertIn("APP_VIEW_CORE", task.group(0))
        self.assertIn("MALLOC_CAP_SPIRAM", task.group(0))
        gatt = read("ble_gatt.c")
        self.assertRegex(gatt, r"s_view_img = \(uint8_t \*\)heap_caps_calloc\(1, BLE_VIEW_MAX_JPEG, MALLOC_CAP_SPIRAM \| MALLOC_CAP_8BIT\);")
        cfg = (MAIN / "app_config.h").read_text(encoding="utf-8")
        self.assertRegex(cfg, r"#define APP_VIEW_CORE 0\b")
        self.assertRegex(cfg, r"#define APP_VIEW_TASK_PRIORITY 1\b")

    def test_wiped_on_stop(self):
        gatt = read("ble_gatt.c")
        do = body(gatt, "static void on_do(")
        self.assertRegex(do, re.compile(r"case BLE_DO_VIEW:.*?post\(arg \? M_VIEW_ON : M_VIEW_OFF, conn, arg\);", re.S))
        handle = body(gatt, "static void handle(")
        self.assertRegex(handle, r"case M_VIEW_OFF:\s*view_jpeg_wipe\(\);")
        enc = read("view_jpeg.c")
        wipe = body(enc, "static void wipe_now(")
        self.assertIn("memset(s_gray, 0, GRAY_BYTES);", wipe)
        self.assertIn("memset(s_sink, 0, SINK_BYTES);", wipe)
        self.assertIn("if (busy) s_wipe_pending = true;", body(enc, "void view_jpeg_wipe("))   # busy encoder: it wipes when done
        view_put = body(read("ble_gatt.c"), "int ble_gatt_view_put(")
        self.assertIn("const int frame = ble_view_put_image(", view_put)
        self.assertIn("return frame;", view_put)
        view = read("ble_view.c")
        self.assertIn("if (V->img) memset(V->img, 0, V->img_cap);", body(view, "int ble_view_stop("))
        self.assertIn("bc_wipe(rec, sizeof rec);", body(gatt, "static void drain_view("))

    def test_a_stop_in_any_gap_still_wipes(self):
        # an image the link did not take (its stream stopped after the token, even before the downscale) is zeroed
        enc = read("view_jpeg.c")
        task = body(enc, "static void encoder_task(")
        self.assertIn("const int frame = ble_gatt_view_put(token,", task)
        self.assertIn("encoder_release(frame == 0, frame == 0 && !ble_gatt_view_on());", task)
        self.assertNotIn("s_busy", task)
        # the buffers' owner flag and the pending stop change together under one lock: none is missed at the release
        crit = r"taskENTER_CRITICAL\(&s_mux\);(.*?)taskEXIT_CRITICAL\(&s_mux\);"
        rel = body(enc, "static void encoder_release(")
        self.assertIn("if (zero) wipe_now();", rel)
        self.assertRegex(rel, re.compile(crit, re.S))
        self.assertIn("if (!pending) s_busy = false;", re.search(crit, rel, re.S).group(1))
        offer = body(enc, "bool view_jpeg_offer(")
        claim = re.search(crit, offer, re.S)
        self.assertIn("s_busy = true;", claim.group(1))
        self.assertLess(claim.end(), offer.index("ble_view_downscale("))       # claimed before the frame is touched
        wipe = body(enc, "void view_jpeg_wipe(")
        self.assertIn("else s_busy = true;", re.search(crit, wipe, re.S).group(1))
        self.assertLess(re.search(crit, wipe, re.S).end(), wipe.index("wipe_now();"))
        outside = re.sub(crit, " ", enc, flags=re.S)
        self.assertEqual(re.findall(r"s_wipe_pending = \w+;", outside), [])
        self.assertEqual(re.findall(r"s_busy = true;", outside), [])

    def test_nothing_of_the_picture_is_logged_or_stored(self):
        view = read("ble_view.c")
        self.assertNotRegex(view, r"\b(printf|ESP_LOG\w*|puts|fwrite)\b")
        enc = read("view_jpeg.c")
        for m in re.finditer(r"ESP_LOG\w*\(([^;]*)\);", enc):
            self.assertNotRegex(m.group(1), r"s_gray|s_sink|data|token")
        main = read("main.cpp")
        aim = body(main, "static void aim_frame(")
        self.assertNotRegex(aim, r"\b(printf|ESP_LOG\w*|serial_io_\w+|trip_log_\w+|clips_\w+|storage_\w+|stream_offer|hil_\w+)\s*\(")
        drain = body(read("ble_gatt.c"), "static void drain_view(")
        self.assertNotRegex(drain, r"ESP_LOG\w*\(")


class Link(unittest.TestCase):
    def test_records_after_tx_with_buffers_to_spare(self):
        gatt = read("ble_gatt.c")
        task = body(gatt, "static void link_task(")
        self.assertLess(task.index("drain_tx();"), task.index("drain_view();"))
        drain = body(gatt, "static void drain_view(")
        self.assertIn("for (int n = 0; n < BLE_VIEW_BURST; ++n)", drain)
        self.assertIn("ble_link_tx_pending(s_L, (uint16_t)vc) == 0", drain)
        self.assertIn("if (os_msys_num_free() >= BLE_VIEW_MSYS_FREE_MIN)", drain)
        self.assertIn("ble_auth_seal_view(s_A, now, conn, rec, (size_t)len, wire, sizeof wire)", drain)
        self.assertIn("ble_gatts_notify_custom(conn, s_view_handle, om)", drain)
        self.assertEqual(drain.count("ble_gatts_notify_custom("), 1)
        self.assertIn("ble_view_sent(ble_link_view(s_L), now_ms(), rc == 0);", drain)
        self.assertNotIn("s_view_handle", body(gatt, "static void drain_tx("))
        # the link's MTU reaches the core at connect and at every MTU exchange
        gap = body(gatt, "static int gap_event(")
        self.assertIn("ble_link_set_mtu(s_L, now_ms(), conn, ble_att_mtu(conn));", gap)
        self.assertIn("ble_link_set_mtu(s_L, now_ms(), event->mtu.conn_handle, event->mtu.value);", gap)

    def test_led_first(self):
        gatt = read("ble_gatt.c")
        led = body(gatt, "static void led_update(")
        first = re.search(r"if \(([^)]*)\) \{ want = (\w+);", led)
        self.assertEqual(first.groups(), ("s_view_on", "LED_AIMING"))
        alerts_h = (MAIN / "alerts.h").read_text(encoding="utf-8")
        enum = alerts_h[alerts_h.index("typedef enum {", alerts_h.index("LED_BOOT") - 400):alerts_h.index("} led_mode_t;")]
        modes = re.findall(r"^\s*(LED_\w+)", enum, re.M)
        self.assertEqual(modes[-2:], ["LED_AIMING", "LED_MODE_COUNT"])
        self.assertIn("case LED_AIMING: { int64_t t = now_ms % 1000; return t < 600 || (t >= 750 && t < 850); }",
                      read("alerts.c"))
        main = (MAIN / "main.cpp").read_text(encoding="utf-8")
        table = main[main.index("static const char *const LED_TXT[LED_MODE_COUNT] = {"):]
        table = table[:table.index("};")]
        texts = re.findall(r'"([^"]*)"', table)
        self.assertEqual(len(texts), len(modes) - 1)                          # one per mode
        self.assertEqual(len(set(texts)), len(texts))
        self.assertEqual(texts[-1], "dash-dot every 1 s = camera picture going to the phone (aiming)")


class Frame(unittest.TestCase):
    def test_score_after_the_engine_and_only_from_monitored_frames(self):
        main = read("main.cpp")
        fin = body(main, "static void finish_frame(")
        self.assertLess(fin.index("dms_core_step(s_core, &in, &out);"), fin.index("aim_frame(f, &in, cfg);"))
        self.assertIn("if (monitoring && ble_gatt_view_on()) aim_frame(f, &in, cfg);", fin)
        self.assertIn("ble_gatt_view_device(monitoring ? 1 : 0, stream_mode() != STREAM_OFF);", fin)
        aim = body(main, "static void aim_frame(")
        for call in ("dms_aim_box(", "dms_aim_score(", "ble_gatt_aim_put(&a);", "ble_gatt_view_offer((const uint8_t *)f->fb->buf"):
            self.assertIn(call, aim)
        self.assertIn("ai.face = r->face && !r->kept_other;", aim)
        self.assertIn("ai.mirrored = cfg->vehicle.camera_mirrored != 0.0;", aim)
        self.assertNotRegex(aim, r"dms_core_\w+\(|s_core|dms_frontend_\w+\(")   # reads the result, never feeds the engine
        # every path where frames stop reaching the engine closes the camera gate
        pipe = body(main, "static void pipeline_task(")
        self.assertEqual(pipe.count("ble_gatt_view_device("), 4)

    def test_edge_hints_name_the_sent_picture(self):
        # the sensor flips the frame (APP_CAM_VFLIP) before the pipeline takes its landmarks, and that same buffer is the
        # picture sent: the score's edges are already the picture's, so no build swaps top and bottom
        self.assertIn("s->set_vflip(s, APP_CAM_VFLIP);", read("camera_xiao.c"))
        aim = body(read("main.cpp"), "static void aim_frame(")
        self.assertIn("a.hint = (uint8_t)res.hint;", aim)
        self.assertIn("a.score = ble_view_score_byte(res.score, cfg->aim.good_score);", aim)   # the byte agrees with the flag
        self.assertNotIn("APP_CAM_VFLIP", read("main.cpp"))
        self.assertNotRegex(aim, r"DMS_AIM_EDGE_(TOP|BOTTOM)")
        doc = (ROOT / "docs/BLE_PROTOCOL.md").read_text(encoding="utf-8")
        sec = doc[doc.index("### 3.5 The aiming stream"):doc.index("## 4. Connection sequence")]
        self.assertNotIn("swapped", sec)

    def test_the_usb_viewer_and_the_picture_never_at_once(self):
        stream = read("stream.c")
        cmd = body(stream, "void stream_command(")
        self.assertIn("want != STREAM_OFF && ble_gatt_view_on() ? \"the phone's aiming picture is on (setup)\"", cmd)
        self.assertIn("ble_gatt_view_device(0, 1);", read("main.cpp"))                 # the preview has the camera


if __name__ == "__main__":
    unittest.main()
