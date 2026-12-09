"""The setup's aiming picture on the device (DashPal 4.0: the vision board's JPEG relayed by main/app_link.c, we2_link.c and
view_relay.c into main/ble_gatt.c; docs/BLE_PROTOCOL.md section 3.5), pinned in the source: its buffers only in PSRAM, every
buffer wiped when the stream stops (also after the VIEW_STOP's ACK) and chunks refused while no view is on, no picture or
face value in any log, the AIM record from the FRAME of the very frame the picture shows, its records only after every TX
frame and only while NimBLE has buffers to spare, sealed in direction 3 on the VIEW characteristic, and the LED's dash-dot
checked before every other pattern. tests/test_xiao_link.py runs the relay on the host."""

from __future__ import annotations

import re
import subprocess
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
        # the vision board makes the JPEG; on the XIAO the picture lives only in the link task's reassembler (inside the
        # we2_link_t, allocated in PSRAM) and the view core's image buffer (PSRAM)
        relay = read("view_relay.c")
        self.assertNotRegex(relay, r"\b(malloc|calloc|realloc|heap_caps_\w*alloc\w*)\s*\(")
        link = read("app_link.c")
        allocs = re.findall(r"heap_caps_\w*alloc\w*\([^;]*\)", link)
        self.assertEqual(allocs, ["heap_caps_calloc(1, sizeof *s_L, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)"])
        self.assertNotRegex(link, r"\b(malloc|calloc|realloc)\s*\(")
        gatt = read("ble_gatt.c")
        self.assertRegex(gatt, r"s_view_img = \(uint8_t \*\)heap_caps_calloc\(1, BLE_VIEW_MAX_JPEG, MALLOC_CAP_SPIRAM \| MALLOC_CAP_8BIT\);")
        self.assertFalse((MAIN / "view_jpeg.c").exists())   # the camera-frame encoder is gone: the vision board makes the JPEG

    def test_wiped_on_stop(self):
        gatt = read("ble_gatt.c")
        do = body(gatt, "static void on_do(")
        self.assertRegex(do, re.compile(r"case BLE_DO_VIEW:.*?if \(!arg\) pend\(P_VIEW_WIPE\);", re.S))   # never lost to a full queue
        pending = body(gatt, "static void service_pending(")
        self.assertRegex(pending, r"if \(p & P_VIEW_WIPE\) \{\s*view_relay_wipe\(\);")
        relay = read("view_relay.c")
        self.assertIn("__atomic_store_n(&s_wipe, 1, __ATOMIC_SEQ_CST);", body(relay, "void view_relay_wipe("))
        task = body(read("app_link.c"), "static void link_task(")
        self.assertIn("if (view_relay_take_wipe()) we2_link_view_wipe(s_L);", task)
        we2 = read("we2_link.c")
        wipe = body(we2, "static void view_wipe_now(")
        for call in ("dp_view_rx_reset(&L->view);", "dp_rx_reset(&L->rx);", "dp_wipe(L->aim, sizeof L->aim);"):
            self.assertIn(call, wipe)
        stop = body(we2, "void we2_link_view(")
        self.assertLess(stop.index("L->view_stopping = 1;"), stop.rindex("view_wipe_now(L);"))
        self.assertIn("control_op(L, now_us, DP_OP_VIEW_STOP);", stop)
        self.assertIn("if (done.c.op == DP_OP_VIEW_STOP) {", body(we2, "static void ctl_done("))   # again after its ACK
        view_put = body(gatt, "int ble_gatt_view_put(")
        self.assertIn("const int frame = ble_view_put_image(", view_put)
        self.assertIn("return frame;", view_put)
        view = read("ble_view.c")
        self.assertIn("if (V->img) memset(V->img, 0, V->img_cap);", body(view, "int ble_view_stop("))
        self.assertIn("bc_wipe(rec, sizeof rec);", body(gatt, "static void drain_view("))

    def test_chunks_are_refused_without_a_view(self):
        we2 = read("we2_link.c")
        hv = body(we2, "static void handle_view(")
        refused = hv[hv.index("if (!L->view_on || L->view_stopping) {"):hv.index("const int rc = dp_view_rx_push(&L->view, v);")]
        self.assertLess(refused.index("dp_view_rx_reset(&L->view);"), refused.rindex("return;"))
        self.assertNotIn("dp_view_rx_push", refused)
        # a WE2 that still streams with no view on is told to stop again (rate-limited)
        self.assertIn("control_op(L, now_us, DP_OP_VIEW_STOP);", refused)
        self.assertIn("fix_due(L->view_fix_us, now_us)", refused)
        self.assertIn("dp_view_rx_release(&L->view);", hv)   # the reassembler wipes a picture once handed on

    def test_nothing_of_the_picture_is_logged_or_stored(self):
        view = read("ble_view.c")
        self.assertNotRegex(view, r"\b(printf|ESP_LOG\w*|puts|fwrite)\b")
        for name in ("view_relay.c", "we2_link.c", "link_clock.c"):
            self.assertNotRegex(read(name), r"\b(printf|ESP_LOG\w*|puts|fwrite|trip_log_\w+|storage_\w+)\b", name)
        pic = body(read("app_link.c"), "static void cb_picture(")
        self.assertNotRegex(pic, r"\b(printf|ESP_LOG\w*|serial_io_\w+|trip_log_\w+|storage_\w+)\s*\(")
        drain = body(read("ble_gatt.c"), "static void drain_view(")
        self.assertNotRegex(drain, r"ESP_LOG\w*\(")


class Link(unittest.TestCase):
    def test_records_after_tx_with_buffers_to_spare(self):
        gatt = read("ble_gatt.c")
        task = body(gatt, "static void link_round(")
        self.assertLess(task.index("drain_tx();"), task.index("drain_view();"))
        drain = body(gatt, "static void drain_view(")
        self.assertIn("for (int n = 0; n < BLE_VIEW_BURST; ++n)", drain)
        self.assertIn("ble_link_tx_pending(s_L, (uint16_t)vc) == 0", drain)
        self.assertIn("if (os_msys_num_free() >= VIEW_MSYS_FLOOR) om = ble_hs_mbuf_from_flat(wire, (uint16_t)sealed);", drain)
        self.assertIn("#define VIEW_MSYS_FLOOR (CONFIG_BT_NIMBLE_MSYS_2_BLOCK_COUNT + BLE_VIEW_MSYS_FREE_MIN)", gatt)
        sdk = (MAIN.parent / "sdkconfig.defaults").read_text(encoding="utf-8")   # one 320-byte block holds a sealed record
        self.assertIn("CONFIG_BT_NIMBLE_MSYS_1_BLOCK_SIZE=320", sdk)
        self.assertIn("CONFIG_BT_NIMBLE_MSYS_1_BLOCK_COUNT=24", sdk)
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
        self.assertEqual(modes[-5:], ["LED_AIMING", "LED_PAIRED", "LED_OFF_ARMED", "LED_POWER_OFF", "LED_MODE_COUNT"])
        aiming = read("led_pattern.c")
        aiming = aiming[aiming.index("case LED_AIMING:"):aiming.index("case LED_PAIRED:")]
        self.assertIn("phase(now_ms, 1000)", aiming)
        self.assertIn("(t < 600 || (t >= 750 && t < 850))", aiming)
        main = (MAIN / "main.cpp").read_text(encoding="utf-8")
        table = main[main.index("static const char *const LED_TXT[LED_MODE_COUNT] = {"):]
        table = table[:table.index("};")]
        texts = re.findall(r'"([^"]*)"', table)
        self.assertEqual(len(texts), len(modes) - 1)                          # one per mode
        self.assertEqual(len(set(texts)), len(texts))
        self.assertEqual(texts[modes.index("LED_AIMING")], "dash-dot every 1 s = camera picture going to the phone (aiming)")


class Frame(unittest.TestCase):
    def test_the_aim_comes_from_the_same_frame_as_the_picture(self):
        link = read("app_link.c")
        f = body(link, "static void cb_frame(")
        self.assertIn("view_relay_aim(f, &s_settings->engine, &a);", f)
        self.assertIn("we2_link_note_aim(s_L, f->frame_id, &a);", f)
        self.assertIn("if (ble_gatt_view_on()) ble_gatt_aim_put(&a);", f)
        we2 = read("we2_link.c")
        hv = body(we2, "static void handle_view(")
        self.assertIn("const ble_view_aim_t *aim = jpeg ? find_aim(L, frame_id, &orient_k) : NULL;", hv)
        self.assertRegex(hv, r"if \(jpeg && aim\) \{[^}]*on_picture\(L->ops\.user, jpeg, len, frame_id, aim, orient_k\);")
        relay = read("view_relay.c")
        aim = body(relay, "void view_relay_aim(")
        for call in ("dms_aim_score(&ai, score_cfg, &res);", "a->seq = (uint8_t)(f->frame_id & 0xffu);"):
            self.assertIn(call, aim)
        self.assertIn("ai.mirrored = cfg->vehicle.camera_mirrored != 0.0 || (f->flags & DP_FF_MIRRORED) != 0;", aim)
        self.assertNotRegex(aim, r"dms_core_\w+\(|app_engine_\w+\(")   # reads the FRAME, never feeds the engine
        # the camera gate follows the vision board's frames
        fin = body(read("main.cpp"), "static void finish_output(")
        self.assertIn("ble_gatt_view_device(st.hello_seen && !st.stall && !st.camera_err && !st.mismatch && !st.overheated ? 1 : 0, 0);", fin)

    def test_edge_hints_name_the_sent_picture(self):
        # the WE2 measures the AIM inputs in its virtual upright image and encodes the picture from that same image
        # (docs/LINK_PROTOCOL.md "FRAME conventions"): the score's edges are already the picture's, so nothing swaps them here
        aim = body(read("view_relay.c"), "void view_relay_aim(")
        self.assertIn("a->hint = (uint8_t)res.hint;", aim)
        self.assertIn("a->score = ble_view_score_byte(res.score, cfg->aim.good_score);", aim)   # the byte agrees with the flag
        self.assertNotRegex(aim, r"DMS_AIM_EDGE_(TOP|BOTTOM)")
        self.assertNotIn("VFLIP", read("main.cpp") + read("app_link.c") + aim)
        doc = (ROOT / "docs/BLE_PROTOCOL.md").read_text(encoding="utf-8")
        sec = doc[doc.index("### 3.5 The aiming stream"):doc.index("## 4. Connection sequence")]
        self.assertNotIn("swapped", sec)

    def test_no_usb_viewer_any_more(self):
        # the XIAO has no camera frames: the USB viewer is gone, so the view's usb_busy gate is always 0
        self.assertNotIn('"stream.c"', (MAIN / "CMakeLists.txt").read_text(encoding="utf-8"))
        self.assertEqual(re.findall(r"ble_gatt_view_device\(([^;]*)\);", read("main.cpp")),
                         ["st.hello_seen && !st.stall && !st.camera_err && !st.mismatch && !st.overheated ? 1 : 0, 0"])



class AimingFramesNeverReachTheEngine(unittest.TestCase):
    """DP_FF_AIM frames (the vision board's detector-only frames while the picture streams) feed the phone's AIM only: the
    link drops them before the engine queue and counts them (app_link.c cb_frame; the simulator's op_frame does the same)."""

    def test_source(self):
        f = body(read("app_link.c"), "static void cb_frame(")
        self.assertLess(f.index("we2_link_note_aim(s_L, f->frame_id, &a);"), f.index("if (f->flags & DP_FF_AIM) {"))
        self.assertLess(f.index("s_aim_frames++;"), f.index("xQueueSend(s_frame_q"))

    def test_in_the_simulator(self):
        from dms import dp_link as DL
        from tests import xiao_sim_harness as h
        h.build()
        hello = DL.Hello(fw_major=4, fw_minor=0, fw_patch=0, img_w=640, img_h=480, caps=DL.CAP_GAZE | DL.CAP_VIEW | DL.CAP_AIM_FAST)
        lines = [f"WE2 1000000 {DL.encode(hello, 0).hex()}"]
        for i in range(1, 21):
            flags = DL.FF_FACE | (DL.FF_AIM if i % 2 == 0 else 0)
            fr = DL.Frame(frame_id=i, t_cap_us=i * 66_000, flags=flags, img_w=640, img_h=480, iod_px=60.0,
                          lm_box=(0.4, 0.3, 0.6, 0.7))
            lines.append(f"WE2 {1_100_000 + i * 66_000} {DL.encode(fr, i & 0xFF).hex()}")
        lines.append("T 4000")
        p = subprocess.run([str(h.BUILD / "xiao_sim"), "--trace"], input="\n".join(lines) + "\n", capture_output=True, text=True,
                           timeout=60)
        out = p.stdout.splitlines()
        self.assertEqual(sorted(int(ln.split()[1]) for ln in out if ln.startswith("AIMFRAME ")), list(range(2, 21, 2)))
        engine_ids = {c.frame_id for c in h.parse_trace(out) if c.kind == "f"}
        self.assertTrue(engine_ids, p.stdout[-2000:])
        self.assertFalse(engine_ids & set(range(2, 21, 2)))
        self.assertLessEqual(engine_ids, set(range(1, 21, 2)))


if __name__ == "__main__":
    unittest.main()
