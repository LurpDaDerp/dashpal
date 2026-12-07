"""The NimBLE glue of the link v3 (firmware/xiao_esp32s3_sense/main/ble_gatt.c, serial_io.c, main.cpp, docs/BLE_PROTOCOL.md
sections 2.2 and 8).  NimBLE does not run on the host, so these read the source: no Bluetooth pairing or bonding is left
(no bond store, no security manager, no encrypted-attribute flags, the security manager off in sdkconfig.defaults); the
GATT table keeps every handle (AUTH, then VIEW appended; the pairing services 00f1 and 00f2 after 00f0); advertising
names the service ble_link_adv_uuid gives; every RX write is opened by ble_auth before the link core sees it and every
notification is sealed just before NimBLE takes it; the AUTH characteristic goes to ble_auth; IDENTIFY is refused; no
access callback answers 5, 15 or 0x89; the pairing worker runs with its own priority on a PSRAM stack; no pairing code,
label, eFuse burn or link domain is left; the window's sources come from the button and the console; "ble pair" and
"ble unpair" beep; the 10-press wipe reaches ble_auth_forget_all; the back end feeds the tracked face.  The cores behind
these calls are tested in tests/test_ble_auth.py and tests/test_ble_link.py; the self-test's known answers run on the host
here."""

from __future__ import annotations

import ctypes
import json
import re
import unittest

from tests.test_fw_always_on import MAIN_DIR, ROOT, function_body, strip_comments


def case_body(src: str, label: str) -> str:
    """The text of a switch case from its label to the next case / default label at the same depth."""
    start = src.index(label)
    depth = 0
    i = start + len(label)
    while i < len(src):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return src[start:i]
            depth -= 1
        elif depth == 0 and (src.startswith("case ", i) or src.startswith("default:", i)):
            return src[start:i]
        i += 1
    raise AssertionError(f"no end for {label}")


def read(name: str) -> str:
    return strip_comments((MAIN_DIR / name).read_text(encoding="utf-8"))


class NoBluetoothBonding(unittest.TestCase):
    def test_no_bond_store_or_security_manager(self):
        src = read("ble_gatt.c")
        for gone in ("ble_store_", "sm_io_cap", "sm_bonding", "sm_sc", "sm_mitm", "BLE_GAP_EVENT_ENC_CHANGE", "BLE_GAP_EVENT_REPEAT_PAIRING",
                     "ble_gap_unpair", "_ENC", "peer_bonded"):
            self.assertNotIn(gone, src)
        self.assertNotRegex(src, r"\bsm_\w+")
        defaults = (ROOT / "firmware/xiao_esp32s3_sense/sdkconfig.defaults").read_text(encoding="utf-8")
        self.assertIn("# CONFIG_BT_NIMBLE_SECURITY_ENABLE is not set", defaults)
        for gone in ("CONFIG_BT_NIMBLE_SECURITY_ENABLE=y", "CONFIG_BT_NIMBLE_SM_SC", "CONFIG_BT_NIMBLE_NVS_PERSIST", "CONFIG_BT_NIMBLE_MAX_BONDS"):
            self.assertNotIn(gone, defaults)

    def test_gatt_table(self):
        src = read("ble_gatt.c")
        table = src[src.index("static const struct ble_gatt_svc_def SVCS[]"):src.index("static void on_sync(")]
        order = [m.group(1) for m in re.finditer(r"\.uuid = &UUID_(\w+)\.u, \.access_cb", table)]
        self.assertEqual(order, ["INFO", "IDENTIFY", "TX", "RX", "AUTH", "VIEW"])    # AUTH, then VIEW appended: no handle moves
        self.assertIn(".arg = (void *)(intptr_t)CHR_AUTH,", table)
        self.assertRegex(table, r"CHR_AUTH,[^}]*\.flags = BLE_GATT_CHR_F_WRITE \| BLE_GATT_CHR_F_READ\}")
        self.assertRegex(table, r"CHR_VIEW, \.val_handle = &s_view_handle,\s*\.flags = BLE_GATT_CHR_F_NOTIFY\}")   # notify only
        svcs = re.findall(r"\.uuid = &UUID_(\w+)\.u,\s*\.characteristics", table)
        self.assertEqual(svcs, ["SVC", "PAIRING", "PAIRING_SETUP", "PAIRING_OPEN"])   # the pairing services appended after 00f0
        proto = read("ble_proto.h")
        self.assertRegex(proto, r"#define BLE_UUID_AUTH 0x0006\b")
        self.assertRegex(proto, r"#define BLE_UUID_VIEW 0x0007\b")
        self.assertRegex(proto, r"#define BLE_UUID_PAIRING_SETUP 0x00f1\b")
        self.assertRegex(proto, r"#define BLE_UUID_PAIRING_OPEN 0x00f2\b")

    def test_advertising_follows_the_link_core(self):
        adv = function_body(read("ble_gatt.c"), "static void adv_update(")
        self.assertIn("const uint16_t uuid = ble_link_adv_uuid(s_L, now_ms());", adv)
        self.assertNotIn("ble_link_window_open", adv)
        for u in ("UUID_PAIRING_SETUP", "UUID_PAIRING_OPEN", "UUID_PAIRING", "UUID_SVC"):
            self.assertIn(f"&{u}", adv)

    def test_no_pairing_code_left(self):
        """no label, eFuse burn, keygen or link domain anywhere in main/ (the link has no shared secret)"""
        for f in sorted(MAIN_DIR.glob("*.[ch]*")):
            with self.subTest(f=f.name):
                self.assertNotRegex(f.read_text(encoding="utf-8"), r"ble_label|keygen|link_domain|CONFIG_DMS_LINK_DOMAIN|ble_auth_set_code")
        self.assertFalse((MAIN_DIR / "ble_label.c").exists())
        # the link-domain Kconfig option went with the shared secret (commit 1b97ef5 deleted main/Kconfig.projbuild): no
        # Kconfig file of the project may bring it back, and the build must not list the label code
        kconfigs = sorted(set(MAIN_DIR.glob("Kconfig*")) | set(MAIN_DIR.parent.glob("Kconfig*")))
        for k in kconfigs:
            with self.subTest(kconfig=k.name):
                self.assertNotRegex(k.read_text(encoding="utf-8"), r"DMS_LINK_DOMAIN|BLE_LABEL|ble_label")
        self.assertNotRegex((ROOT / "firmware/xiao_esp32s3_sense/sdkconfig.defaults").read_text(encoding="utf-8"), r"DMS_LINK_DOMAIN")
        self.assertNotIn("ble_label.c", (MAIN_DIR / "CMakeLists.txt").read_text(encoding="utf-8"))


class Glue(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = read("ble_gatt.c")
        cls.chr = function_body(cls.src, "static int chr_access(")

    def test_rx_is_opened_before_the_link_core_sees_it(self):
        body = case_body(self.chr, "case CHR_RX:")
        o = body.index("ble_auth_open(s_A, now, conn, buf, n, plain, sizeof plain)")
        self.assertLess(o, body.index("ble_link_on_rx(s_L, now, conn, plain, (size_t)m)"))
        self.assertIn("else if (m == BLE_AUTH_E_NOT_UP) ble_link_on_rx(s_L, now, conn, NULL, 0);", body)
        self.assertEqual(body.count("ble_link_on_rx("), 2)
        self.assertRegex(body, r"lock\(\);[\s\S]*ble_auth_open[\s\S]*unlock\(\);")

    def test_every_notification_is_sealed_under_the_lock_first(self):
        body = function_body(self.src, "static void drain_tx(")
        seal = body.index("ble_auth_seal(s_A, now, tx.conn, tx.buf, tx.len, wire, sizeof wire)")
        self.assertLess(body.index("lock();"), seal)
        self.assertLess(seal, body.index("unlock();"))
        self.assertLess(seal, body.index("ble_gatts_notify_custom(tx.conn, s_tx_handle, om)"))
        self.assertIn("ble_hs_mbuf_from_flat(wire, (uint16_t)n)", body)
        self.assertNotIn("tx.buf, tx.len)", body.replace("ble_auth_seal(s_A, now, tx.conn, tx.buf, tx.len, wire, sizeof wire)", ""))
        self.assertIn("if (have && n < 0) ble_link_tx_done(s_L, now, &tx, 1);", body)   # never in clear

    def test_auth_goes_to_the_core(self):
        body = case_body(self.chr, "case CHR_AUTH:")
        self.assertIn("ble_auth_read(s_A, conn, out, sizeof out)", body)
        self.assertIn("const int rc = ble_auth_write(s_A, now_ms(), conn, mtu, buf, n);", body)
        self.assertIn("const uint16_t mtu = ble_att_mtu(conn);", body)
        self.assertIn("if (n > sizeof buf) return 0x80;", body)
        info = case_body(self.chr, "case CHR_INFO:")
        self.assertIn("ble_auth_info(s_A, now_ms(), conn, out);", info)

    def test_identify_is_refused(self):
        body = case_body(self.chr, "case CHR_IDENTIFY:")
        self.assertIn("return 0x80;", body)
        self.assertNotIn("ble_link_", body)
        self.assertIn("case BLE_DO_IDENTIFY: identify(); break;", self.src)        # COMMAND 1 from an authenticated phone

    def test_no_forbidden_att_status(self):
        returns = re.findall(r"return ([^;]+);", self.chr)
        allowed = {"0", "0x80", "BLE_ATT_ERR_UNLIKELY", "rc", "os_mbuf_append(ctxt->om, out, sizeof out) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES"}
        self.assertTrue(returns)
        for r in returns:
            self.assertIn(r.strip(), allowed, r)
        for bad in ("BLE_ATT_ERR_INSUFFICIENT_AUTHEN", "BLE_ATT_ERR_INSUFFICIENT_ENC", "0x89", "0x05", "0x0f", "0x0F", "return 5", "return 15"):
            self.assertNotIn(bad, self.chr)
        auth = read("ble_auth.c")
        body = function_body(auth, "int ble_auth_write(")
        self.assertEqual(set(re.findall(r"return ([^;]+);", body)), {"0", "0x80"})

    def test_the_worker(self):
        start = function_body(self.src, "int ble_gatt_start(")
        self.assertIn("xTaskCreatePinnedToCoreWithCaps(worker_task, \"ble_auth\", APP_BLE_AUTH_STACK, NULL, APP_BLE_AUTH_PRIORITY, &s_worker, APP_PERIPH_CORE,", start)
        self.assertIn("MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT", start[start.index("worker_task"):])
        cfg = (MAIN_DIR / "app_config.h").read_text(encoding="utf-8")
        self.assertRegex(cfg, r"#define APP_BLE_AUTH_PRIORITY 3\b")
        self.assertRegex(cfg, r"#define APP_BLE_TASK_PRIORITY 5\b")
        self.assertIn("for (;;) worker_round(pdMS_TO_TICKS(500));", function_body(self.src, "static void worker_task("))
        w = function_body(self.src, "static void worker_round(")   # one turn of the worker (the host harness steps it)
        compute = w.index("ble_auth_compute(s_A, job);")
        install = w.index("ble_auth_install(s_A, now_ms(), job);")
        self.assertRegex(w[:compute], r"(?<!un)lock\(\);[^;]*;\s*if \(have\) \{\s*memcpy\(job, s_slot, sizeof \*job\);\s*"
                                      r"bc_wipe\(s_slot, sizeof \*s_slot\);\s*s_slot_full = false;\s*\}\s*unlock\(\);")
        self.assertRegex(w[compute:install], r"(?<!un)lock\(\);\s*$")                # the X25519 outside the lock, install under it
        self.assertIn("ble_auth_make_pair(s_A, pair, pair + 32)", w)
        self.assertIn("xQueueReceive(s_jobq, &token, wait)", w)

    def test_the_queue_carries_no_secret(self):
        """the job (the code, a precomputed private key) waits in a slot the worker wipes; the queue holds a token"""
        self.assertIn("s_jobq = xQueueCreate(1, sizeof(uint8_t));", self.src)
        self.assertNotRegex(self.src, r"xQueue(Send|Receive)\(s_jobq, (&?job|s_slot)")
        put = function_body(self.src, "static int put_job(")
        self.assertLess(put.index("s_slot_full) return -1;"), put.index("memcpy(s_slot, job, sizeof *s_slot);"))
        self.assertIn("xQueueSend(s_jobq, &token, 0) != pdTRUE", put)
        self.assertIn("bc_wipe(s_slot, sizeof *s_slot);", put)                      # a failed send leaves nothing behind
        self.assertIn("return put_job(job);", function_body(self.src, "static int post_job("))
        st = function_body(self.src, "void ble_gatt_selftest_json(")
        self.assertRegex(st, r"(?<!un)lock\(\);\s*posted = put_job\(&job\);\s*unlock\(\);")

    def test_the_status_reports_the_host_task_stack(self):
        h = function_body(self.src, "static void host_task(")
        self.assertRegex(h, r"(?<!un)lock\(\);\s*s_host = xTaskGetCurrentTaskHandle\(\);\s*unlock\(\);\s*nimble_port_run\(\);\s*"
                            r"(?<!un)lock\(\);\s*s_host = NULL;\s*unlock\(\);\s*nimble_port_freertos_deinit\(\);")   # cleared before it deletes itself
        st = function_body(self.src, "void ble_gatt_status_json(")
        read_at = st.index("if (s_host) host_free = (int)uxTaskGetStackHighWaterMark(s_host);")
        self.assertLess(st.index("lock();"), read_at)
        self.assertLess(read_at, st.index("unlock();"))                           # read under the lock
        self.assertIn('\\"nimble_stack_free\\":%d', st)
        self.assertIn('\\"hold\\":{\\"live\\":%d,\\"link\\":%d,\\"src\\":\\"%s\\",\\"left_s\\":%u}', st)   # the setup hold
        self.assertIn('\\"adv\\":\\"%04x\\"', st)
        self.assertIn('\\"hold_commit\\":%u,\\"hold_undo\\":%u', st)
        self.assertNotIn("keyed", st)
        ser = read("serial_io.c")
        self.assertIn("heap_caps_malloc(3072, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);", ser)
        self.assertIn("ble_gatt_status_json(js, 3072);", ser)
        hv = (ROOT / "docs/HARDWARE_VALIDATION.md").read_text(encoding="utf-8")
        self.assertRegex(hv, r"\| H3 \|[^\n]*`nimble_stack_free` >= 512")

    def test_records_at_prepare(self):
        prep = function_body(self.src, "int ble_gatt_prepare(")
        self.assertIn("nvs_get_blob(h, PAIR_NVS_KEY, blob, &n)", prep)
        self.assertIn("ble_auth_load(s_A, blob, n)", prep)
        self.assertIn('#define PAIR_NVS_NS "dp_pair"', self.src)
        save = function_body(self.src, "static int save_records(")
        self.assertLess(save.index("nvs_set_blob"), save.index("nvs_commit"))
        sync = function_body(self.src, "static void on_sync(")
        self.assertIn("ble_auth_set_mac(s_A, s_addr_msb);", sync)

    def test_connect_and_disconnect_reach_the_auth_core(self):
        gap = function_body(self.src, "static int gap_event(struct ble_gap_event *event, void *arg)\n{")
        self.assertIn("ble_auth_on_connect(s_A, now_ms(), conn);", case_body(gap, "case BLE_GAP_EVENT_CONNECT:"))
        self.assertIn("ble_auth_on_disconnect(s_A, conn);", case_body(gap, "case BLE_GAP_EVENT_DISCONNECT:"))


class Console(unittest.TestCase):
    def test_serial_commands(self):
        ser = read("serial_io.c")
        self.assertIn('\\"ble [pair|unpair|on|off|selftest]\\"', ser)
        pair = ser[ser.index('!strcmp(arg, "pair")'):ser.index('!strcmp(arg, "unpair")')]
        self.assertLess(pair.index("alerts_play_system(SOUND_SYSTEM);"), pair.index("ble_gatt_console_pair();"))   # source console
        unpair = ser[ser.index('!strcmp(arg, "unpair")'):ser.index('!strcmp(arg, "selftest")')]
        self.assertLess(unpair.index("alerts_play_system(SOUND_SYSTEM);"), unpair.index("ble_gatt_unpair_all();"))
        self.assertIn("ble_gatt_selftest_json(js, sizeof js);", ser)
        src = read("ble_gatt.c")
        self.assertIn("pend_open(BLE_WSRC_BUTTON);", function_body(src, "void ble_gatt_open_window("))   # 5 presses
        self.assertIn("pend_open(BLE_WSRC_CONSOLE);", function_body(src, "void ble_gatt_console_pair("))
        self.assertRegex(function_body(src, "void ble_gatt_unpair_all("), r"pend\(P_UNPAIR\);\s*pend_open\(BLE_WSRC_CONSOLE\);")

    def test_no_text_speaks_of_bluetooth_bonds(self):
        """the link has no OS bond: nothing tells a driver to forget DashPal in the phone's Bluetooth settings"""
        texts = {"tools/dms_device.py": (ROOT / "tools/dms_device.py").read_text(encoding="utf-8"),
                 "serial_io.h": (MAIN_DIR / "serial_io.h").read_text(encoding="utf-8"),
                 "main.cpp": (MAIN_DIR / "main.cpp").read_text(encoding="utf-8"),
                 "alerts.h": (MAIN_DIR / "alerts.h").read_text(encoding="utf-8"),
                 "buzzer_pattern.c": (MAIN_DIR / "buzzer_pattern.c").read_text(encoding="utf-8")}
        for name, text in texts.items():
            with self.subTest(name=name):
                self.assertNotRegex(text, r"(?i)\bbonds?\b|\bbonded\b|Bluetooth settings")
        self.assertIn("every phone forgotten: each phone must set up again in the RoadWise app", texts["tools/dms_device.py"])
        self.assertIn('"ble [pair|unpair|on|off|selftest]"', texts["serial_io.h"])

    def test_release_folder_holds_no_stale_image(self):
        """firmware/release/ is written by tools/release_firmware.py. The 3.x images (with their models partition and the
        passive-buzzer variant) went with the old pipeline; an image there must carry the source's version."""
        rel_dir = ROOT / "firmware/release"
        self.assertEqual(sorted(p.name for p in rel_dir.glob("*passive*")), [])
        self.assertFalse((rel_dir / "models_partition.bin").exists())
        img = rel_dir / "dms_xiao_esp32s3_sense.bin"
        if img.exists():
            src_v = re.search(r'#define FIRMWARE_VERSION "dms-core (\d+\.\d+\.\d+) \(', (MAIN_DIR / "main.cpp").read_text(encoding="utf-8")).group(1)
            self.assertIn(f"dms-core {src_v}".encode(), img.read_bytes())

    def test_version_is_4_0_0(self):
        """DashPal 4.0: INFO carries 4.0 (the app's re-aim needs >= 3.6, RoadWise reaim.ts REAIM_MIN_FIRMWARE), the DIS string
        "dms-core 4.0.0"; proto_min = proto_max = 3 stays (ble_proto.h, pinned by tests/test_fw_frozen.py)."""
        h = (MAIN_DIR / "ble_gatt.h").read_text(encoding="utf-8")
        self.assertRegex(h, r"#define BLE_FW_MAJOR 4\b[\s\S]*#define BLE_FW_MINOR 0\b[\s\S]*#define BLE_FW_PATCH 0\b")
        self.assertIn('snprintf(fw, sizeof fw, "dms-core %d.%d.%d", BLE_FW_MAJOR, BLE_FW_MINOR, BLE_FW_PATCH);', read("ble_gatt.c"))
        self.assertIn('#define FIRMWARE_VERSION "dms-core 4.0.0 (', (MAIN_DIR / "main.cpp").read_text(encoding="utf-8"))
        self.assertGreaterEqual((4, 0), (3, 6))

    def test_the_back_end_feeds_the_tracked_face(self):
        main = read("main.cpp")
        self.assertRegex(main, r"if \(monitoring && \(f->flags & DP_FF_FACE\) && state != BLE_STATE_NO_FACE && dt > 0\.0 && dt < 1\.0\)\s*"
                               r"ble_gatt_note_face\(")
        self.assertIn("ble_link_note_face(s_L, now_ms(), ms);", function_body(read("ble_gatt.c"), "void ble_gatt_note_face("))


class RecoveryGesture(unittest.TestCase):
    """The button held 10 s (button_seq.c, tested in tests/test_fw_pure.py ButtonSequence) reaches the glue: every phone is
    forgotten and disconnected, then the pairing window opens."""

    def test_the_wipe_is_wired_from_the_button_to_the_records(self):
        alerts = read("alerts.c")
        self.assertRegex(alerts, r"case BUTTON_SEQ_WIPE: e = BUTTON_WIPE; break;")
        main = read("main.cpp")
        buttons = function_body(main, "static void handle_buttons(")
        wipe = buttons[buttons.index("case BUTTON_WIPE:"):]
        self.assertIn("ble_gatt_wipe_and_open();", wipe[:wipe.index("break;", wipe.index("ble_gatt_wipe_and_open"))])
        self.assertIn("handle_buttons(now);", main)
        src = read("ble_gatt.c")
        body = function_body(src, "void ble_gatt_wipe_and_open(")
        self.assertRegex(body, r"if \(s_state != ST_RUNNING\) return;\s*pend\(P_UNPAIR\);[^\n]*\n\s*pend_open\(BLE_WSRC_BUTTON\);")
        # the ble_link task (tests/test_ble_gatt_host.py runs it): unpair before open, every link's terminate flagged
        pending = function_body(src, "static void service_pending(")
        unpair = pending[pending.index("if (p & P_UNPAIR)"):pending.index("if (p & P_OPEN)")]
        self.assertLess(unpair.index("ble_auth_forget_all(s_A, now_ms());"), unpair.index("s_conns[i].term_want = true;"))
        self.assertIn("erase_ns(PAIR_NVS_NS);", unpair)
        self.assertIn("erase_ns(OLD_BOND_NVS_NS);", unpair)
        self.assertIn("ble_link_open_window(s_L, now_ms(), BLE_WINDOW_MS, s_open_src);", pending[pending.index("if (p & P_OPEN)"):])
        self.assertIn("ble_auth_forget(s_A, now, c->conn);", function_body(src, "static void service_conns("))


class SelfTest(unittest.TestCase):
    """the self-test's known answers run on the host, and its v2 strings are the vector file's"""

    def test_passes_on_the_host(self):
        from tests.ble_host_build import build
        lib = ctypes.CDLL(str(build("libble_auth.so")))
        lib.ble_selftest_vectors.restype = ctypes.c_char_p
        self.assertIsNone(lib.ble_selftest_vectors())

    def test_strings_are_the_vectors(self):
        vec = json.loads((ROOT / "tests/ble_vectors.json").read_text(encoding="utf-8"))
        v2, v3 = vec["v2"], vec["v3"]
        src = (MAIN_DIR / "ble_selftest.c").read_text(encoding="utf-8")
        consts = {}
        for m in re.finditer(r'#define (V[23]_\w+)\s+\\?\s*((?:"[^"]*"\s*\\?\s*)+)', src):
            consts[m.group(1)] = "".join(re.findall(r'"([^"]*)"', m.group(2)))
        p, s = v3["pair"], v3["session_after_pair"]
        want = {"V3_MAC": p["mac"], "V3_NC": p["nc"], "V3_PAIR_OPEN": p["pair_open"], "V3_B_PRIV": p["b"], "V3_B_PUB": p["B"],
                "V3_ND": p["nd"], "V3_K_PAIR": p["K_pair"], "V3_PROOF_D": p["proof_d"], "V3_PROOF_P": p["proof_p"], "V3_ID_P": s["id_p"],
                "V3_S_NP": s["np"], "V3_S_ND": s["nd"], "V3_K_DP": s["k_dp"], "V3_K_PD": s["k_pd"], "V2_K_DP": v2["session"]["k_dp"],
                "V2_SEALED_PLAIN": v2["sealed"][0]["plain"], "V2_SEALED_WIRE": v2["sealed"][0]["wire"]}
        self.assertEqual(consts, want)


if __name__ == "__main__":
    unittest.main()
