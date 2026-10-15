"""The NimBLE glue (firmware/xiao_esp32s3_sense/main/ble_gatt.c) checks the setup claim on every path that can change the
bond store or make the dashcam beep for a phone (docs/BLE_PROTOCOL.md section 2, "Setup claim").  NimBLE does not run on
the host, so these read the source: IDENTIFY goes through the core, the bond-store-full and repeat-pairing answers ask
whether that link holds the claim (never whether the window is open), and INFO reports another link's claim in flags
bit 1.  The core's behaviour behind these calls is tested in tests/test_ble_link.py."""

from __future__ import annotations

import re
import unittest

from tests.test_fw_always_on import MAIN_DIR, function_body, strip_comments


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


class GlueChecksTheClaim(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = strip_comments((MAIN_DIR / "ble_gatt.c").read_text(encoding="utf-8"))
        cls.chr = function_body(cls.src, "static int chr_access(")
        cls.gap = function_body(cls.src, "static int gap_event(struct ble_gap_event *event, void *arg)\n{")   # not the declaration

    def test_holds_claim_asks_the_core_under_the_lock(self):
        body = function_body(self.src, "static bool holds_claim(")
        self.assertRegex(body, r"lock\(\);\s*const bool held = ble_link_holds_claim\(s_L, now_ms\(\), conn\) != 0;\s*unlock\(\);")

    def test_store_full_and_overflow_need_the_claim(self):
        body = function_body(self.src, "static int store_status(")
        self.assertNotIn("s_window_open", body)
        self.assertIn("if (event->event_code == BLE_STORE_EVENT_FULL) return holds_claim(event->full.conn_handle) ? 0 : BLE_HS_ESTORE_CAP;",
                      body)
        overflow = body[body.index("BLE_STORE_EVENT_OVERFLOW"):]
        # the claim is checked before any bond is deleted
        self.assertLess(overflow.index("holds_claim(w.conn_handle)"), overflow.index("ble_gap_unpair("))
        self.assertIn("ble_gap_conn_find_by_addr(&event->overflow.value->sec.peer_addr, &w)", overflow)

    def test_repeat_pairing_needs_the_claim(self):
        body = case_body(self.gap, "case BLE_GAP_EVENT_REPEAT_PAIRING:")
        self.assertNotIn("s_window_open", body)
        self.assertRegex(body, r"if \(holds_claim\(event->repeat_pairing\.conn_handle\) && ble_gap_conn_find\(")
        self.assertLess(body.index("holds_claim("), body.index("ble_store_util_delete_peer("))
        self.assertTrue(body.rstrip().endswith("return BLE_GAP_REPEAT_PAIRING_IGNORE;"))

    def test_identify_goes_through_the_core(self):
        body = case_body(self.chr, "case CHR_IDENTIFY:")
        self.assertIn("const int rc = ble_link_on_identify(s_L, now_ms(), conn, v);", body)
        self.assertIn("return rc == BLE_ID_OK ? 0 : 0x80;", body)
        for gone in ("ble_link_window_open", "ble_link_authorized", "identify()"):
            self.assertNotIn(gone, body)
        # the sound comes back only through the core's BLE_DO_IDENTIFY
        self.assertEqual(re.findall(r"\bidentify\(\);", self.src), ["identify();"])
        self.assertIn("case BLE_DO_IDENTIFY: identify(); break;", self.src)

    def test_info_flags_bit_1_is_another_links_claim(self):
        body = case_body(self.chr, "case CHR_INFO:")
        self.assertIn("const bool busy = ble_link_claim_conn(s_L, now_ms(), &holder) && holder != conn;", body)
        self.assertIn("(busy ? BLE_INFO_FLAG_SETUP_BUSY : 0)", body)
        proto = (MAIN_DIR / "ble_proto.h").read_text(encoding="utf-8")
        self.assertRegex(proto, r"#define BLE_INFO_FLAG_SETUP_BUSY 0x02\b")

    def test_a_refused_bond_is_still_deleted(self):
        body = case_body(self.gap, "case BLE_GAP_EVENT_ENC_CHANGE:")
        self.assertIn("const int ok = new_bond ? ble_link_on_bonded(s_L, now_ms(), conn) : 1;", body)
        self.assertIn("const int auth = ok && d.sec_state.encrypted && d.sec_state.bonded && stored;", body)
        self.assertIn("case BLE_DO_UNPAIR_TERMINATE: post(M_UNPAIR, conn); break;", self.src)


class RecoveryGesture(unittest.TestCase):
    """10 presses within 6 s (button_seq.c, tested in tests/test_fw_pure.py ButtonSequence) reach the glue: every
    phone is disconnected and every bond deleted, then the pairing window opens."""

    def test_the_wipe_is_wired_from_the_button_to_the_bond_store(self):
        alerts = strip_comments((MAIN_DIR / "alerts.c").read_text(encoding="utf-8"))
        self.assertRegex(alerts, r"else if \(be == BUTTON_SEQ_WIPE\) \{\s*void \(\*hook\)\(void\) = s_wipe_hook;\s*if \(hook\) hook\(\);")
        self.assertIn("void alerts_set_wipe_hook(void (*hook)(void)) { s_wipe_hook = hook; }", alerts)
        main = strip_comments((MAIN_DIR / "main.cpp").read_text(encoding="utf-8"))
        self.assertIn("alerts_set_wipe_hook(ble_gatt_wipe_and_open);", main)
        src = strip_comments((MAIN_DIR / "ble_gatt.c").read_text(encoding="utf-8"))
        body = function_body(src, "void ble_gatt_wipe_and_open(")
        self.assertRegex(body, r"if \(s_state != ST_RUNNING\) return;\s*post\(M_UNPAIR_ALL, 0\);\s*post\(M_OPEN_WINDOW, 0\);")
        # M_UNPAIR_ALL disconnects every link and clears the store; M_OPEN_WINDOW opens the 120-s window (and ends any claim)
        unpair = case_body(function_body(src, "static void handle("), "case M_UNPAIR_ALL:")
        self.assertLess(unpair.index("ble_gap_terminate("), unpair.index("ble_store_clear()"))
        self.assertIn("ble_link_open_window(s_L, now_ms(), BLE_WINDOW_MS);", case_body(function_body(src, "static void handle("),
                                                                                       "case M_OPEN_WINDOW:"))


if __name__ == "__main__":
    unittest.main()
