"""The files the RoadWise app's compatibility rests on stay byte-identical (docs/rewrite/ARCHITECTURE.md section 8): the BLE
link cores, the pairing and crypto code, the self-test, the re-aim flag and the aim score. Their SHA-256 values are the ones
of DashPal firmware 3.6; a change to any of them must be a deliberate decision, made together with the RoadWise app.

ble_gatt.c / ble_gatt.h are not pinned: firmware 4.0 changed their firmware version and the aiming picture's source only
(checked in tests/test_ble_gatt_auth.py and tests/test_fw_aim.py)."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = "firmware/xiao_esp32s3_sense/main/"
CORE = "firmware/components/dms_core/"

PINNED = {
    MAIN + "ble_proto.c": "efe0cc51ec1b03943817cde9514dd6d2a8a7901f7038db1d8c7b773386b7fb36",
    MAIN + "ble_proto.h": "c2dd52bc35e5ce4618f59d5b775e770321057a388e1ba13ceb3e50f0871b9990",
    # Re-pinned for the user's request of 2026-12-08 ("pressing the button once while in pairing mode exits from it", and
    # a pairing sound while the window is open): two calls added, ble_link_end_window (the window's time ends now, as at
    # its timeout) and ble_link_window_gen (a count of the window's openings, for the tick's period).  No frame, field,
    # rule or timing of the link changed.
    MAIN + "ble_link.c": "97aabfab89ae972f47b2ee01972f2822c3a8ae1ff04c168d6bc97d401e1722da",
    MAIN + "ble_link.h": "b17d238691989b4ac64005533d83d221be41207fccac60ad533130a1502c3942",
    MAIN + "ble_view.c": "9f3efc7d7e5199bc73af8783cc0597eb03141233e9ae6e8aa7e9f5dfe8a9ed6b",
    # Re-pinned by the orchestrator's decision of 2026-12-05, on the user's request "make sure the fps of the stream is as
    # high as possible while running whatever needed then", made together with the RoadWise app side: only
    # BLE_VIEW_MIN_PERIOD_MS changed, 250 -> 70 ms, so the vision board's 12 pictures a second (83 ms) set the rate. It is
    # 70 and not 83 on purpose: a gate equal to or just above the vision period aliases (80 ms pictures against an 83 ms
    # gate gave 6.2/s in the ble_gatt_host harness), so the gate must sit clearly below it. The VIEW and AIM formats, the
    # protocol version (3) and the window of 2 (BLE_VIEW_CREDITS) are unchanged; ble_view.c is byte-identical (its pin stays).
    # (and again for a comment that names the button's gestures: BLE_AIM_BUDGET_MS's)
    MAIN + "ble_view.h": "957b8265965ab6391129fc2b2ca18d240fe31f3684d58f64bd9678e38cdd8cd3",
    MAIN + "ble_auth.c": "2ebcb04aa1fc6b23457b996d4431b70571ead4fba6aade4dd2c7254198749c20",
    MAIN + "ble_auth.h": "e07e98b64df8226fdf4cb9d38d8fbb72b2c21ade159786c5a6d46fd93b4b513a",
    MAIN + "ble_crypto.h": "8e5fd6d113e091ba40b0f0df6a2100e1ef7390c2fc7b4d69c2472cb31c355286",
    MAIN + "ble_crypto_mbedtls.c": "e5075f6092c22ae56cdecbc9da696b6ecaf0aa936ca23ad4ee72448b9358b0f8",
    MAIN + "ble_selftest.c": "30b8d0cb1ced816807402514601aa7de640ea64d7e0521d268fdf4a3e95e5d75",
    MAIN + "ble_selftest.h": "0365526244a1a539e400ee87c43362e89216810ebe27b80d15b6bb8325943cc4",
    MAIN + "aim_flag.c": "c9a0be5f678873159d9d359be2de025af77e8a760c401d8b0784cbd9ebe6f6a0",
    MAIN + "aim_flag.h": "04fd22faeb52ad791ae01a818b7ebcfd5b00f661e6969367c87cc8cd5371f0b8",
    CORE + "src/dms_aim.c": "3dc3711dfabd89f19f8cddc2e08b56f98e3503445fa1736727955549d2608451",
    CORE + "include/dms_aim.h": "fb59496260a0bdcb3de363f5f51a450f3fdeda90390c729f9728206e6bf2a3cc",
}


class Frozen(unittest.TestCase):
    def test_byte_identical(self):
        for rel, want in PINNED.items():
            with self.subTest(file=rel):
                self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), want)

    def test_they_are_in_the_build(self):
        cm = (ROOT / MAIN / "CMakeLists.txt").read_text(encoding="utf-8")
        for rel in PINNED:
            if rel.startswith(MAIN) and rel.endswith(".c"):
                with self.subTest(file=rel):
                    self.assertIn(f'"{Path(rel).name}"', cm)


if __name__ == "__main__":
    unittest.main()
