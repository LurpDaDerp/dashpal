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
    MAIN + "ble_link.c": "d0925813e37ea18dac54ab1686a9f84d34d28fdb6557dce161dd966601dcc36f",
    MAIN + "ble_link.h": "2732896ad5d8262f51f2ace338783cd86c7537f01aaf5a0425d11862fe6ba68e",
    MAIN + "ble_view.c": "9f3efc7d7e5199bc73af8783cc0597eb03141233e9ae6e8aa7e9f5dfe8a9ed6b",
    MAIN + "ble_view.h": "64c7c22479d79e84b3f18d99044016a12958cdf7d80f8994d791c889d11186ba",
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
