"""The shared compact-picture vectors (tests/ble_vectors.json v3.view.compact, docs/BLE_PROTOCOL.md section 3.4; the RoadWise
app keeps a byte-identical copy): the firmware's view core (ble_view.c through ble_link.c) sends exactly those records for a
stream started with COMMAND 10 arg 3, the firmware's sealer (ble_auth.c, mbedTLS) seals them to exactly those notifications,
and the Python phone (tests/dp_phone.py) reassembles the pictures whose sha256 the vectors give."""

from __future__ import annotations

import ctypes
import hashlib
import json
import unittest
from pathlib import Path

from tests import dp_phone as dp
from tests.test_ble_auth import U32, buf
from tests.test_ble_auth import lib as auth_lib
from tests.test_ble_view import START_COMPACT, Cam

ROOT = Path(__file__).resolve().parents[1]
V3 = json.loads((ROOT / "tests/ble_vectors.json").read_text(encoding="utf-8"))["v3"]
h = bytes.fromhex


class CompactVectors(unittest.TestCase):
    def test_the_view_core_sends_the_vectors_records(self):
        for v in V3["view"]["compact"]:
            with self.subTest(v["desc"]):
                c = Cam(mtu=v["mtu"])
                c.aim(START_COMPACT)
                for img in v["images"]:
                    c.at(c.t + 40)
                    jpeg = h(img["jpeg"])
                    self.assertEqual(c.offer_jpeg(jpeg), img["frame"])
                    recs = c.drain()
                    self.assertEqual([r.hex() for r in recs], img["records"], img["frame"])
                    self.assertEqual({r[0] for r in recs}, {img["kind"]})
                    self.assertEqual({int.from_bytes(r[4:6], "little") for r in recs}, {img["total"]})
                    c.vack(img["frame"])

    def test_the_sealer_seals_them_as_the_vectors_do(self):
        L = auth_lib()
        k_dp = h(V3["session_after_pair"]["k_dp"])
        for v in V3["view"]["compact"]:
            records = [r for img in v["images"] for r in img["records"]]
            self.assertEqual([s["record"] for s in v["sealed"]], records)
            self.assertEqual([s["ctr"] for s in v["sealed"]], list(range(len(records))))
            for s in v["sealed"]:
                rec = h(s["record"])
                out = buf(520)
                n = L.ble_auth_seal_raw(k_dp, 3, s["ctr"], rec, len(rec), out)
                self.assertEqual(out.raw[:n].hex(), s["wire"])
                o, ctr = buf(520), U32()
                self.assertEqual(L.ble_auth_open_raw(k_dp, 3, h(s["wire"]), n, o, ctypes.byref(ctr)), len(rec))

    def test_the_phone_reassembles_the_pictures(self):
        k_dp = h(V3["session_after_pair"]["k_dp"])
        for v in V3["view"]["compact"]:
            with self.subTest(v["desc"]):
                sealer = dp.Sealer(k_dp, bytes(16))
                asm = dp.ViewAssembler()
                for s in v["sealed"]:
                    asm.put(sealer.open_view(h(s["wire"])))
                self.assertEqual([f for f, _ in asm.images], [img["frame"] for img in v["images"]])
                self.assertEqual([hashlib.sha256(p).hexdigest() for _, p in asm.images], [img["sha256"] for img in v["images"]])
                self.assertEqual(asm.kinds, [img["kind"] for img in v["images"]])
                first = h(v["images"][0]["jpeg"])
                self.assertEqual(dp.jpeg_header_len(first), v["hdr_len"])
                self.assertEqual(first[:v["hdr_len"]], dp.jpeg_header(v["hdr_len"], v["hdr_seed"]))
                for img in v["images"][1:]:                                  # kind 2: only the body went
                    jpeg = h(img["jpeg"])
                    self.assertEqual(jpeg[:v["hdr_len"]], first[:v["hdr_len"]])
                    self.assertEqual(b"".join(h(r)[8:] for r in img["records"]), jpeg[v["hdr_len"]:])
                    self.assertEqual(img["total"], img["jpeg_len"] - v["hdr_len"])
                late = dp.ViewAssembler()                                    # a phone without the whole picture: dropped
                for img in v["images"][1:]:
                    for r in img["records"]:
                        late.put(h(r))
                self.assertEqual((late.images, late.no_header, late.acks), ([], 2, [2, 3]))


if __name__ == "__main__":
    unittest.main()
