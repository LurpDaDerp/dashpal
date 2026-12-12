"""The DashPal BLE protocol v1 codec (firmware/xiao_esp32s3_sense/main/ble_proto.c) against the golden vectors
(tests/ble_vectors.json, docs/BLE_PROTOCOL.md section 3), both ways, plus an independent Python reference
encoder for the vectors themselves and a fuzz pass (never a crash, never an accepted short frame).

The C is built into ``firmware/host/build/libble_host.so`` (with ble_link.c, tests/test_ble_link.py) with plain
``cc`` when a source is newer than the library; the simulator and the link v2 libraries are built by
firmware/host/build_ble.sh (tests/ble_host_build.py)."""

from __future__ import annotations

import ctypes
import json
import random
import shutil
import struct
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
VECTORS = json.loads((ROOT / "tests/ble_vectors.json").read_text())
V3 = VECTORS["v3"]
SCHEMA = {**VECTORS["schema"], **V3["schema"]}            # a v3 codec knows the top-level schema plus v3's
VALID = VECTORS["valid"] + V3["valid"]
INVALID = VECTORS["invalid"] + V3["invalid"]
LIB_SOURCES = [MAIN / "ble_proto.c", MAIN / "ble_link.c", MAIN / "ble_view.c"]
LIB_HEADERS = [MAIN / "ble_proto.h", MAIN / "ble_link.h", MAIN / "ble_view.h"]
CFLAGS = ["-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-Wshadow", "-Wconversion", "-Wno-sign-conversion"]

E_OK, E_SHORT, E_TYPE, E_VERSION = 0, -1, -2, -3
REASON = {"short": E_SHORT, "type": E_TYPE, "version": E_VERSION}
DIR = {"tx": 0, "rx": 1}


def _cc() -> str:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise unittest.SkipTest("no C compiler")
    return cc


def _stale(target: Path, deps: list[Path]) -> bool:
    return not target.is_file() or target.stat().st_mtime < max(d.stat().st_mtime for d in deps if d.is_file())


def build_ble_lib() -> Path:
    """libble_host.so: ble_proto.c + ble_link.c + ble_view.c (all pure C99)."""
    lib = BUILD / "libble_host.so"
    sources = [s for s in LIB_SOURCES if s.is_file()]
    if _stale(lib, sources + [h for h in LIB_HEADERS if h.is_file()] + [Path(__file__)]):
        BUILD.mkdir(parents=True, exist_ok=True)
        subprocess.run([_cc(), *CFLAGS, "-fPIC", "-shared", f"-I{MAIN}", *map(str, sources), "-lm", "-o", str(lib)], check=True)
    return lib


class Info(ctypes.Structure):
    _fields_ = [("ver", ctypes.c_uint8), ("proto_min", ctypes.c_uint8), ("proto_max", ctypes.c_uint8), ("fw_major", ctypes.c_uint8),
                ("fw_minor", ctypes.c_uint8), ("mac", ctypes.c_uint8 * 6), ("peer_bonded", ctypes.c_uint8), ("bond_count", ctypes.c_uint8),
                ("flags", ctypes.c_uint8)]


def load_lib():
    lib = ctypes.CDLL(str(build_ble_lib()))
    lib.ble_frame_len.argtypes = [ctypes.c_int]
    lib.ble_frame_len.restype = ctypes.c_int
    lib.ble_frame_dir.argtypes = [ctypes.c_int]
    lib.ble_frame_dir.restype = ctypes.c_int
    lib.ble_type_name.argtypes = [ctypes.c_int]
    lib.ble_type_name.restype = ctypes.c_char_p
    lib.ble_field_count.argtypes = [ctypes.c_int]
    lib.ble_field_count.restype = ctypes.c_int
    lib.ble_field_name.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ble_field_name.restype = ctypes.c_char_p
    lib.ble_pack.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p]
    lib.ble_pack.restype = ctypes.c_int
    lib.ble_unpack.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64)]
    lib.ble_unpack.restype = ctypes.c_int
    lib.ble_info_pack.argtypes = [ctypes.POINTER(Info), ctypes.c_char_p]
    lib.ble_info_pack.restype = None
    lib.ble_info_unpack.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(Info)]
    lib.ble_info_unpack.restype = ctypes.c_int
    return lib


# --- an independent reference (struct), checked against the vectors ---------------------------------
FMT = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "u64": "Q"}


def ref_encode(name: str, fields: dict) -> bytes:
    sch = SCHEMA[name]
    out = bytes([sch["type"], 1])
    for f, k in sch["fields"]:
        out += struct.pack("<" + FMT[k], 0 if f == "rsv" else fields[f])
    return out


def ref_decode(raw: bytes, direction: str):
    if len(raw) < 2:
        return "short"
    by_type = {s["type"]: (n, s) for n, s in SCHEMA.items()}
    if raw[0] not in by_type or by_type[raw[0]][1]["dir"] != direction:
        return "type"
    if raw[1] != 1:
        return "version"
    name, sch = by_type[raw[0]]
    if len(raw) < sch.get("min_len", sch["len"]):
        return "short"
    pos, out = 2, {}
    for f, k in sch["fields"]:
        size = struct.calcsize("<" + FMT[k])
        # a field past min_len (added later) reads as 0 when the sender did not send it
        (val,) = struct.unpack_from("<" + FMT[k], raw, pos) if pos + size <= len(raw) else (0,)
        pos += size
        if f != "rsv":
            out[f] = val
    return name, out


class Vectors(unittest.TestCase):
    """The vector file is self-consistent (independent of the C)."""

    def test_reference_encoder_matches_every_valid_vector(self):
        for v in VALID:
            with self.subTest(v["desc"]):
                raw = ref_encode(v["type"], v["fields"])
                self.assertEqual(raw.hex(), v["hex"])
                self.assertLessEqual(len(raw), VECTORS["max_frame_len"])
                self.assertEqual(len(raw), SCHEMA[v["type"]]["len"])
                self.assertEqual(ref_decode(raw, v["dir"]), (v["type"], v["fields"]))

    def test_reference_decoder_on_decode_only_and_invalid(self):
        for v in VECTORS["decode_only"]:
            with self.subTest(v["desc"]):
                self.assertEqual(ref_decode(bytes.fromhex(v["hex"]), v["dir"]), (v["type"], v["fields"]))
        for v in INVALID:
            with self.subTest(v["desc"]):
                self.assertEqual(ref_decode(bytes.fromhex(v["hex"]), v["dir"]), v["reason"])

    def test_coverage(self):
        """Every frame type both ways, INFO, edges, a 2-trailing-byte frame and each rejection reason."""
        self.assertEqual({v["type"] for v in VECTORS["valid"]}, set(VECTORS["schema"]))
        self.assertTrue(any(len(bytes.fromhex(v["hex"])) == VECTORS["schema"][v["type"]]["len"] + 2 for v in VECTORS["decode_only"]))
        self.assertEqual({v["reason"] for v in VECTORS["invalid"]}, {"short", "type", "version"})
        self.assertEqual({v["dir"] for v in VECTORS["invalid"]}, {"tx", "rx"})
        self.assertTrue(VECTORS["info"]["valid"] and VECTORS["info"]["decode_only"] and VECTORS["info"]["invalid"])
        for v in VECTORS["info"]["valid"] + VECTORS["info"]["decode_only"]:
            self.assertEqual(v["dashcam_id"], v["fields"]["mac"])
            self.assertEqual(v["name"], "DashPal-" + v["fields"]["mac"][-4:].upper())
        self.assertEqual(min(v["fields"]["value_x10"] for v in VECTORS["valid"] if v["type"] == "EVENT"), -32768)
        self.assertEqual(max(v["fields"]["value_x10"] for v in VECTORS["valid"] if v["type"] == "EVENT"), 32767)
        self.assertEqual(min(v["fields"]["temp_c"] for v in VECTORS["valid"] if v["type"] == "STATUS"), -128)
        self.assertEqual(max(v["fields"]["epoch_ms"] for v in VECTORS["valid"] if v["type"] == "TIME_PING"), 2 ** 53 - 1)
        self.assertEqual({v["fields"]["op"] for v in VECTORS["valid"] if v["type"] == "COMMAND"}, set(range(1, 8)))
        self.assertEqual({v["fields"]["detail"] for v in VECTORS["valid"] if v["type"] == "EVENT"}, set(range(0, 6)))

    def test_v3_coverage(self):
        """v3: every new frame type, every VIEW_STATE reason, the COMMAND ops 8-11, both signed extremes, each rejection"""
        self.assertEqual(V3["link_version"], 3)
        self.assertFalse(set(V3["schema"]) & set(VECTORS["schema"]))
        self.assertEqual({s["type"] for s in V3["schema"].values()}, {0x0A, 0x0B, 0x0C})
        self.assertTrue({v["type"] for v in V3["valid"]} >= set(V3["schema"]))
        self.assertEqual({v["fields"]["reason"] for v in V3["valid"] if v["type"] == "VIEW_STATE"}, set(range(0, 11)))
        self.assertEqual({v["fields"]["op"] for v in V3["valid"] if v["type"] == "COMMAND"}, set(range(8, 12)))
        yaws = [v["fields"]["yaw"] for v in V3["valid"] if v["type"] == "AIM"]
        self.assertEqual((min(yaws), max(yaws)), (-127, 127))
        self.assertEqual({v["reason"] for v in V3["invalid"]}, {"short", "type", "version"})
        self.assertIn(("rx", "88"), {(v["dir"], v["hex"][:2]) for v in V3["invalid"]})

    def test_event_ids_match_the_engine(self):
        """The doc's ev table is the frozen event vocabulary's order (dms/events.py EVENT_NAMES), every id listed once."""
        from dms.events import EVENT_NAMES
        doc = (ROOT / "docs/BLE_PROTOCOL.md").read_text()
        table = {}
        for line in doc.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if line.strip().startswith("| ") and len(cells) == 6 and cells[0].isdigit():
                for i in range(0, 6, 2):
                    if cells[i]:
                        self.assertNotIn(int(cells[i]), table)
                        table[int(cells[i])] = cells[i + 1]
        self.assertEqual(table, dict(enumerate(EVENT_NAMES)))

    def test_schema_matches_the_spec_doc(self):
        doc = (ROOT / "docs/BLE_PROTOCOL.md").read_text()
        for name, sch in SCHEMA.items():
            with self.subTest(name):
                row = next(line for line in doc.splitlines() if line.startswith(f"| `0x{sch['type']:02x}` | {name} |"))
                cells = [c.strip() for c in row.strip("|").split("|")]
                self.assertEqual(int(cells[3]), sch["len"])
                spec = [tuple(f.strip().split(" ")) for f in cells[2].strip("`").split(",")]
                self.assertEqual(spec, [tuple(f) for f in sch["fields"]])


class Codec(unittest.TestCase):
    """The firmware's codec (ble_proto.c) on every vector."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_lib()

    def pack(self, type_: int, vals: list[int]) -> bytes:
        arr = (ctypes.c_int64 * 8)(*vals)
        buf = ctypes.create_string_buffer(20)
        n = self.lib.ble_pack(type_, arr, buf)
        return buf.raw[:n]

    def unpack(self, raw: bytes, direction: int):
        t = ctypes.c_int(-99)
        vals = (ctypes.c_int64 * 8)()
        rc = self.lib.ble_unpack(raw, len(raw), direction, ctypes.byref(t), vals)
        return rc, t.value, list(vals)

    def names(self, type_: int) -> list[str]:
        return [self.lib.ble_field_name(type_, i).decode() for i in range(self.lib.ble_field_count(type_))]

    def test_schema(self):
        for name, sch in SCHEMA.items():
            with self.subTest(name):
                t = sch["type"]
                self.assertEqual(self.lib.ble_type_name(t).decode(), name)
                self.assertEqual(self.lib.ble_frame_len(t), sch["len"])
                self.assertEqual(self.lib.ble_frame_dir(t), DIR[sch["dir"]])
                self.assertEqual(self.names(t), [f for f, _ in sch["fields"] if f != "rsv"])
                self.assertIsNone(self.lib.ble_field_name(t, len(self.names(t))))
        for t in (0, 9, 0x0D, 0x7F, 0x80, 0x87, 0x88, 0xFF):   # 0x09 and 0x87 stay unused for ever; 0x88 is gone
            self.assertEqual(self.lib.ble_frame_len(t), 0)
            self.assertEqual(self.lib.ble_frame_dir(t), -1)
            self.assertIsNone(self.lib.ble_type_name(t))
            self.assertEqual(self.lib.ble_field_count(t), 0)
            self.assertEqual(self.pack(t, []), b"")

    def test_valid_both_ways(self):
        for v in VALID:
            with self.subTest(v["desc"]):
                sch = SCHEMA[v["type"]]
                fields = [f for f, _ in sch["fields"] if f != "rsv"]
                raw = self.pack(sch["type"], [v["fields"][f] for f in fields])
                self.assertEqual(raw.hex(), v["hex"])
                rc, t, vals = self.unpack(bytes.fromhex(v["hex"]), DIR[v["dir"]])
                self.assertEqual((rc, t), (E_OK, sch["type"]))
                self.assertEqual(dict(zip(fields, vals)), v["fields"])

    def test_decode_only(self):
        for v in VECTORS["decode_only"]:
            with self.subTest(v["desc"]):
                sch = SCHEMA[v["type"]]
                fields = [f for f, _ in sch["fields"] if f != "rsv"]
                rc, t, vals = self.unpack(bytes.fromhex(v["hex"]), DIR[v["dir"]])
                self.assertEqual((rc, t), (E_OK, sch["type"]))
                self.assertEqual(dict(zip(fields, vals)), v["fields"])

    def test_invalid_rejected_with_the_reason(self):
        for v in INVALID:
            with self.subTest(v["desc"]):
                rc, t, _ = self.unpack(bytes.fromhex(v["hex"]), DIR[v["dir"]])
                self.assertEqual(rc, REASON[v["reason"]])
                self.assertEqual(t, -99)   # untouched
        self.assertEqual(self.lib.ble_unpack(None, 0, 0, ctypes.byref(ctypes.c_int()), (ctypes.c_int64 * 8)()), E_SHORT)

    def test_every_truncation_of_every_vector_is_short(self):
        for v in VALID:
            raw = bytes.fromhex(v["hex"])
            for n in range(SCHEMA[v["type"]].get("min_len", len(raw))):   # past min_len the later fields read as 0
                with self.subTest(v["desc"], n=n):
                    rc, _, _ = self.unpack(raw[:n], DIR[v["dir"]])
                    self.assertEqual(rc, E_SHORT)

    def test_fuzz_never_accepts_garbage(self):
        rng = random.Random(1234)
        known = {s["type"]: s for s in SCHEMA.values()}
        for _ in range(20000):
            n = rng.randrange(0, 26)
            raw = bytes(rng.randrange(256) for _ in range(n))
            if rng.random() < 0.5 and n >= 2:   # bias towards real types / version 1
                raw = bytes([rng.choice(list(known)), 1]) + raw[2:]
            d = rng.randrange(2)
            rc, t, vals = self.unpack(raw, d)
            ref = ref_decode(raw, "rx" if d else "tx")
            if rc == E_OK:
                name, fields = ref
                self.assertEqual(t, raw[0])
                self.assertGreaterEqual(len(raw), known[t].get("min_len", known[t]["len"]))
                # a u64 above 2^63 - 1 comes back as its int64 bit pattern (ble_proto.h): compare modulo 2^64
                self.assertEqual([x % 2 ** 64 for x in vals[:len(fields)]], [x % 2 ** 64 for x in fields.values()])
            else:
                self.assertEqual(rc, REASON[ref])

    def test_pack_truncates_to_the_field_width(self):
        # out-of-range values are the caller's to clamp: the codec writes the low bytes, never more bytes
        raw = self.pack(0x05, [0x12345, 0x1FF])
        self.assertEqual(raw.hex(), "05014523ff")
        raw = self.pack(0x03, [1, 2, 3, 4, 5, 6, -1])
        self.assertEqual(len(raw), 18)
        self.assertEqual(raw[-3:-1], b"\xff\xff")
        self.assertEqual(raw[-1], 0)   # rsv

    def test_uuids(self):
        import uuid
        self.lib.ble_uuid128_le.argtypes = [ctypes.c_uint16, ctypes.c_char_p]
        doc = (ROOT / "docs/BLE_PROTOCOL.md").read_text()
        for short in (0x0001, 0x00F0, 0x0002, 0x0003, 0x0004, 0x0005, 0x0006, 0x00F1, 0x00F2, 0x0007):
            with self.subTest(short=hex(short)):
                text = f"d5a1{short:04x}-7b3e-4c8a-9f21-0c6e5a7d2b10"
                self.assertIn(text, doc)
                buf = ctypes.create_string_buffer(16)
                self.lib.ble_uuid128_le(short, buf)
                self.assertEqual(buf.raw, bytes(reversed(uuid.UUID(text).bytes)))   # NimBLE: little-endian

    def test_info(self):
        for v in VECTORS["info"]["valid"]:
            with self.subTest(v["desc"]):
                f = v["fields"]
                info = Info(f["ver"], f["proto_min"], f["proto_max"], f["fw_major"], f["fw_minor"],
                            (ctypes.c_uint8 * 6)(*bytes.fromhex(f["mac"])), f["peer_bonded"], f["bond_count"], f["flags"])
                buf = ctypes.create_string_buffer(14)
                self.lib.ble_info_pack(ctypes.byref(info), buf)
                self.assertEqual(buf.raw.hex(), v["hex"])
        for v in VECTORS["info"]["valid"] + VECTORS["info"]["decode_only"]:
            with self.subTest(v["desc"]):
                out = Info()
                raw = bytes.fromhex(v["hex"])
                self.assertEqual(self.lib.ble_info_unpack(raw, len(raw), ctypes.byref(out)), E_OK)
                got = {k: getattr(out, k) for k, _ in Info._fields_ if k != "mac"}
                got["mac"] = bytes(out.mac).hex()
                self.assertEqual(got, v["fields"])
        for v in VECTORS["info"]["invalid"]:
            with self.subTest(v["desc"]):
                raw = bytes.fromhex(v["hex"])
                self.assertEqual(self.lib.ble_info_unpack(raw, len(raw), ctypes.byref(Info())), REASON[v["reason"]])


class DocSections(unittest.TestCase):
    """The protocol authority doc has every section the code and the docs cite, and section 3.4 states the VIEW record
    layout the v3 vectors pin."""

    DOC = ROOT / "docs/BLE_PROTOCOL.md"
    CITING = ["tests/*.py", "tools/*.py", "firmware/xiao_esp32s3_sense/main/*.[ch]", "firmware/xiao_esp32s3_sense/main/*.cpp",
              "firmware/host/*.c", "firmware/host/*.sh", "docs/*.md", "README.md", "firmware/xiao_esp32s3_sense/README.md"]

    def headings(self) -> set[str]:
        import re
        return set(re.findall(r"^#{2,3} (\d+(?:\.\d+)?)\.? ", self.DOC.read_text(encoding="utf-8"), re.M))

    def test_every_cited_section_exists(self):
        import re
        have = self.headings()
        cite = re.compile(r"BLE_PROTOCOL(?:\.md)?`? sections? (\d+(?:\.\d+)?(?:(?:,| and|, and) \d+(?:\.\d+)?)*)")
        for pattern in self.CITING:
            for path in sorted(ROOT.glob(pattern)):
                text = re.sub(r"\s*\n\s*(?:#|\*|//|\"\"\")?\s*", " ", path.read_text(encoding="utf-8", errors="replace"))
                for m in cite.finditer(text):
                    for sec in re.findall(r"\d+(?:\.\d+)?", m.group(1)):
                        with self.subTest(file=str(path.relative_to(ROOT)), section=sec):
                            self.assertIn(sec, have)

    def test_section_3_4_states_the_view_record(self):
        import re
        doc = self.DOC.read_text(encoding="utf-8")
        sec = doc[doc.index("### 3.4 "):doc.index("\n## 4.")]
        flat = re.sub(r"\s+", " ", sec)
        self.assertIn("`[kind 0x01][ver 1][frame u8][orient u8][total u16][offset u16][data]`", flat)
        self.assertIn("`orient` is `0x80 | k`", flat)
        for c in V3["view"]["chunks"]:
            with self.subTest(mtu=c["mtu"]):
                self.assertEqual(len(bytes.fromhex(c["records"][0])) - 8, c["data_max"])   # the 8-byte header
                self.assertIn(f"MTU {c['mtu']}: {c['data_max']}", flat)
        self.assertIn("6144", flat)


if __name__ == "__main__":
    unittest.main()
