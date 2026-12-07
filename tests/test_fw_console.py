"""The dashcam's USB file / settings console - what replaced the microSD card - end to end on the
host: the firmware's own console_fs.c / config_edit.c / fs_proto.c / app_settings.c (built into
``firmware/host/build/console_host`` against a temporary directory standing in for the flash file
system) driven by the PC tool ``tools/dms_device.py``, with fake per-frame lines interleaved the way
the board's USB port interleaves them."""

from __future__ import annotations

import base64
import ctypes
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware"
MAIN = FW / "xiao_esp32s3_sense/main"
BUILD = FW / "host/build"
sys.path.insert(0, str(ROOT / "tools"))

import dms_device  # noqa: E402


def _cjson_dir() -> Path | None:
    for base in (os.environ.get("IDF_PATH"), str(Path.home() / "esp/esp-idf")):
        if base and (Path(base) / "components/json/cJSON/cJSON.c").is_file():
            return Path(base) / "components/json/cJSON"
    return None


def _cc() -> str:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise unittest.SkipTest("no C compiler")
    return cc


def build_console_host() -> Path:
    cjson = _cjson_dir()
    if cjson is None:
        raise unittest.SkipTest("cJSON (ESP-IDF components/json) not found: set IDF_PATH")
    exe = BUILD / "console_host"
    sources = [FW / "host/console_host.c", MAIN / "console_fs.c", MAIN / "config_edit.c", MAIN / "fs_proto.c", MAIN / "app_settings.c",
               MAIN / "buzzer_pattern.c", FW / "components/dms_core/src/dms_config_gen.c", cjson / "cJSON.c"]
    deps = sources + [MAIN / h for h in ("console_fs.h", "config_edit.h", "fs_proto.h", "app_settings.h", "storage.h", "app_config.h",
                                         "buzzer_pattern.h", "alerts.h")]
    if exe.is_file() and exe.stat().st_mtime >= max(d.stat().st_mtime for d in deps):
        return exe
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run([_cc(), "-O2", "-std=c99", "-D_DEFAULT_SOURCE", "-Wall", "-Wextra", "-Werror", f"-I{FW / 'host/shim'}", f"-I{MAIN}",
                    f"-I{FW / 'components/dms_core/include'}", f"-I{cjson}", *map(str, sources), "-lm", "-o", str(exe)], check=True)
    return exe


def build_proto_lib() -> ctypes.CDLL:
    lib = BUILD / "libfw_console_pure.so"
    srcs = [MAIN / "fs_proto.c", MAIN / "retention.c"]
    deps = srcs + [MAIN / "fs_proto.h", MAIN / "retention.h"]
    if not lib.is_file() or lib.stat().st_mtime < max(d.stat().st_mtime for d in deps):
        BUILD.mkdir(parents=True, exist_ok=True)
        subprocess.run([_cc(), "-O2", "-std=c99", "-D_DEFAULT_SOURCE", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", *map(str, srcs),
                        "-o", str(lib)], check=True)
    so = ctypes.CDLL(str(lib))
    so.retention_delete_oldest.restype = ctypes.c_int
    so.retention_delete_oldest.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    so.fsp_crc32.restype = ctypes.c_uint32
    so.fsp_crc32.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
    so.fsp_b64_encode.restype = ctypes.c_size_t
    so.fsp_b64_encode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    so.fsp_b64_decode.restype = ctypes.c_int
    so.fsp_b64_decode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    so.fsp_path_ok.restype = ctypes.c_int
    so.fsp_path_ok.argtypes = [ctypes.c_char_p]
    return so


class FramingTest(unittest.TestCase):
    """fs_proto.c against Python's zlib / base64 (what tools/dms_device.py uses)."""

    @classmethod
    def setUpClass(cls):
        cls.so = build_proto_lib()

    def test_crc32_and_base64_match_python(self):
        rng = random.Random(7)
        for n in [0, 1, 2, 3, 4, 5, 767, 768, 3071, 3072, 4099]:
            data = bytes(rng.randrange(256) for _ in range(n))
            self.assertEqual(self.so.fsp_crc32(0, data, n), zlib.crc32(data))
            # chunked CRC = one-shot CRC
            half = n // 2
            self.assertEqual(self.so.fsp_crc32(self.so.fsp_crc32(0, data[:half], half), data[half:], n - half), zlib.crc32(data))
            out = ctypes.create_string_buffer(4 * ((n + 2) // 3) + 1)
            m = self.so.fsp_b64_encode(data, n, out)
            self.assertEqual(out.value, base64.b64encode(data))
            self.assertEqual(m, len(base64.b64encode(data)))
            dec = ctypes.create_string_buffer(n + 1)
            self.assertEqual(self.so.fsp_b64_decode(out.value, m, dec, n), n)
            self.assertEqual(dec.raw[:n], data)

    def test_base64_decode_rejects_garbage(self):
        buf = ctypes.create_string_buffer(64)
        for bad in [b"abc", b"ab=c", b"a===", b"ab!d", b"ab==abcd", b"a=bc"]:
            self.assertEqual(self.so.fsp_b64_decode(bad, len(bad), buf, 64), -1, bad)
        self.assertEqual(self.so.fsp_b64_decode(b"aGVsbG8=", 8, buf, 4), -1)   # larger than the buffer

    def test_path_check(self):
        for ok in [b"", b"/", b"config.json", b"dms/trip_0003/clip_0001_LONG_GLANCE.mjpg", b"/dms/trip_0003/events.jsonl"]:
            self.assertEqual(self.so.fsp_path_ok(ok), 1, ok)
        for bad in [b"../etc", b"dms/../x", b"dms//x", b"dms/", b"./x", b"a b", b"a\"b", b"x" * 97, b"dms/\x01"]:
            self.assertEqual(self.so.fsp_path_ok(bad), 0, bad)


class RetentionTest(unittest.TestCase):
    """retention.c: the order in which the flash file system frees space."""

    @classmethod
    def setUpClass(cls):
        cls.so = build_proto_lib()

    def test_oldest_optional_data_goes_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layout = ["config.json"]
            for trip in (3, 12, 13):   # 13 = the current trip
                layout += [f"dms/trip_{trip:04d}/{f}" for f in ("events.jsonl", "summary.json", "trip.json", "features.csv", "features.csv.1",
                                                                  "clip_0001_LONG_GLANCE.mjpg", "clip_0001_LONG_GLANCE.json",
                                                                  "clip_0002_SLEEP.mjpg", "clip_0002_SLEEP.json")]
            layout.append("dms/trip_0013/clip_0000_RECORDING.mjpg")   # still being recorded: no sidecar yet
            for rel in layout:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(b"x")
            what = ctypes.create_string_buffer(80)
            order = []
            while self.so.retention_delete_oldest(str(root).encode(), 13, what, 80):
                order.append(what.value.decode())
            self.assertEqual(order, [
                "trip_0003/features.csv", "trip_0003/features.csv.1", "trip_0012/features.csv", "trip_0012/features.csv.1",
                "trip_0003/clip_0001_LONG_GLANCE.*", "trip_0003/clip_0002_SLEEP.*", "trip_0012/clip_0001_LONG_GLANCE.*",
                "trip_0012/clip_0002_SLEEP.*", "trip_0003", "trip_0012",
                "trip_0013/clip_0001_LONG_GLANCE.*", "trip_0013/clip_0002_SLEEP.*"])
            left = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
            self.assertEqual(left, ["config.json", "dms/trip_0013/clip_0000_RECORDING.mjpg",
                                    "dms/trip_0013/events.jsonl",
                                    "dms/trip_0013/features.csv", "dms/trip_0013/features.csv.1", "dms/trip_0013/summary.json",
                                    "dms/trip_0013/trip.json"])


class ConsoleTest(unittest.TestCase):
    """tools/dms_device.py <-> the firmware's console code over a pipe."""

    @classmethod
    def setUpClass(cls):
        cls.exe = build_console_host()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="dms_console_"))
        self.root = self.tmp / "data"
        (self.root / "dms").mkdir(parents=True)
        self.dev = dms_device.Device(dms_device.PipeTransport([str(self.exe), str(self.root), "--noise"]), timeout=10)

    def tearDown(self):
        self.dev.t.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self) -> dict:
        return self.dev.request("__load", "load")

    def test_set_unset_roundtrip_through_the_firmware_loader(self):
        self.assertEqual(self.dev.set("driver_side", "RHD")["set"], "vehicle.driver_side")
        self.dev.set("distraction.buffer_highway_s", "3.2")
        self.dev.set("device.clip_fps", "2")
        self.dev.set("device.serial_frames", "false")
        self.dev.set("shadow_mode", "true")
        self.assertEqual(self.dev.config(), {"vehicle": {"driver_side": "RHD"}, "distraction": {"buffer_highway_s": 3.2},
                                             "device": {"clip_fps": 2, "serial_frames": False}, "alerts": {"shadow_mode": True}})
        r = self.load()
        self.assertEqual((r["load"], r["rejected"], r["invalid"]), (5, 0, False))
        self.assertEqual(r["ignored"], 4)   # firmware 4.0: only shadow_mode acts (the engine runs its defaults; no clips, no serial frames)
        self.assertEqual((r["driver_side"], r["buffer_highway_s"], r["clip_fps"], r["serial_frames"]), (1, 3.2, 2, 0))
        self.assertEqual(self.dev.unset("driver_side")["removed"], 1)
        self.assertNotIn("vehicle", self.dev.config())            # the emptied section is pruned
        self.assertEqual(self.load()["driver_side"], 0)
        self.dev.defaults()
        self.assertEqual(self.dev.config(), {})
        self.assertEqual(self.load()["load"], -1)                 # no file: all defaults

    def test_every_spelling_of_a_key_is_replaced(self):
        raw = json.dumps({"driver_side": "LHD", "vehicle": {"driver_side": "LHD", "sensitivity": "high"},
                          "vehicle.driver_side": "LHD"}).encode()
        self.dev.put("config.json", raw)
        self.dev.set("driver_side", "RHD")
        self.assertEqual(self.dev.config(), {"vehicle": {"sensitivity": "high", "driver_side": "RHD"}})
        self.assertEqual(self.load()["driver_side"], 1)

    def test_bad_settings_are_refused_and_leave_the_file_alone(self):
        self.dev.set("sensitivity", "high")
        before = (self.root / "config.json").read_bytes()
        for key, value in [("sensitivity", "loud"), ("no_such.key", "1"), ("device.bogus", "1"), ("distraction", '{"a":1}'),
                           ("drowsiness.microsleep_s", "10")]:
            with self.assertRaises(dms_device.DeviceError, msg=key):
                self.dev.set(key, value)
        self.assertEqual((self.root / "config.json").read_bytes(), before)

    def test_removed_hardware_settings_are_rejected_and_old_files_still_load(self):
        removed = {"gps_baud": 9600, "ir_mode": "auto", "ir_on_below": 45,
                   "ir_off_above": 80, "sleep_after_s": 300, "speed_override_kmh": 0}
        for key, value in removed.items():
            with self.subTest(key=key):
                self.assertTrue(dms_device.check_config({"device": {key: value}}))
                with self.assertRaises(dms_device.DeviceError):
                    self.dev.set("device." + key, json.dumps(value))
        # A normal update preserves flash. Stale addon settings are ignored, while
        # unrelated camera and driver settings continue to load from that same file.
        data = {"driver_side": "RHD", "device": {**removed, "clip_fps": 2}}
        self.dev.put("config.json", json.dumps(data).encode())
        loaded = self.load()
        self.assertEqual((loaded["load"], loaded["rejected"], loaded["invalid"]), (2, len(removed), False))
        self.assertEqual((loaded["driver_side"], loaded["clip_fps"]), (1, 2))

    def test_buzzer_pin_settings(self):
        r = self.load()
        self.assertEqual((r["buzzer_gpio"], r["buzzer_active_low"]), (1, 0))       # D0, KY-012 active high
        for pin in (-1, 1):                                                         # D0, or none
            with self.subTest(pin=pin):
                self.assertEqual(self.dev.set("device.buzzer_gpio", str(pin))["set"], "device.buzzer_gpio")
                self.assertEqual(self.load()["buzzer_gpio"], pin)
        # the button (D1 = GPIO2), the status LED (D2 = GPIO3), the WE2 link (D6 / D7 = GPIO43 / 44), its RESETN (D3 = GPIO4),
        # I2C (GPIO5 / 6), SPI (GPIO7-9), USB, the on-board LED, BOOT, PSRAM pins and non-integers
        for bad in ("0", "2", "3", "4", "5", "6", "7", "8", "9", "10", "13", "19", "20", "21", "41", "42", "43", "44", "35", "2.5", "100", "-2",
                    '"D1"'):
            with self.subTest(bad=bad), self.assertRaises(dms_device.DeviceError):
                self.dev.set("device.buzzer_gpio", bad)
        self.dev.set("device.buzzer_active_low", "true")
        self.assertEqual(self.load()["buzzer_active_low"], 1)
        self.assertEqual(dms_device.check_config({"device": {"buzzer_gpio": 1, "buzzer_active_low": False}}), [])

    def test_buzzer_type_setting(self):
        """device.buzzer_type: 0 / "active", 1 / "passive"; the default is passive."""
        self.assertEqual(self.load()["buzzer_type"], 1)
        for value, expected in (("active", 0), ("passive", 1), ("0", 0), ("1", 1), ("false", 0), ("true", 1)):
            with self.subTest(value=value):
                self.assertEqual(self.dev.set("device.buzzer_type", value)["set"], "device.buzzer_type")
                self.assertEqual(self.load()["buzzer_type"], expected)
        for bad in ("2", "-1", "0.5", "piezo", '"Passive"'):
            with self.subTest(bad=bad), self.assertRaises(dms_device.DeviceError):
                self.dev.set("device.buzzer_type", bad)
        self.assertEqual(dms_device.check_config({"device": {"buzzer_type": 1}}), [])

    def test_overheat_settings_are_checked(self):
        """device.overheat_c 50-110 C, overheat_clear_c 45-105 C, and the resume level at least 5 C under the pause level:
        a narrower gap would pause and resume the vision board every second, and absurd values would switch it off."""
        r = self.load()
        self.assertEqual((r["overheat_c"], r["overheat_clear_c"]), (80, 70))
        for key, bad in (("device.overheat_c", "300"), ("device.overheat_c", "20"), ("device.overheat_clear_c", "-5"), ("device.overheat_c", '"hot"')):
            with self.subTest(key=key, bad=bad), self.assertRaises(dms_device.DeviceError):
                self.dev.set(key, bad)
        self.dev.put("config.json", json.dumps({"device": {"overheat_c": 75, "overheat_clear_c": 75}}).encode())
        r = self.load()
        self.assertEqual((r["overheat_c"], r["overheat_clear_c"], r["rejected"]), (80, 70, 1))
        self.dev.put("config.json", json.dumps({"device": {"overheat_c": 90, "overheat_clear_c": 82}}).encode())
        r = self.load()
        self.assertEqual((r["overheat_c"], r["overheat_clear_c"], r["rejected"]), (90, 82, 0))

    def test_bluetooth_settings(self):
        """device.ble (1 on, 0 off) and device.ble_ack_ms (750; 300-1500), as the firmware loader and the PC tool see them."""
        r = self.load()
        self.assertEqual((r["ble"], r["ble_ack_ms"]), (1, 750))
        for value, expected in (("0", 0), ("false", 0), ("1", 1), ("true", 1)):
            with self.subTest(value=value):
                self.assertEqual(self.dev.set("device.ble", value)["set"], "device.ble")
                self.assertEqual(self.load()["ble"], expected)
        for ms in ("300", "1500", "1000"):
            self.dev.set("device.ble_ack_ms", ms)
            self.assertEqual(self.load()["ble_ack_ms"], int(ms))
        for key, bad in (("device.ble", "2"), ("device.ble", "-1"), ("device.ble", '"on"'), ("device.ble_ack_ms", "299"),
                         ("device.ble_ack_ms", "1501"), ("device.ble_ack_ms", "750.5"), ("device.ble_ack_ms", "0")):
            with self.subTest(key=key, bad=bad), self.assertRaises(dms_device.DeviceError):
                self.dev.set(key, bad)
        self.assertEqual(dms_device.check_config({"device": {"ble": 0, "ble_ack_ms": 900}}), [])

    def test_bluetooth_idle_drop_setting(self):
        """device.ble_idle_drop_s: 600 by default; 0 (never) or 60 s .. 1 day; it acts (not counted as ignored)"""
        self.assertEqual(self.load()["ble_idle_drop_s"], 600)
        for v in ("0", "60", "86400", "1200"):
            with self.subTest(value=v):
                self.dev.set("device.ble_idle_drop_s", v)
                r = self.load()
                self.assertEqual((r["ble_idle_drop_s"], r["ignored"]), (int(v), 0))
        for bad in ("59", "1", "-1", "86401", "600.5", '"600"'):
            with self.subTest(bad=bad), self.assertRaises(dms_device.DeviceError):
                self.dev.set("device.ble_idle_drop_s", bad)
        self.assertEqual(dms_device.check_config({"device": {"ble_idle_drop_s": 0}}), [])

    def test_upload_and_download_are_byte_exact(self):
        rng = random.Random(3)
        for n in [0, 1, 3071, 3072, 3073, 10000, dms_device.PUT_MAX]:
            data = bytes(rng.randrange(256) for _ in range(n))
            self.assertEqual(self.dev.put(f"dms/blob_{n}.bin", data)["bytes"], n)
            self.assertEqual((self.root / f"dms/blob_{n}.bin").read_bytes(), data)
            self.assertEqual(self.dev.get(f"dms/blob_{n}.bin"), data)
        with self.assertRaises(dms_device.DeviceError):
            self.dev.put("dms/too_big.bin", b"x" * (dms_device.PUT_MAX + 1))
        with self.assertRaises(dms_device.DeviceError):
            self.dev.get("dms/missing.bin")
        # a corrupted upload is refused by the CRC and never lands
        self.dev.request("put dms/c.bin 3 00000000", "put")
        self.dev.request(f"pd 0 {base64.b64encode(b'abc').decode()}", "pd")
        with self.assertRaises(dms_device.DeviceError):
            self.dev.request("pend", "put")
        self.assertFalse((self.root / "dms/c.bin").exists())

    def test_pull_mirrors_the_tree_and_rm_protects_the_current_trip(self):
        rng = random.Random(5)
        files = {"config.json": b'{"driver_side":"RHD"}', "dms/trip_0007/clip_0002_SLEEP.mjpg": bytes(rng.randrange(256) for _ in range(16400)),
                 "dms/trip_0008/events.jsonl": b'{"type":"LONG_GLANCE"}\n' * 50,
                 "dms/trip_0008/clip_0001_LONG_GLANCE.mjpg": bytes(rng.randrange(256) for _ in range(70000)),
                 "dms/trip_0009/features.csv": b"t,face\n1.0,1\n"}
        for rel, data in files.items():
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_bytes(data)
        dest = self.tmp / "download"
        self.assertEqual(dms_device.cmd_pull(self.dev, [], dest), 0)
        for rel, data in files.items():
            self.assertEqual((dest / rel).read_bytes(), data, rel)
        listing = self.dev.ls("dms")
        self.assertEqual(sorted(e["name"] for e in listing["entries"]), ["trip_0007", "trip_0008", "trip_0009"])
        self.assertIn("total", listing)
        with self.assertRaises(dms_device.DeviceError):
            self.dev.rm("dms/trip_0009")                 # the console_host's "current trip"
        with self.assertRaises(dms_device.DeviceError):
            self.dev.rm("dms/trip_0009/features.csv")
        with self.assertRaises(dms_device.DeviceError):
            self.dev.rm("dms")
        with self.assertRaises(dms_device.DeviceError):
            self.dev.put("dms/trip_0009/features.csv", b"t\n")   # would detach the live log
        self.dev.rm("dms/trip_0008")
        self.assertFalse((self.root / "dms/trip_0008").exists())
        for bad in ["../x", "dms/../../x", "/etc/passwd/.."]:
            with self.assertRaises(dms_device.DeviceError):
                self.dev.get(bad)

    def test_example_config_is_accepted_everywhere(self):
        example = FW / "xiao_esp32s3_sense/config.example.json"
        data = json.loads(example.read_text())
        self.assertEqual(dms_device.check_config(data), [])
        self.dev.put("config.json", example.read_bytes())
        r = self.load()
        self.assertGreater(r["load"], 10)
        self.assertEqual((r["rejected"], r["invalid"]), (0, False))
        self.assertEqual(dms_device.check_config({"device": {"nope": 1}, "distraction": {"nope": 1}})[:1], ["unknown device key: device.nope"])
        self.assertEqual(len(dms_device.check_config({"device": {"nope": 1}, "distraction": {"nope": 1}})), 2)

    def test_command_line(self):
        sim = f"{self.exe} {self.root}"
        self.assertEqual(dms_device.main(["--host-sim", sim, "set", "driver_side", "RHD"]), 0)
        cfg = self.tmp / "cfg.json"
        self.assertEqual(dms_device.main(["--host-sim", sim, "pull-config", str(cfg)]), 0)
        self.assertEqual(json.loads(cfg.read_text()), {"vehicle": {"driver_side": "RHD"}})
        self.assertEqual(dms_device.main(["--host-sim", sim, "push-config", str(FW / "xiao_esp32s3_sense/config.example.json")]), 0)
        self.assertEqual(dms_device.main(["--host-sim", sim, "unset", "no_such_key"]), 0)
        self.assertEqual(dms_device.main(["--host-sim", sim, "set", "sensitivity", "loud"]), 1)


if __name__ == "__main__":
    unittest.main()
