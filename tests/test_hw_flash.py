"""The Windows flash wrappers (tools/hw/xiao_flash.py, tools/hw/grove_flash.py) without hardware: fake port lists and a
fake esptool / xmodem runner. Checks the port choice by VID:PID and USB serial, every refusal, the dry-run default, the
offsets and the hardware-log rows."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/hw"))
import grove_flash as gf  # noqa: E402
import hwcommon as hw  # noqa: E402
import xiao_flash as xf  # noqa: E402

XIAO = hw.PortInfo("COM5", 0x303A, 0x1001, "68:EE:8F:4F:4D:5C", "USB JTAG/serial debug unit")
GROVE = hw.PortInfo("COM4", 0x1A86, 0x55D3, "5C85060175", "USB-Enhanced-SERIAL CH343")
OTHER = hw.PortInfo("COM1", None, None, None, "Communications Port")
CHIP_OK = ("esptool v5.7\nConnected to ESP32-S3 on COM5:\nChip type:          ESP32-S3 (QFN56) (revision v0.2)\n"
           "MAC:                68:ee:8f:4f:4d:5c\n")


class FakeEsptool:
    def __init__(self, chip=CHIP_OK, pt: bytes | None = None, write_rc=0):
        self.calls, self.chip, self.pt, self.write_rc = [], chip, pt, write_rc

    def __call__(self, args, timeout):
        self.calls.append(args)
        if "chip-id" in args:
            return 0, self.chip
        if "read-flash" in args:
            Path(args[-1]).write_bytes(self.pt if self.pt is not None else b"")
            return 0, "read"
        return self.write_rc, "wrote"


class PortSelection(unittest.TestCase):
    def test_exactly_one_match(self):
        self.assertIs(hw.select_port([OTHER, XIAO, GROVE], 0x303A, 0x1001, "68:EE:8F:4F:4D:5C"), XIAO)
        self.assertIs(hw.select_port([XIAO, GROVE], 0x1A86, 0x55D3, "5c85060175"), GROVE)
        self.assertIs(hw.select_port([XIAO], 0x303A, 0x1001, "68ee8f4f4d5c"), XIAO)   # separators and case ignored

    def test_refusals(self):
        twin = hw.PortInfo("COM9", 0x303A, 0x1001, "68:EE:8F:4F:4D:5C")
        for ports, vid, pid, serial in (([], 0x303A, 0x1001, "68:EE:8F:4F:4D:5C"),
                                        ([XIAO, twin], 0x303A, 0x1001, "68:EE:8F:4F:4D:5C"),            # two boards answer
                                        ([XIAO], 0x303A, 0x1001, "68:EE:8F:4F:4D:5D"),                 # another XIAO
                                        ([GROVE], 0x303A, 0x1001, "5C85060175"),                       # serial of the wrong board
                                        ([XIAO], 0x1A86, 0x55D3, "68:EE:8F:4F:4D:5C"),                 # an ESP image to the Grove
                                        ([XIAO], 0x303A, 0x1001, "")):                                 # VID:PID alone
            with self.subTest(ports=[p.device for p in ports], serial=serial), self.assertRaises(hw.Refused):
                hw.select_port(ports, vid, pid, serial)

    def test_log_row_format(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "HARDWARE_LOG.md"
            row = hw.log_row("COM5", "303A:1001, X", "XIAO", "dry | run", "a.bin 1 B ff", "0x10000", "ESP32-S3", "ok", log)
            self.assertEqual(row.count("|"), 10)
            self.assertIn("dry / run", row)
            text = log.read_text()
            self.assertIn(hw.LOG_HEADER, text)
            self.assertTrue(text.endswith(row))


class XiaoFlash(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="xiao_flash_"))
        self.log = self.tmp / "log.md"
        b = self.tmp / "build"
        (b / "bootloader").mkdir(parents=True)
        (b / "partition_table").mkdir()
        (b / "bootloader/bootloader.bin").write_bytes(b"\xe9" + b"\0" * 20000)
        self.pt = b"\xaa\x50" + b"\x11" * 3070
        (b / "partition_table/partition-table.bin").write_bytes(self.pt)
        (b / "dms_xiao_esp32s3_sense.bin").write_bytes(b"\xe9" + b"\0" * 1000 + xf.MARKER + b"\0" * 1000)
        (b / "flasher_args.json").write_text(json.dumps({
            "flash_settings": {"flash_mode": "dio", "flash_size": "8MB", "flash_freq": "80m"},
            "flash_files": {"0x0": "bootloader/bootloader.bin", "0x10000": "dms_xiao_esp32s3_sense.bin",
                            "0x8000": "partition_table/partition-table.bin"}}))
        self.build = b
        self.restore = self.tmp / "restore"
        self.restore.mkdir()
        with open(self.restore / "xiao_full_8MB_20261205.bin", "wb") as f:
            f.truncate(xf.FULL_FLASH)
        self._restore, xf.RESTORE = xf.RESTORE, self.restore
        self._find = xf.find_backup
        xf.find_backup = lambda restore=None: self._find(self.restore)

    def tearDown(self):
        xf.RESTORE = self._restore
        xf.find_backup = self._find
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_main(self, *args, ports=(XIAO, GROVE), fake=None):
        fake = fake or FakeEsptool(pt=self.pt + b"\xff" * 0x100)
        rc = xf.main(["--build", str(self.build), *args], ports=list(ports), run=fake, log=self.log)
        return rc, fake

    def writes(self, fake):
        return [c for c in fake.calls if "write-flash" in c or "erase-region" in c]

    def test_dry_run_is_the_default(self):
        rc, fake = self.run_main()
        self.assertEqual(rc, 0)
        self.assertEqual(self.writes(fake), [])
        self.assertIn("chip-id", fake.calls[0])
        self.assertIn("dry run: nothing written", self.log.read_text())

    def test_app_only_write(self):
        rc, fake = self.run_main("--go")
        self.assertEqual(rc, 0)
        (w,) = self.writes(fake)
        self.assertEqual(w[w.index("--after") + 1], "no-reset")
        offs = [w[i] for i in range(len(w)) if w[i].startswith("0x") and i > w.index("write-flash") + 6]
        self.assertEqual(offs, ["0x10000"])
        for bad in ("erase-flash", "--force", "--encrypt"):
            self.assertNotIn(bad, w)
        self.assertNotRegex(" ".join(w), r"(?i)efuse|secure")
        self.assertIn("| OK; left in the ROM bootloader", self.log.read_text())

    def test_full_write_keeps_nvs(self):
        rc, fake = self.run_main("--go", "--mode", "full", "--reset")
        self.assertEqual(rc, 0)
        (w,) = self.writes(fake)
        self.assertEqual(w[w.index("--after") + 1], "hard-reset")
        self.assertEqual([a for a in w if a in ("0x0", "0x8000", "0x10000", "0x9000")], ["0x0", "0x8000", "0x10000"])
        self.assertFalse([c for c in fake.calls if "read-flash" in c])   # full mode needs no partition-table match

    def test_erase_nvs_only_on_request(self):
        rc, fake = self.run_main("--go", "--mode", "full", "--erase-nvs")
        self.assertEqual(rc, 0)
        e = [c for c in fake.calls if "erase-region" in c]
        self.assertEqual(len(e), 1)
        self.assertEqual(e[0][-2:], ["0x9000", "0x6000"])

    def test_refusals(self):
        cases = {
            "wrong chip": dict(fake=FakeEsptool(chip="Chip type: ESP32-C3\nMAC: 68:ee:8f:4f:4d:5c\n")),
            "wrong mac": dict(fake=FakeEsptool(chip=CHIP_OK.replace("4d:5c", "4d:5d"))),
            "no board": dict(ports=(GROVE,)),
            "partition table differs": dict(fake=FakeEsptool(pt=b"\x00" * 3072)),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                rc, fake = self.run_main("--go", **kw)
                self.assertEqual(rc, 2)
                self.assertEqual(self.writes(fake), [])
        self.assertEqual(self.log.read_text().count("REFUSED"), len(cases))

    def test_refuses_without_backup_or_with_a_buzzer_build(self):
        (self.restore / "xiao_full_8MB_20261205.bin").unlink()
        rc, fake = self.run_main("--go")
        self.assertEqual((rc, self.writes(fake)), (2, []))
        with open(self.restore / "xiao_full_8MB_x.bin", "wb") as f:
            f.truncate(4 * 1024 * 1024)   # not a full backup
        rc, fake = self.run_main("--go")
        self.assertEqual((rc, self.writes(fake)), (2, []))
        with open(self.restore / "xiao_full_8MB_y.bin", "wb") as f:
            f.truncate(xf.FULL_FLASH)
        (self.build / "dms_xiao_esp32s3_sense.bin").write_bytes(b"\xe9" + b"\0" * 2000)   # no DEV-SILENT marker
        rc, fake = self.run_main("--go")
        self.assertEqual((rc, self.writes(fake)), (2, []))
        rc, fake = self.run_main("--go", "--allow-buzzer")
        self.assertEqual(rc, 0)

    def test_layout_checks(self):
        parts = xf.partitions()
        self.assertEqual(parts["factory"], (0x10000, 0x180000))
        self.assertEqual(parts["storage"], (0x690000, 0x170000))
        self.assertEqual(parts["nvs"], (0x9000, 0x6000))
        big = self.tmp / "big.bin"
        with open(big, "wb") as f:
            f.truncate(0x180001)
        with self.assertRaises(hw.Refused):
            xf.check_layout([(0x10000, big)], parts)
        pt = self.tmp / "pt.bin"
        pt.write_bytes(b"\0" * 0x1001)
        with self.assertRaises(hw.Refused):                          # would reach NVS
            xf.check_layout([(0x8000, pt)], parts)

    def test_forbidden_options_assert(self):
        with self.assertRaises(AssertionError):
            xf.write_command("COM5", 921600, [(0x10000, Path("burn_efuse.bin.x"))], {"flash_mode": "dio", "flash_freq": "80m",
                                                                                     "flash_size": "8MB"}, False, False)


class GroveFlash(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="grove_flash_"))
        self.log = self.tmp / "log.md"
        self.img = self.tmp / "output.img"
        self.img.write_bytes(b"\x5a" * 401408)
        plan = {}
        for i, role in enumerate(gf.ROLES):
            f = self.tmp / f"{role}.tflite"
            f.write_bytes(bytes([i + 1]) * (1000 + i))
            plan[role] = {"file": str(f), "bytes": f.stat().st_size, "sha256": hw.sha256(f), "flash_off": 0x200000 + 0x100000 * i,
                          "flash_slot": 0x100000}
        self.plan = self.tmp / "flash_plan.json"
        self.plan.write_text(json.dumps(plan))
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fake(self, cmd, timeout=0):
        self.calls.append(cmd)
        return 0, "xmodem_send bin file result =  True\n"

    def run_main(self, *args, ports=(XIAO, GROVE), probe=lambda dev: ""):
        return gf.main(["--image", str(self.img), "--plan", str(self.plan), *args], ports=list(ports), run=self.fake, log=self.log,
                       xiao_probe=probe)

    def test_xiao_must_be_parked(self):
        app = lambda dev: '{"status":{"state":1}}\n'   # noqa: E731  the XIAO application answers its console
        self.assertEqual(self.run_main("--go", probe=app), 2)
        self.assertEqual(self.calls, [])
        self.assertIn("XIAO application is running", self.log.read_text())
        self.assertEqual(self.run_main("--go", ports=(GROVE,)), 2)                    # XIAO not on USB: refused
        self.assertEqual(self.calls, [])
        self.assertEqual(self.run_main("--go", "--no-xiao", ports=(GROVE,)), 0)       # stated unstacked
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.run_main("--go"), 0)                                    # parked: silent
        self.assertEqual(len(self.calls), 2)

    def test_dry_run_does_not_probe_the_xiao(self):
        def boom(dev):
            raise AssertionError("probed on a dry run")
        self.assertEqual(self.run_main(probe=boom), 0)

    def test_dry_run_default_and_command(self):
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.run_main("--go"), 0)
        (cmd,) = self.calls
        self.assertIn("--port=COM4", cmd)
        self.assertIn("--baudrate=921600", cmd)
        # the image is sent from a private, hash-checked copy (same name, in the tool's temp dir), never the source path
        files = [c[len("--file="):] for c in cmd if c.startswith("--file=")]
        self.assertEqual(len(files), 1)
        self.assertEqual(os.path.basename(files[0]), os.path.basename(str(self.img)))
        self.assertNotEqual(os.path.dirname(files[0]), os.path.dirname(str(self.img)))
        self.assertIn("dashpal_we2_", files[0])
        models = [c for c in cmd if c.startswith("--model=")]
        self.assertEqual([m.split()[1:] for m in models], [["0x200000", "0x00000"], ["0x300000", "0x00000"], ["0x400000", "0x00000"],
                                                           ["0x500000", "0x00000"]])
        self.assertTrue(cmd[1].endswith("xmodem_launch.py"))
        self.assertTrue(cmd[2].endswith("xmodem_send.py"))

    def test_modes(self):
        self.run_main("--go", "--mode", "image")
        self.run_main("--go", "--mode", "models")
        img_only, models_only = self.calls
        self.assertFalse([c for c in img_only if c.startswith("--model=")])
        self.assertFalse([c for c in models_only if c.startswith("--file=")])
        self.assertEqual(len([c for c in models_only if c.startswith("--model=")]), 4)

    def test_refusals(self):
        self.assertEqual(self.run_main("--go", ports=(XIAO,)), 2)                     # no Grove
        big = self.tmp / "big.img"
        with open(big, "wb") as f:
            f.truncate(gf.IMAGE_MAX + 1)
        self.assertEqual(gf.main(["--image", str(big), "--plan", str(self.plan), "--go"], ports=[GROVE], run=self.fake, log=self.log), 2)
        plan = json.loads(self.plan.read_text())
        Path(plan["landmarks"]["file"]).write_bytes(b"\x99" * plan["landmarks"]["bytes"])   # same size, other content
        self.assertEqual(self.run_main("--go"), 2)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.log.read_text().count("REFUSED"), 3)

    def test_overlap_and_alignment(self):
        plan = json.loads(self.plan.read_text())
        plan["gaze_a"]["flash_off"] = 0x380000   # into the landmarks slot (0x300000 + 0x100000)
        with self.assertRaises(hw.Refused):
            gf.check_plan(plan)
        plan = json.loads(self.plan.read_text())
        plan["detector"]["flash_off"] = 0x100000   # inside the firmware image area
        with self.assertRaises(hw.Refused):
            gf.check_plan(plan)

    def test_result_line(self):
        self.assertTrue(gf.xmodem_ok("...\nxmodem_send bin file result =  True\n"))
        self.assertFalse(gf.xmodem_ok("xmodem_send bin file result =  False"))

    def cand_plan(self, offs=(0x600000, 0x650000)):
        plan = {"_meta": {"base": 0x600000}}
        for i, off in enumerate(offs):
            f = self.tmp / f"c{i}.tflite"
            f.write_bytes(bytes([0x30 + i]) * 5000)
            plan[f"R192_int8_{'ab'[i]}"] = {"file": str(f), "bytes": 5000, "sha256": hw.sha256(f), "flash_off": off,
                                            "flash_slot": 0x10000}
        p = self.tmp / "flash_plan_l2.json"
        p.write_text(json.dumps(plan))
        return p, plan

    def test_candidate_plan(self):
        p, plan = self.cand_plan()
        self.assertEqual([o for o, _f, _r in gf.check_plan(plan)], [0x600000, 0x650000])
        self.assertEqual([r for _o, _f, r in gf.check_plan(plan, only=["R192_int8_b"])], ["R192_int8_b"])
        with self.assertRaises(hw.Refused):
            gf.check_plan(plan, only=["P192"])
        for bad in ((0x500000, 0x650000), (0x600000, 0xFF8000)):   # into gaze B's slot; past the 16 MiB flash
            _p, plan = self.cand_plan(bad)
            with self.assertRaises(hw.Refused):
                gf.check_plan(plan)
        p, _plan = self.cand_plan()
        self.assertEqual(gf.main(["--plan", str(p), "--mode", "all", "--image", str(self.img), "--go"], ports=[GROVE],
                                 run=self.fake, log=self.log), 2)
        self.assertEqual(gf.main(["--plan", str(p), "--mode", "models", "--only", "R192_int8_a", "--go"], ports=[XIAO, GROVE],
                                 run=self.fake, log=self.log, xiao_probe=lambda dev: ""), 0)
        (cmd,) = self.calls
        self.assertEqual([c.split()[1] for c in cmd if c.startswith("--model=")], ["0x600000"])
        self.assertFalse([c for c in cmd if c.startswith("--file=")])

    def test_real_candidate_plan(self):
        plan = ROOT / "build_l2/flash_plan_l2.json"
        if not plan.is_file():
            self.skipTest("no candidate plan")
        rows = gf.check_plan(json.loads(plan.read_text()))
        self.assertGreaterEqual(min(o for o, _f, _r in rows), 0x600000)

    def test_real_plan_matches_the_models(self):
        plan = ROOT / "firmware/we2/build/flash_plan.json"
        if not plan.is_file():
            self.skipTest("no flash plan")
        rows = gf.check_plan(json.loads(plan.read_text()))
        self.assertEqual([hex(o) for o, _f, _r in rows], ["0x200000", "0x280000", "0x400000", "0x500000"])
        img = ROOT / "firmware/we2/build/output.img"
        if img.is_file():
            gf.check_image(img)


if __name__ == "__main__":
    unittest.main()
