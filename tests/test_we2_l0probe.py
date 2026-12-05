"""WE2 L0 probe (firmware/we2/app/dashpal_vision/dpv_l0_probe.c) and the WE2 flash plan, without hardware.

- the probe's pure parts (median/min/max, the SRAM2 Y-plane check) built for the host and called through ctypes;
- tools/hw/l0_parse.py on a synthetic console log, and its problem list;
- the default build preprocesses to no probe code; the DPV_L0_PROBE=1 build has every part; build.sh tags its products;
- the probe never writes or erases flash; no app source ever drives PA0 (the net shared with the XIAO buzzer pin);
- the image and the four model slots do not overlap, the image is under 1 MiB (when the build products are present)."""
from __future__ import annotations

import ctypes
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware/we2/app/dashpal_vision"
BUILD = ROOT / "firmware/we2/build"
sys.path.insert(0, str(ROOT / "tools/hw"))
import l0_parse  # noqa: E402

LOG = """\
dashpal_vision 4.0.0
l0 begin fw=4.0.0 n=20 frames=60
detector: arena used 700000 B, 3 ops (1 ethos-u, 0 DP_PRELU)
l0 model=detector src=flash n=20 med_us=4100 min_us=4000 max_us=4900 fail=0
l0 model=landmarks src=flash n=20 med_us=21000 min_us=20500 max_us=23000 fail=0
l0 model=gaze_a src=flash n=20 med_us=3000 min_us=2900 max_us=3300 fail=0
l0 model=gaze_b src=flash n=20 med_us=3500 min_us=3400 max_us=3900 fail=0
l0 model=detector src=sram addr=0x36000000 bytes=194512 n=20 med_us=2050 min_us=2000 max_us=2300 fail=0
l0 model=detector src=flash reload rc=0
l0 cam cfg=table vts=0x03d8 expo_max=0x03d8 n=60 med_us=33340 min_us=33300 max_us=33400 timeouts=0
l0 cam cfg=vts_03d8 vts=0x03d8 expo_max=0x03d8 n=60 med_us=33340 min_us=33300 max_us=33400 timeouts=0
l0 cam cfg=vts_01f8_aeccap vts=0x01f8 expo_max=0x01f4 n=60 med_us=17080 min_us=17000 max_us=17200 timeouts=0
l0 cam restore ok=1 vts=0x03d8
l0 wdma3 addr=0x36000000 y_bytes=307200 written=306000 tail_changed=0 ymin=3 ymax=250 ymean=110 bins=14 plausible=1
l0 end
"""


def cc() -> str | None:
    return shutil.which("cc") or shutil.which("gcc")


class ProbeMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not cc():
            raise unittest.SkipTest("no C compiler")
        cls.tmp = Path(tempfile.mkdtemp(prefix="l0probe_"))
        so = cls.tmp / "libl0.so"
        subprocess.run([cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-DDPV_L0_HOST",
                        "-o", str(so), str(APP / "dpv_l0_probe.c")], check=True)
        cls.lib = ctypes.CDLL(str(so))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    class Stats(ctypes.Structure):
        _fields_ = [("n", ctypes.c_uint32), ("med", ctypes.c_uint32), ("min", ctypes.c_uint32), ("max", ctypes.c_uint32)]

    class YCheck(ctypes.Structure):
        _fields_ = [("written", ctypes.c_uint32), ("tail_changed", ctypes.c_uint32), ("ymin", ctypes.c_uint32),
                    ("ymax", ctypes.c_uint32), ("ymean", ctypes.c_uint32), ("bins", ctypes.c_uint32), ("plausible", ctypes.c_int)]

    def stats(self, vals):
        arr = (ctypes.c_uint32 * max(1, len(vals)))(*vals)
        st = self.Stats()
        self.lib.dpv_l0_stats(arr, len(vals), ctypes.byref(st))
        return st.n, st.med, st.min, st.max, list(arr)

    def test_stats(self):
        self.assertEqual(self.stats([5, 1, 9])[:4], (3, 5, 1, 9))
        self.assertEqual(self.stats([4, 1, 3, 10])[:4], (4, 3, 1, 10))   # even n: mean of the middle two (3+4)/2 = 3
        self.assertEqual(self.stats([7])[:4], (1, 7, 7, 7))
        self.assertEqual(self.stats([])[:4], (0, 0, 0, 0))
        n, med, mn, mx, left = self.stats([3, 2, 1])
        self.assertEqual(left, [3, 2, 1])                                  # input untouched
        n, med, *_ = self.stats(list(range(100, 0, -1)))
        self.assertEqual(n, 64)                                             # capped at 64 values
        import random
        rnd = random.Random(1)
        for _ in range(50):
            v = [rnd.randrange(0, 1 << 31) for _ in range(rnd.randrange(1, 65))]
            s = sorted(v)
            want = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) // 2
            self.assertEqual(self.stats(v)[:4], (len(v), want, s[0], s[-1]))

    def ycheck(self, buf: bytes, y: int, fill=0xA5):
        b = (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf)
        r = self.YCheck()
        self.lib.dpv_l0_ycheck(b, y, len(buf), fill, ctypes.byref(r))
        return r

    def test_ycheck(self):
        y, total = 640 * 480, 0x60000
        img = bytes((x * 7 + (x // 640) * 3) % 251 for x in range(y))
        r = self.ycheck(img + b"\xa5" * (total - y), y)
        self.assertEqual((r.tail_changed, r.plausible), (0, 1))
        self.assertGreater(r.written, y * 0.98)
        self.assertEqual(r.bins, 16)
        r = self.ycheck(b"\xa5" * total, y)                                  # DMA never wrote
        self.assertEqual((r.written, r.plausible), (0, 0))
        r = self.ycheck(img + b"\x00" * (total - y), y)                      # wrote past the Y plane (chroma)
        self.assertEqual(r.tail_changed, total - y)
        self.assertEqual(r.plausible, 0)
        r = self.ycheck(b"\x10" * y + b"\xa5" * (total - y), y)               # flat picture
        self.assertEqual(r.plausible, 0)


class Parser(unittest.TestCase):
    def test_full_log(self):
        s = l0_parse.parse(LOG)
        self.assertEqual(s["begin"]["n"], 20)
        self.assertTrue(s["end"])
        self.assertEqual(sorted(s["flash"]), sorted(l0_parse.MODELS))
        self.assertEqual(s["flash"]["landmarks"]["med_us"], 21000)
        self.assertEqual(s["sram"]["addr"], 0x36000000)
        self.assertEqual(s["reload"]["rc"], 0)
        self.assertEqual(s["cam"]["vts_01f8_aeccap"]["vts"], 0x1F8)
        self.assertAlmostEqual(s["cam"]["vts_01f8_aeccap"]["fps_med"], 58.55, places=2)
        self.assertEqual(s["restore"]["ok"], 1)
        self.assertEqual(s["wdma3"]["plausible"], 1)
        self.assertEqual(s["sram_vs_flash_detector"], 0.5)
        self.assertEqual(l0_parse.problems(s), [])

    def test_problems(self):
        bad = LOG.replace("plausible=1", "plausible=0").replace("restore ok=1", "restore ok=0")
        bad = bad.replace("l0 model=detector src=sram addr=0x36000000 bytes=194512 n=20 med_us=2050 min_us=2000 max_us=2300 fail=0",
                          "l0 model=detector src=sram status=hung_last_boot reason=watchdog_during_sram_run")
        bad = "\n".join(line for line in bad.splitlines() if "gaze_b" not in line and "l0 end" not in line)
        p = l0_parse.problems(l0_parse.parse(bad))
        self.assertEqual(len(p), 5, p)
        self.assertTrue(any("hung_last_boot" in x for x in p))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "log.txt"
            f.write_text("noise\r\n" + LOG.replace("\n", "\r\n"))
            self.assertEqual(l0_parse.main([str(f), "--check"]), 0)
            f.write_text("l0 begin fw=4.0.0 n=20 frames=60\n")
            self.assertEqual(l0_parse.main([str(f), "--check"]), 1)

    def test_firmware_formats_match_the_parser(self):
        src = (APP / "dpv_l0_probe.c").read_text()
        for key in ("l0 begin", "src=flash", "src=sram", "l0 cam cfg=%s", "l0 cam restore ok=", "l0 wdma3 addr=", "l0 end",
                    "med_us=%lu min_us=%lu max_us=%lu"):
            self.assertIn(key, src)
        for cfg in l0_parse.CAM_CFGS:
            self.assertIn(f'cadence("{cfg}"', src)
        for m in l0_parse.MODELS:
            self.assertIn(f'"{m}"', src)


def preprocess(path: Path, defines: list[str]) -> str:
    text = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#include"))
    r = subprocess.run([cc(), "-E", "-P", *defines, "-x", "c", "-"], input=text, capture_output=True, text=True, check=True)
    return r.stdout


class BuildSplit(unittest.TestCase):
    def setUp(self):
        if not cc():
            self.skipTest("no C compiler")

    def test_default_build_has_no_probe_code(self):
        for f in (APP / "dpv_main.c", APP / "cis_sensor/cis_ov5647/dpv_cam.c"):
            with self.subTest(file=f.name):
                self.assertNotRegex(preprocess(f, []), r"dpv_l0_|dpv_cam_reg_|dpv_cam_dp_setup_at")
        dev = preprocess(APP / "dpv_l0_probe.c", ["-DDPV_L0_PROBE=0", "-DDPV_L0_PROBE_H"])
        self.assertNotIn("dpv_l0_camera", dev)

    def test_probe_build_has_every_part(self):
        main = preprocess(APP / "dpv_main.c", ["-DDPV_L0_PROBE=1"])
        for call in ("dpv_l0_boot_check", "dpv_l0_models", "dpv_l0_sram_model", "dpv_l0_camera", "dpv_l0_end"):
            self.assertIn(call, main)
        self.assertLess(main.index("dpv_l0_boot_check"), main.index("reset_cause = reset_cause_at_boot"))
        self.assertLess(main.index("dpv_l0_camera"), main.index("dpv_core_start(&g_core)"))
        cam = preprocess(APP / "cis_sensor/cis_ov5647/dpv_cam.c", ["-DDPV_L0_PROBE=1"])
        self.assertIn("DEMOS_COLORMODE_YUV400", cam)

    def test_build_script_tags_the_probe_products(self):
        sh = (ROOT / "firmware/we2/tools/build.sh").read_text()
        self.assertIn('DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_L0_PROBE=1"', sh)
        self.assertIn('TAG="${DPV_OUT_TAG:-_l0}"', sh)
        self.assertIn('"$OUT/output$TAG.img"', sh)
        self.assertIn('-j"${DPV_JOBS:-8}"', sh)
        self.assertNotIn("nproc", sh)

    def test_elf_symbols(self):
        nm = shutil.which("arm-none-eabi-nm")
        default, probe = BUILD / "dashpal_vision.elf", BUILD / "dashpal_vision_l0.elf"
        if not nm or not default.is_file():
            self.skipTest("no WE2 build")
        syms = subprocess.run([nm, str(default)], capture_output=True, text=True, check=True).stdout
        self.assertNotIn("dpv_l0_", syms)
        if probe.is_file():
            syms = subprocess.run([nm, str(probe)], capture_output=True, text=True, check=True).stdout
            for f in ("dpv_l0_models", "dpv_l0_sram_model", "dpv_l0_camera", "dpv_cam_dp_setup_at"):
                self.assertIn(f, syms)


def app_sources() -> list[Path]:
    return sorted(p for p in APP.rglob("*") if p.suffix in (".c", ".cc", ".h", ".i") and "host" not in p.parts)


class Safety(unittest.TestCase):
    def test_probe_never_touches_flash_writes(self):
        src = (APP / "dpv_l0_probe.c").read_text() + (APP / "cis_sensor/cis_ov5647/dpv_cam.c").read_text()
        self.assertIsNone(re.search(r"hx_lib_spi_eeprom_(?!open|enable_XIP)\w+|spi_eeprom_\w*(erase|write|program)\w*|"
                                    r"hx_drv_flash\w*|flash_(erase|write)", src))

    def test_pa0_is_never_an_output(self):
        """PA0 (AON GPIO0) shares the net with the XIAO buzzer pin: input only, in every app source."""
        bad = re.compile(r"hx_drv_gpio_set_output\s*\(\s*AON_GPIO0\b|hx_drv_gpio_set_out_value\s*\(\s*AON_GPIO0\b|"
                         r"hx_drv_gpio_set_output\s*\(\s*GPIO0\b|SCU_PA0_PINMUX_(?!AON_GPIO0_0)\w+|"
                         r"hx_drv_gpio_set_output\s*\(\s*AON_GPIO_?0\b")
        allowed_mux = re.compile(r"SCU_PA0_PINMUX_\w+")
        files = app_sources()
        self.assertGreater(len(files), 20)
        seen_mux = []
        for p in files:
            text = p.read_text(errors="replace")
            with self.subTest(file=str(p.relative_to(ROOT))):
                self.assertIsNone(bad.search(text))
            seen_mux += allowed_mux.findall(text)
        self.assertEqual(set(seen_mux), {"SCU_PA0_PINMUX_AON_GPIO0_0"})
        main = (APP / "dpv_main.c").read_text()
        self.assertIn("cfg.pin_pa0 = SCU_PA0_PINMUX_AON_GPIO0_0;", main)
        self.assertIn("hx_drv_scu_set_PA0_pinmux(SCU_PA0_PINMUX_AON_GPIO0_0, 1);", main)

    def test_scanner_catches_an_output(self):
        bad = re.compile(r"hx_drv_gpio_set_output\s*\(\s*AON_GPIO0\b")
        self.assertIsNotNone(bad.search("hx_drv_gpio_set_output(AON_GPIO0, GPIO_OUT_LOW);"))
        self.assertIsNone(bad.search("hx_drv_gpio_set_output(AON_GPIO1, GPIO_OUT_HIGH);"))


class FlashPlan(unittest.TestCase):
    def test_plan_and_images(self):
        plan_f = BUILD / "flash_plan.json"
        if not plan_f.is_file():
            self.skipTest("no flash plan (run firmware/we2/tools/build.sh)")
        plan = json.loads(plan_f.read_text())
        spans = sorted((e["flash_off"], e["flash_off"] + e["flash_slot"], role) for role, e in plan.items())
        for (a0, a1, ra), (b0, _b1, rb) in zip(spans, spans[1:]):
            self.assertLessEqual(a1, b0, f"{ra} overlaps {rb}")
        for role, e in plan.items():
            self.assertLessEqual(e["bytes"], e["flash_slot"], role)
            self.assertEqual(e["flash_off"] % 0x1000, 0, role)
        for img in ("output.img", "output_l0.img"):
            p = BUILD / img
            if p.is_file():
                with self.subTest(image=img):
                    self.assertLessEqual(p.stat().st_size, 1024 * 1024)
                    self.assertLessEqual(p.stat().st_size, spans[0][0])   # the image ends below the first model


if __name__ == "__main__":
    unittest.main()
