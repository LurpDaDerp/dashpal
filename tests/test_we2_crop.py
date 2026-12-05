"""Track L item 3: the crop profile (DPV_CROP_PROF) and the letterbox fill (DPV_FAST_CROP) are build options only.

The fill's bit-exactness is tested in tests/test_mpgraph_mve.py (variant "mvefill" against the scalar library)."""
from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware/we2/app/dashpal_vision"
MPG = ROOT / "firmware/we2/mpgraph"
BUILD = ROOT / "firmware/we2/build"


def cc() -> str | None:
    return shutil.which("gcc") or shutil.which("cc")


def preprocess(path: Path, defines: list[str]) -> str:
    text = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#include"))
    r = subprocess.run([cc(), "-E", "-P", *defines, "-x", "c", "-"], input=text, capture_output=True, text=True, check=True)
    return r.stdout


class Options(unittest.TestCase):
    def test_build_script(self):
        sh = (ROOT / "firmware/we2/tools/build.sh").read_text()
        self.assertIn('DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DMPG_WARP_FILL=1"', sh)
        self.assertIn('DPV_EXTRA_COPT="${DPV_EXTRA_COPT:-} -DDPV_CROP_PROF=1 -DMPG_WARP_STATS=1"', sh)
        self.assertIn('[ -n "$TAG" ] || TAG="$OPT_TAG"', sh)   # option builds never overwrite output.img

    def test_default_build_has_neither(self):
        if not cc():
            self.skipTest("no C compiler")
        for f in (APP / "dpv_pipe.c", APP / "dpv_core.c", APP / "dpv_main.c"):
            with self.subTest(file=f.name):
                self.assertNotRegex(preprocess(f, []), r"crp_|mpg_warp_stats")
        warp = preprocess(MPG / "src/mpg_warp.c", [])
        self.assertNotIn("mpg_warp_stats", warp)
        self.assertNotIn("fill8 = ", re.sub(r"cx\.fill8 = 0;", "", warp))   # only the zero initialisation remains

    def test_profile_build_has_both_lines(self):
        if not cc():
            self.skipTest("no C compiler")
        core = preprocess(APP / "dpv_core.c", ["-DDPV_CROP_PROF=1"])
        self.assertIn('"crp%d"', core)
        main = preprocess(APP / "dpv_main.c", ["-DDPV_CROP_PROF=1"])
        self.assertIn("crp boot ccr=0x%08lx dc=%d ic=%d", main)
        pipe = preprocess(APP / "dpv_pipe.c", ["-DDPV_CROP_PROF=1"])
        self.assertEqual(pipe.count("crp_add(&p->st"), 2)   # every detector letterbox and the landmark crop

    def test_elf_symbols(self):
        nm = shutil.which("arm-none-eabi-nm")
        default = BUILD / "dashpal_vision.elf"
        if not nm or not default.is_file():
            self.skipTest("no WE2 build")
        self.assertNotIn("mpg_warp_stats", subprocess.run([nm, str(default)], capture_output=True, text=True).stdout)
        prof = BUILD / "dashpal_vision_fc_cp.elf"
        if prof.is_file():
            self.assertIn("mpg_warp_stats", subprocess.run([nm, str(prof)], capture_output=True, text=True).stdout)


if __name__ == "__main__":
    unittest.main()
