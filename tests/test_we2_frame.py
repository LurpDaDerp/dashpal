"""Track L item 5: the fast-frame build (DPV_FAST_FRAME: split frame, 32 fps sensor, gaze every frame, tim age/skips) and
the age-only build (DPV_TIM_AGE) are options; the default build has none of it."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware/we2/app/dashpal_vision"
CAM = APP / "cis_sensor/cis_ov5647"
sys.path.insert(0, str(ROOT / "tools/we2"))


def cc() -> str | None:
    return shutil.which("gcc") or shutil.which("cc")


def preprocess(path: Path, defines: list[str]) -> str:
    text = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#include"))
    r = subprocess.run([cc(), "-E", "-P", *defines, "-x", "c", "-"], input=text, capture_output=True, text=True, check=True)
    return r.stdout


FF = ["-DDPV_FAST_FRAME=1", "-DDPV_FRAME_SPLIT=1", "-DDPV_SENSOR_32FPS=1", "-DDPV_TIM_AGE=1", "-DDPV_AIM_LEAN=1"]


class FastFrame(unittest.TestCase):
    def setUp(self):
        if not cc():
            self.skipTest("no C compiler")

    def test_default_build_has_none(self):
        main = preprocess(APP / "dpv_main.c", [])
        for key in ("frame split", "sensor 32fps", "DPV_FRAME_Y_SRAM2", "dpv_cam_set_uv"):
            self.assertNotIn(key, main)
        self.assertNotIn("age=", preprocess(APP / "dpv_core.c", []))
        self.assertNotIn("apply_uv", preprocess(CAM / "dpv_cam.c", []))
        self.assertNotIn("st.gaze_skipped", preprocess(APP / "dpv_pipe.c", []))
        self.assertIn("st.gaze_skipped", preprocess(APP / "dpv_pipe.c", FF))

    def test_fast_frame_build(self):
        main = preprocess(APP / "dpv_main.c", FF)
        self.assertIn("sensor 32fps vts=0x03D8", main)
        self.assertIn("dpv_cam_set_uv", main)
        self.assertLess(main.index("dpv_cam_set_uv"), main.index("if (camera_up() != 0)"))   # addresses before the first capture
        cam = preprocess(CAM / "dpv_cam.c", FF)
        self.assertIn("hx_drv_xdma_set_WDMA3Ch2AddrSize", cam)
        cap = cam[cam.index("void dpv_cam_capture(void)"):]
        cap = cap[:cap.index("\n}") + 2]   # to the function's closing brace (it holds an inner block)
        self.assertEqual(cap.count("apply_uv()"), 2)   # around the retrigger
        self.assertIn(" age=%lu/%lu sk=%lu", preprocess(APP / "dpv_core.c", FF))

    def test_aiming(self):
        """30/s aiming clamp in every build; the lean aiming skip (no gaze while the picture runs) and the per-picture tim
        field only in the option builds."""
        txt = (APP / "dpv_config.h").read_text()
        self.assertIn("#define DPV_VIEW_MAX_RATE 30 ", txt)
        defs = ["-DDPV_TIM_AGE=0", "-DDPV_AIM_LEAN=0"]
        pipe0, pipe1 = preprocess(APP / "dpv_pipe.c", defs), preprocess(APP / "dpv_pipe.c", FF)
        self.assertIn("if (p->gaze && !(0 && view))", pipe0)       # the compiler drops the term: default unchanged
        self.assertIn("if (p->gaze && !(1 && view))", pipe1)
        self.assertNotIn("view_cap_us", pipe0)
        self.assertIn("view_cap_us", pipe1)
        self.assertNotIn(" vp=", preprocess(APP / "dpv_core.c", defs))
        self.assertIn(" vp=%lu/%lu/%lu/%lu", preprocess(APP / "dpv_core.c", FF))

    def test_config(self):
        txt = (APP / "dpv_config.h").read_text()
        self.assertIn("#define DPV_GAZE_FULL_RATE_US 200000u", txt)
        self.assertIn("#define DPV_FRAME_Y_SRAM2 0x36000000u", txt)
        # Y plane 307200 B fits SRAM2 (393216 B)
        self.assertLessEqual(640 * 480, 0x60000)

    def test_generator_memory_plan(self):
        import gen_models_info as G
        old = os.environ.get("DPV_EXTRA_COPT")
        try:
            os.environ["DPV_EXTRA_COPT"] = " ".join(FF)
            split = G.config_values("a16w8")
            os.environ["DPV_EXTRA_COPT"] = ""
            base = G.config_values("a16w8")
            qat = G.config_values("qat8")
        finally:
            if old is None:
                os.environ.pop("DPV_EXTRA_COPT", None)
            else:
                os.environ["DPV_EXTRA_COPT"] = old
        self.assertEqual(split["arena"], 1624 * 1024)
        self.assertEqual(split["shared"], split["arena"])            # the frame is not in the arena
        self.assertGreaterEqual(split["arena"], 1573407)             # the a16w8 landmark model's Vela arena estimate
        self.assertEqual(base["arena"], 1700 * 1024)
        self.assertEqual(qat["arena"], 848 * 1024)

    def test_build_script(self):
        sh = (ROOT / "firmware/we2/tools/build.sh").read_text()
        self.assertIn("-DDPV_FAST_FRAME=1 -DDPV_FRAME_SPLIT=1 -DDPV_SENSOR_32FPS=1 -DDPV_TIM_AGE=1 -DDPV_AIM_LEAN=1", sh)
        self.assertIn('OPT_TAG="${OPT_TAG}_al"', sh)
        self.assertIn('OPT_TAG="${OPT_TAG}_ff"', sh)
        self.assertIn("export DPV_EXTRA_COPT", sh)


if __name__ == "__main__":
    unittest.main()
