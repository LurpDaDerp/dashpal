"""The firmware's C MediaPipe glue must match dms/mcu_pipeline.py (tools/mcu_glue_parity.py)."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")


class GlueParityTest(unittest.TestCase):
    @unittest.skipUnless(LBW.is_dir() and (ROOT / "firmware/xiao_esp32s3_sense/models/face_detector_int8.tflite").is_file(), "LBW frames / models missing")
    def test_glue_matches_reference(self):
        out = ROOT / "artifacts/mcu_glue_parity_test.json"
        subprocess.run([sys.executable, str(ROOT / "tools/mcu_glue_parity.py"), "--frames", "20", "--output", str(out)], check=True, cwd=ROOT)
        s = json.loads(out.read_text())
        self.assertGreaterEqual(s["frames"], 15)
        self.assertLess(s["anchors_max_abs"], 1e-6)
        self.assertLessEqual(s["crop888_max"], 0)
        self.assertLessEqual(s["crop565_max"], 1)
        self.assertLess(s["decode_max"], 1e-4)
        self.assertEqual(s["nms_count_mismatch"], 0)
        self.assertLess(s["nms_max"], 1e-4)
        self.assertLess(s["roi_max"], 1e-4)
        self.assertLess(s["proj_max_px"], 0.05)
        self.assertLess(s["track_roi_max"], 1e-3)


if __name__ == "__main__":
    unittest.main()
