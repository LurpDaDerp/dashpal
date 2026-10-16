"""The no-face regression gate on the repository's datasets (tools/noface_eval.py, artifacts/noface_eval.json): the
working tree's engine gives no audible FACE_LOST on LBW (attentive drivers), in both 100-Driver runs (calibrated and
uncalibrated) no look-away class has fewer clips with an audible alert than the baseline engine stored in the
artifact, the attentive benign clips (every benign class but C2 asleep and C22 turned to the passenger) with an audible
FACE_LOST are not more than with the baseline engine, and all benign clips with an audible FACE_LOST stay at or below
the stored value.  Skipped unless the LBW
input cache and the 100-Driver cache are on this machine (WSL)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

ARTIFACT = ROOT / "artifacts" / "noface_eval.json"


class NoFaceEvalGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import noface_eval as ne
        cls.ne = ne
        if not ne.D100_CACHE.is_file() or not ARTIFACT.is_file():
            raise unittest.SkipTest("the 100-Driver cache or artifacts/noface_eval.json is missing")
        try:
            from dms.replay import LBW_DENSE
        except ImportError as exc:
            raise unittest.SkipTest(f"dms.replay unavailable: {exc}")
        if not LBW_DENSE.is_file() and not any((ROOT / "tests" / "data").glob("lbw_inputs_*.npz")):
            raise unittest.SkipTest("no LBW data")
        try:
            cache = ne._lbw_cache()
        except Exception as exc:  # noqa: BLE001 - the dense LBW file missing and no matching cache
            raise unittest.SkipTest(f"LBW input cache unavailable: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new.json"
            subprocess.run([sys.executable, str(ROOT / "tools" / "noface_eval.py"), "--worker", "--root", str(ROOT),
                            "--lbw-cache", str(cache), "--out", str(out)], check=True)
            cls.new = json.loads(out.read_text())
        cls.stored = json.loads(ARTIFACT.read_text())

    def test_lbw_has_no_audible_face_lost(self):
        self.assertEqual(self.new["lbw"]["face_lost_audible"], 0)

    def test_look_away_coverage_is_not_below_the_baseline(self):
        for mode in self.ne.PREFIXES:
            base = self.stored["baseline"]["d100"][mode]["look_away"]
            for cls, row in base.items():
                with self.subTest(mode=mode, cls=cls):
                    self.assertGreaterEqual(self.new["d100"][mode]["look_away"][cls]["alerted"], row["alerted"])

    def test_attentive_benign_face_lost_is_not_above_the_baseline(self):
        for mode in self.ne.PREFIXES:
            with self.subTest(mode=mode):
                self.assertLessEqual(self.ne.attentive_face_lost(self.new["d100"][mode]["benign"]),
                                     self.ne.attentive_face_lost(self.stored["baseline"]["d100"][mode]["benign"]))

    def test_benign_face_lost_is_not_above_the_stored_value(self):
        for mode in self.ne.PREFIXES:
            with self.subTest(mode=mode):
                self.assertLessEqual(self.new["d100"][mode]["benign"]["face_lost_clips"],
                                     self.stored["new"]["d100"][mode]["benign"]["face_lost_clips"])

    def test_the_artifact_passed_its_gate(self):
        self.assertEqual(self.stored["gate_failures"], [])



class GateLogic(unittest.TestCase):
    """gate() on hand-made results (no dataset needed): the attentive benign clips are held against the baseline."""

    @staticmethod
    def res(base_by: dict, new_by: dict) -> dict:
        def run(by):
            look = {"C9": {"alerted": 5}}
            d = {"benign": {"face_lost_clips": sum(by.values()), "face_lost_by_class": by}, "look_away": look}
            return {"lbw": {"face_lost_audible": 0}, "d100": {"calibrated": d, "uncalibrated": d}}
        return {"baseline": run(base_by), "new": run(new_by)}

    def test_more_attentive_clips_than_the_baseline_fail(self):
        import noface_eval as ne
        bad = ne.gate(self.res({"C17": 3}, {"C17": 4}))
        self.assertEqual(len(bad), 2)
        self.assertIn("attentive benign clips with an audible FACE_LOST 4 > 3", bad[0])

    def test_eyes_off_classes_are_not_counted_as_attentive(self):
        import noface_eval as ne
        self.assertEqual(ne.gate(self.res({"C17": 3, "C22": 1}, {"C17": 3, "C2": 1, "C22": 4})), [])
        self.assertEqual(ne.gate(self.res({"C17": 3}, {"C17": 2})), [])

if __name__ == "__main__":
    unittest.main()
