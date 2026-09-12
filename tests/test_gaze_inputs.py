"""The front end must reproduce the research loader on real driver frames."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.gaze_inputs import (  # noqa: E402
    SubjectStatisticTracker, camera_context, eye_aspect_ratios, eye_visibility, landmark_validity,
    mouth_aspect_ratio, row_statistics, weak3d_cloud, iris_x_in_eye,
)
from dms.gaze_model import GazeModel  # noqa: E402

DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
RESEARCH = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct")


class FrontEndTest(unittest.TestCase):
    @unittest.skipUnless(DENSE.is_file() and RESEARCH.is_dir(), "research archives not available")
    def test_matches_research_loader(self):
        sys.path.insert(0, str(RESEARCH))
        from gaze_direct import data as D  # read-only import of the research loader

        with np.load(DENSE, allow_pickle=False) as z:
            idx = np.random.default_rng(0).choice(len(z["frame_ids"]), 200, replace=False)
            lm = z["landmarks_direct"][np.sort(idx)].astype(np.float64)
        n = len(lm)
        clouds, ctx = D._prepare(lm, np.full(n, 800.0), np.full(n, 800.0), np.full(n, D.LBW_FOCAL_SCALE))
        from gaze_direct.subject_stats import row_statistics as ref_stats
        ref = ref_stats(clouds)
        for k in range(n):
            np.testing.assert_allclose(weak3d_cloud(lm[k], 800, 800), clouds[k], atol=1e-5)
            np.testing.assert_allclose(camera_context(lm[k], 800, 800, D.LBW_FOCAL_SCALE), ctx[k], atol=1e-5)
            np.testing.assert_allclose(row_statistics(clouds[k]), ref[k], atol=1e-6)

    def test_geometry_helpers(self):
        rng = np.random.default_rng(1)
        lm = rng.uniform(0.2, 0.8, size=(478, 3))
        lm[33] = (0.3, 0.5, 0.0); lm[263] = (0.7, 0.5, 0.0); lm[133] = (0.4, 0.5, 0.0); lm[362] = (0.6, 0.5, 0.0)
        cloud = weak3d_cloud(lm, 640, 480)
        self.assertAlmostEqual(float(np.linalg.norm(cloud[33, :2] - cloud[263, :2])), 1.0, places=6)
        self.assertEqual(landmark_validity(lm).sum(), 478)
        lm2 = lm.copy(); lm2[0] = (1.2, 0.5, 0.0)
        self.assertEqual(landmark_validity(lm2).sum(), 477)
        r, l = eye_visibility(cloud)
        self.assertTrue(0.0 <= r <= 1.0 and 0.0 <= l <= 1.0)
        self.assertTrue(np.isfinite(eye_aspect_ratios(cloud)).all())
        self.assertTrue(np.isfinite(mouth_aspect_ratio(cloud)))
        self.assertTrue(np.isfinite(iris_x_in_eye(cloud)))

    def test_statistic_tracker_warmup_and_median(self):
        tracker = SubjectStatisticTracker([0.31, -0.02, -0.21, -0.90], warmup=30, window_s=120.0)
        for k in range(29):
            tracker.push([0.30, 0.05, -0.2, -0.9], k / 30.0)
        np.testing.assert_allclose(tracker.current(), [0.31, -0.02, -0.21, -0.90])
        for k in range(29, 300):
            tracker.push([0.30, 0.05, -0.2, -0.9], k / 30.0)
        self.assertAlmostEqual(float(tracker.current()[1]), 0.05, delta=0.003)

    @unittest.skipUnless((ROOT / "models/gaze_direct.onnx").is_file(), "bundle missing")
    def test_bundle_parity_and_tta(self):
        model = GazeModel(tta=False)
        self.assertLess(model.parity_self_test(), 1e-4)
        if DENSE.is_file():
            with np.load(DENSE, allow_pickle=False) as z:
                lm = z["landmarks_direct"][1000].astype(np.float64)
            width = height = 800; focal = 1.1614
        else:  # a synthetic frontal face: eyes on a line, iris centred
            rng = np.random.default_rng(2)
            lm = rng.uniform(0.3, 0.7, size=(478, 3)); lm[33] = (0.4, 0.5, 0); lm[263] = (0.6, 0.5, 0); lm[133] = (0.45, 0.5, 0); lm[362] = (0.55, 0.5, 0)
            width, height, focal = 640, 480, 0.75
        cloud = weak3d_cloud(lm, width, height); ctx = np.concatenate([camera_context(lm, width, height, focal), model.stats_training_mean])
        g, r = model.predict(cloud, ctx, landmark_validity(lm))
        self.assertAlmostEqual(float(np.linalg.norm(g)), 1.0, places=5)
        self.assertTrue(np.allclose(r @ r.T, np.eye(3), atol=1e-4))
        if DENSE.is_file():
            g2, _ = GazeModel(tta=True).predict(cloud, ctx, landmark_validity(lm))
            self.assertLess(float(np.degrees(np.arccos(np.clip(np.dot(g, g2), -1, 1)))), 3.0)

if __name__ == "__main__":
    unittest.main()
