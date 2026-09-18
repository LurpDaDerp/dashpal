"""The ROI-framed mirror-averaged extraction (dms/mesh_roi.py) against the research archive.

``gaze-direct`` produced ``artifacts/module1/lbw_dense_mesh15_full.npz`` with its own implementation of
the same recipe (``gaze_direct.module1.Module1Recipe(strategy="mesh:1.5")``, log §46).  This test runs the
deployment port over the same frames and requires the clouds to agree; it is the guard that the product
extracts what the promoted numbers were measured on.  Skipped when the LBW frames, the research archive,
the mesh model or the tflite runtime are absent.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.landmarks import LandmarkFrame  # noqa: E402
from dms.mesh_roi import MeshRoiLandmarker, eye_line_angle, roi_affine  # noqa: E402

LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")
RESEARCH = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/module1/lbw_dense_mesh15_full.npz")
STANDING = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
MESH = ROOT / "models" / "face_landmarks_detector.tflite"
N_FRAMES = 12


class ArchivePrior:
    """Seeds the tracker with the archive's own cloud, so only the ROI passes are under test."""

    def __init__(self, cloud: np.ndarray, width: int, height: int) -> None:
        self.cloud, self.width, self.height = cloud, width, height

    def detect(self, frame_rgb, t_ms):
        return LandmarkFrame(t=float(t_ms) / 1000.0, landmarks=self.cloud.astype(np.float32),
                             width=self.width, height=self.height, face_present=True, score=1.0)


def sample_frames():
    import cv2

    with np.load(RESEARCH, allow_pickle=False) as z:
        sid, fid = z["session_ids"].astype(str), z["frame_ids"].astype(np.int64)
        lm, det = z["landmarks"], z["detected"].astype(bool)
    with np.load(STANDING, allow_pickle=False) as z:   # the task-graph cloud the research build framed the ROI from
        prior = z["landmarks"]
    rows = np.flatnonzero(det & (sid == sid[600]))[20 : 20 + N_FRAMES + 1]
    out = []
    for i in rows:
        path = LBW / sid[i] / "face_ims" / f"{int(fid[i]):08d}_face.png"
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is not None:
            out.append((cv2.cvtColor(img, cv2.COLOR_BGR2RGB), np.asarray(lm[i], dtype=np.float64),
                        np.asarray(prior[i], dtype=np.float64)))
    return out


@unittest.skipUnless(LBW.is_dir() and RESEARCH.is_file() and MESH.is_file(), "LBW frames / research archive / mesh model absent")
class MeshRoiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import ai_edge_litert  # noqa: F401
        except ImportError as exc:  # pragma: no cover - environment guard
            raise unittest.SkipTest(f"tflite runtime unavailable: {exc}")
        cls.frames = sample_frames()
        if len(cls.frames) < 3:
            raise unittest.SkipTest("not enough LBW frames on disk")

    def test_roi_geometry(self):
        lm_px = np.full((478, 2), 200.0)
        lm_px[0], lm_px[1] = [100.0, 100.0], [300.0, 140.0]
        lm_px[33], lm_px[263] = [140.0, 110.0], [260.0, 130.0]
        angle = eye_line_angle(lm_px)
        self.assertAlmostEqual(angle, float(np.degrees(np.arctan2(20.0, 120.0))), places=6)
        M, s = roi_affine(lm_px, 1.5, angle, 256)
        side = 1.5 * max(np.ptp(lm_px[:, 0]), np.ptp(lm_px[:, 1]))
        self.assertAlmostEqual(s, 256.0 / side, places=9)
        centre = 0.5 * (lm_px.min(0) + lm_px.max(0))
        np.testing.assert_allclose(M[:, :2] @ centre + M[:, 2], [128.0, 128.0], atol=1e-6)

    def test_matches_the_research_extraction(self):
        """Each frame framed from the SAME-frame task-graph cloud, which is what the research build used
        as its prior - so any difference here is this port's own, not a different ROI."""

        frame0 = self.frames[0][0]
        extractor = MeshRoiLandmarker(ArchivePrior(np.zeros((478, 3)), frame0.shape[1], frame0.shape[0]),
                                      models_dir=ROOT / "models")
        worst = 0.0
        for frame, expected, prior in self.frames:
            extractor.prior = prior
            out = extractor.detect(frame, t_ms=0.0)
            self.assertTrue(out.face_present)
            got = np.asarray(out.landmarks, dtype=np.float64)
            worst = max(worst, float(np.abs(got[:, :2] - expected[:, :2]).max()))
        self.assertLess(worst, 1e-5, f"max |x/W, y/H| difference from the research archive {worst:.2e}")

    def test_tracking_on_its_own_priors_stays_close(self):
        """End to end, chaining its own output as the next ROI: still within a couple of pixels."""

        frame0, cloud0 = self.frames[0][0], self.frames[0][1]
        extractor = MeshRoiLandmarker(ArchivePrior(cloud0, frame0.shape[1], frame0.shape[0]), models_dir=ROOT / "models")
        worst = 0.0
        for k, (frame, expected, _) in enumerate(self.frames[1:], start=1):
            out = extractor.detect(frame, t_ms=k * 66.7)
            self.assertTrue(out.face_present, f"frame {k} lost")
            worst = max(worst, float(np.abs(np.asarray(out.landmarks, dtype=np.float64)[:, :2] - expected[:, :2]).max()))
        self.assertLess(worst, 5e-3, f"tracked drift from the research archive {worst:.2e}")

    def test_single_pass_differs_from_the_pair(self):
        frame0, cloud0 = self.frames[0][0], self.frames[0][1]
        seed = ArchivePrior(cloud0, frame0.shape[1], frame0.shape[0])
        pair = MeshRoiLandmarker(seed, models_dir=ROOT / "models", mirror=True).detect(self.frames[1][0], 66.7)
        single = MeshRoiLandmarker(seed, models_dir=ROOT / "models", mirror=False).detect(self.frames[1][0], 66.7)
        self.assertTrue(pair.face_present and single.face_present)
        self.assertGreater(float(np.abs(np.asarray(pair.landmarks) - np.asarray(single.landmarks)).max()), 1e-5)

    def test_reseeds_after_a_loss(self):
        frame0, cloud0 = self.frames[0][0], self.frames[0][1]
        extractor = MeshRoiLandmarker(ArchivePrior(cloud0, frame0.shape[1], frame0.shape[0]), models_dir=ROOT / "models")
        extractor.detect(self.frames[1][0], 66.7)
        self.assertEqual(extractor.seeded, 1)
        extractor.prior = None
        extractor.detect(self.frames[2][0], 133.4)
        self.assertEqual(extractor.seeded, 2)


if __name__ == "__main__":
    unittest.main()
