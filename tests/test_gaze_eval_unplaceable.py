"""PROTOCOL 9a erratum: a row whose float landmarks are finite but none of whose points can be placed in the device frame is
planned as "no face" (skip, counted in all frames, not in valid) instead of crashing plan_rows; placeable rows are unchanged."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from tools.gaze_eval import devpath as D
from tools.gaze_eval import geometry as G


def record(n=2):
    lm = np.tile(np.linspace(0.4, 0.6, 478 * 3, dtype=np.float32).reshape(1, 478, 3), (n, 1, 1))
    return dict(set="mpiifacegaze", subject=np.array(["p00"] * n), src=np.array([f"s{i}" for i in range(n)]),
                K=np.tile(np.array([[600.0, 600.0, 320.0, 240.0]]), (n, 1)), dist=np.zeros((n, 5)),
                w=np.full(n, 640), h=np.full(n, 480), lm=lm, eye_mm=np.full((n, 3), np.nan), flags={})


class Unplaceable(unittest.TestCase):
    def test_placeable_rows_unchanged(self):
        jobs, meta = D.plan_rows(record())
        self.assertEqual([m["box_src"] for m in meta], ["float_landmarks"] * 2)
        self.assertFalse(any(j["skip"] for j in jobs))

    def test_unplaceable_row_is_no_face(self):
        real = G.undistort_px
        calls = {"n": 0}

        def fake(uv, K, dist):          # first row: every point fails undistortion; second row: real
            calls["n"] += 1
            out = real(uv, K, dist)
            return np.full_like(out, np.nan) if calls["n"] == 1 else out

        with mock.patch.object(G, "undistort_px", side_effect=fake):
            jobs, meta = D.plan_rows(record())
        self.assertEqual(meta[0]["box_src"], "unplaceable")
        self.assertTrue(jobs[0]["skip"])
        self.assertIsNone(jobs[0]["lm_dev"])
        self.assertEqual(meta[1]["box_src"], "float_landmarks")
        self.assertFalse(jobs[1]["skip"])

    def test_skipped_still_counts_as_no_frame(self):
        with mock.patch.dict(D._W, {"s": None, "WL": None, "L": None, "variant": None}):
            self.assertEqual(D._still(dict(skip=True)), dict(feeds=0, face_feed=-1, frame_ok=0))


if __name__ == "__main__":
    unittest.main()
