"""tools/dms_device.py view: decodes the firmware's stream line (main/stream.c) and draws it."""

from __future__ import annotations

import base64
import json
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def firmware_line(img_bgr, landmarks_norm=None, mode="on") -> str:
    """The line stream.c sends: header JSON, then the JPEG as base64; landmarks as LE uint16 pairs."""
    ok, jpeg = cv2.imencode(".jpg", img_bgr)
    assert ok
    h, w = img_bgr.shape[:2]
    frame = {"seq": 7, "t": 12.5, "mode": mode, "w": w, "h": h, "bytes": len(jpeg)}
    if mode == "on":
        ov = {"face": 1, "tracked": 0, "presence": 0.98, "q": "TRACKING", "gaze": [10.0, -5.0], "head": [2.0, -1.0, 0.5],
              "open": 0.9, "closed": 0, "cal": "PROVISIONAL", "cal_progress": 0.4, "zone": "ROAD_CENTRE", "sound": "none",
              "fps": 0.4, "frame_ms": 2500}
        if landmarks_norm is not None:
            q = np.clip(np.round(landmarks_norm * 65535.0), 0, 65535).astype(np.uint16)
            ov["lm"] = base64.b64encode(b"".join(struct.pack("<HH", int(x), int(y)) for x, y in q)).decode()
        frame["ov"] = ov
    head = json.dumps({"frame": frame}, separators=(",", ":"))[:-1]
    return head + ',"jpeg":"' + base64.b64encode(jpeg.tobytes()).decode() + '"}'


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class ViewerTest(unittest.TestCase):
    def setUp(self):
        import dms_device
        self.dd = dms_device
        self.img = np.full((240, 320, 3), 80, np.uint8)
        rng = np.random.default_rng(0)
        self.lm = np.column_stack([rng.uniform(0.35, 0.65, 478), rng.uniform(0.3, 0.7, 478)])

    def test_decode_and_landmarks(self):
        img, head, jpeg = self.dd.decode_frame(firmware_line(self.img, self.lm))
        self.assertEqual(img.shape, (240, 320, 3))
        self.assertEqual(head["seq"], 7)
        self.assertEqual(len(jpeg), head["bytes"])
        pts = self.dd.landmarks_px(head["ov"], 640, 480)
        self.assertEqual(pts.shape, (478, 2))
        np.testing.assert_allclose(pts, self.lm * [640, 480], atol=0.02)

    def test_draw_every_mode(self):
        for line in (firmware_line(self.img, self.lm), firmware_line(self.img, None), firmware_line(self.img, mode="preview")):
            img, head, _ = self.dd.decode_frame(line)
            img = cv2.resize(img, None, fx=2, fy=2)
            before = img.copy()
            self.dd.draw_overlay(img, head, True, 3.0)
            self.assertFalse(np.array_equal(img, before))

    def test_cut_line_is_skipped(self):
        line = firmware_line(self.img, self.lm)
        self.assertIsNone(self.dd.decode_frame(line[: len(line) // 2]))


if __name__ == "__main__":
    unittest.main()
