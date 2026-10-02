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


def frame_line(t, **kw) -> str:
    """serial_io_print_frame's per-frame line (the fields the driver screen reads)."""
    d = {"t": t, "q": "TRACKING", "mode": "VALID", "gaze": [5.0, -3.0], "head": [1.0, 0.0, 0.0], "rel": [None, None], "zone": "",
         "cal": "NONE", "centre": [None, None], "r": 10.0, "cal_progress": 0.4, "open": 0.9, "closed": 0, "closure": 0.0,
         "fatigue": [0, "ALERT", 0], "sound": "none"}
    d.update(kw)
    return json.dumps(d)


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class DriverScreenTest(unittest.TestCase):
    """tools/driver_screen.py: the gaze demo's driver screen from the board's lines."""

    def setUp(self):
        sys.path.insert(0, str(ROOT))
        import driver_screen
        from dms.config import DmsConfig
        self.ds = driver_screen
        self.cfg = DmsConfig
        self.screen = driver_screen.DriverScreen(DmsConfig())

    def line(self, t, **kw):
        self.screen.update(self.ds.from_frame_line(json.loads(frame_line(t, **kw))))

    def test_gaze_offset_in_image_directions(self):
        # LHD camera facing the driver: a gaze toward image right is toward the driver's side (negative rel yaw)
        self.line(1.0, cal="CALIBRATED", rel=[-20.0, 5.0], zone="FORWARD_ROAD")
        self.assertEqual(self.screen.gaze_offset(), (20.0, 5.0))
        cfg = self.cfg()
        cfg.update({"vehicle.driver_side": "RHD"})
        rhd = self.ds.DriverScreen(cfg)
        rhd.update(self.ds.from_frame_line(json.loads(frame_line(1.0, cal="CALIBRATED", rel=[20.0, 5.0]))))
        self.assertEqual(rhd.gaze_offset(), (20.0, 5.0))

    def test_road_alert_follows_the_buzzer(self):
        self.line(10.0, cal="CALIBRATED", rel=[-40.0, -20.0], zone="OTHER")
        self.screen.event({"event": "LONG_GLANCE", "t": 10.0, "tier": 2, "audible": 0})
        self.assertIsNone(self.screen.alert)   # logged, not voiced
        self.screen.event({"event": "LONG_GLANCE", "t": 10.5, "tier": 2, "audible": 1})
        self.assertEqual(self.screen.alert, self.ds.Alert("PAY ATTENTION TO THE ROAD", self.ds.WARNING))
        self.line(14.0, cal="CALIBRATED", rel=[-40.0, -20.0], zone="OTHER", sound="critical")
        self.assertEqual(self.screen.alert.level, self.ds.CRITICAL)   # still away: the engine escalated
        self.line(14.5, cal="CALIBRATED", rel=[0.0, 0.0], zone="ROAD_CENTRE")
        self.assertIsNotNone(self.screen.alert)                      # held ALERT_MIN_S
        self.line(15.6, cal="CALIBRATED", rel=[0.0, 0.0], zone="ROAD_CENTRE")
        self.assertIsNone(self.screen.alert)

    def test_face_lost_then_no_return(self):
        """FACE_LOST is a road alert (not WAKE UP); D4's no_return turns it red; the face back on the road clears it."""
        self.line(20.0, cal="CALIBRATED", rel=[0.0, 0.0], zone="ROAD_CENTRE")
        self.line(23.0, q="LOST", gaze=[None, None], open=None, zone="")
        self.screen.event({"event": "FACE_LOST", "t": 23.0, "tier": 2, "audible": 1, "detail": ""})
        self.assertEqual(self.screen.alert, self.ds.Alert("PAY ATTENTION TO THE ROAD", self.ds.WARNING))
        self.assertEqual(self.screen.drowsiness(), (None, "NO FACE"))
        self.screen.event({"event": "UNRESPONSIVE", "t": 26.0, "tier": 3, "audible": 1, "detail": "no_return"})
        self.line(26.0, q="LOST", gaze=[None, None], open=None, zone="", sound="critical")
        self.assertEqual(self.screen.alert, self.ds.Alert("PAY ATTENTION TO THE ROAD", self.ds.CRITICAL))
        self.line(27.5, cal="CALIBRATED", rel=[0.0, 0.0], zone="ROAD_CENTRE")
        self.assertIsNone(self.screen.alert)

    def test_closed_eyes_and_blinks(self):
        self.line(1.0, open=0.05, closed=1, closure=0.2)
        self.line(1.2, open=0.9)
        self.assertEqual(self.screen.drowsiness(), (self.ds.OK, "AWAKE"))
        self.assertEqual(len(self.screen.blinks), 1)
        self.line(2.0, open=0.05, closed=1, closure=0.0)
        self.line(3.2, open=0.05, closed=1, closure=1.2)
        self.screen.event({"event": "MICROSLEEP", "t": 3.2, "tier": 3, "audible": 1})
        self.assertEqual(self.screen.alert, self.ds.Alert("WAKE UP", self.ds.CRITICAL))
        self.assertEqual(self.screen.drowsiness(), (self.ds.CRITICAL, "EYES CLOSED"))
        self.line(3.4, open=0.9)
        self.assertIsNotNone(self.screen.alert)   # held 2 s after the eyes reopen
        self.line(5.5, open=0.9)
        self.assertIsNone(self.screen.alert)
        self.assertEqual(len(self.screen.blinks), 1)   # the long closure was not a blink
        self.screen.event({"event": "YAWN", "t": 5.5, "tier": 0, "audible": 0})
        self.assertEqual(self.screen.drowsiness(), (self.ds.WARNING, "YAWNING"))
        self.line(6.0, q="LOST", open=None)
        self.assertEqual(self.screen.drowsiness(), (None, "NO FACE"))

    def test_every_state_draws(self):
        img = np.full((240, 320, 3), 80, np.uint8)
        rng = np.random.default_rng(0)
        lm = np.column_stack([rng.uniform(0.35, 0.65, 478), rng.uniform(0.3, 0.7, 478)])
        blank = self.ds.compose(img, self.ds.DriverScreen(self.cfg()), None, mirror=True, t_wall=0.0)
        self.assertEqual(blank.shape, (720, 1280, 3))
        for kw in ({}, {"cal": "CALIBRATED", "rel": [3.0, 1.0], "zone": "ROAD_CENTRE"},
                   {"cal": "PROVISIONAL", "rel": [-60.0, -40.0], "zone": "LAP", "open": None}):
            self.line(self.screen.t + 1.0 if self.screen.t else 1.0, **kw)
            for mirror in (False, True):
                canvas = self.ds.compose(img, self.screen, lm, mirror=mirror, t_wall=0.3)
                self.assertEqual(canvas.shape, (720, 1280, 3))
                self.assertFalse(np.array_equal(canvas, blank))


class FakeBoard:
    """A transport that answers `config` and then plays the given lines."""

    def __init__(self, lines):
        self.lines, self.sent = list(lines), []

    def write_line(self, line):
        self.sent.append(line)
        if line == "config":
            self.lines.insert(0, json.dumps({"config": {"vehicle": {"driver_side": "LHD"}, "device": {"clips": 1}}}))

    def read_line(self, timeout):
        return self.lines.pop(0) if self.lines else None


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class ViewCommandTest(unittest.TestCase):
    """The `view` loop pairs a stream frame with the board's line about the same frame."""

    def test_driver_screen_from_the_board_lines(self):
        import dms_device
        from unittest import mock
        img = np.full((240, 320, 3), 80, np.uint8)
        rng = np.random.default_rng(1)
        lm = np.column_stack([rng.uniform(0.35, 0.65, 478), rng.uniform(0.3, 0.7, 478)])
        board = FakeBoard([
            '{"ok":"stream","mode":"on","size":[320,240],"keepalive_s":10}',
            firmware_line(img, lm),                                       # t 12.5: waits for its line
            json.dumps({"event": "LONG_GLANCE", "t": 12.5, "tier": 2, "audible": 1}),
            frame_line(12.5, cal="CALIBRATED", rel=[-40.0, -20.0], zone="OTHER", sound="warning"),
        ])
        shown, keys = [], iter([0xFF] * 6 + [ord("q")])
        with mock.patch.multiple(cv2,namedWindow=mock.DEFAULT, resizeWindow=mock.DEFAULT,
                                 destroyAllWindows=mock.DEFAULT, getWindowProperty=mock.Mock(return_value=1.0),
                                 imshow=lambda name, image: shown.append(image.copy()), waitKey=lambda ms: next(keys)):
            rc = dms_device.cmd_view(dms_device.Device(board), preview=False, full=False, record=None, engineering=False, mirror=True)
        self.assertEqual(rc, 0)
        self.assertEqual(board.sent[0], "config")
        self.assertIn("stream on half", board.sent)
        self.assertEqual(board.sent[-1], "stream off")
        self.assertEqual(len(shown), 2)                     # the waiting screen, then the frame once its line came
        self.assertEqual(shown[-1].shape, (720, 1280, 3))
        self.assertTrue((shown[-1][2, 640] == shown[-1][2, 642]).all())
        self.assertGreater(int(shown[-1][2, 640, 2]), 200)   # the amber frame of the road alert (BGR: red channel high)


if __name__ == "__main__":
    unittest.main()
