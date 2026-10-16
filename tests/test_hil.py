"""Hardware-in-the-loop dataset replay: the PC side (tools/hil_proto.py, hil_frames.py, hil_replay.py),
the mock device, and the firmware's portable C (main/hil_proto.c, firmware/host/hil_host.c through
libhil_host.so) against the Python side.

The C tests build firmware/host/build/libhil_host.so on first use (cmake from ~/.espressif or cc) and
are skipped without a compiler (Windows); the twin test needs ai_edge_litert (the WSL ML venv)."""

from __future__ import annotations

import ctypes
import json
import math
import shutil
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import hil_frames as hf  # noqa: E402
import hil_proto as hp  # noqa: E402


def synthetic_rgb(seed: int, w: int = hp.W, h: int = hp.H) -> np.ndarray:
    """A smooth image with some texture (compresses like a dataset frame, not like noise)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([128 + 100 * np.sin(x / (37 + seed) + y / 53), 128 + 90 * np.cos(y / (29 + seed)), 128 + 60 * np.sin((x + y) / 71)], -1)
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------- codecs
class TestCodecs(unittest.TestCase):
    def test_filter_roundtrip(self):
        f = hp.rgb_to_rgb565_be(synthetic_rgb(1))
        g = hp.filter_sub16(f)
        self.assertFalse(np.array_equal(f, g))
        np.testing.assert_array_equal(hp.unfilter_sub16(g), f)
        np.testing.assert_array_equal(g[:, 0], f[:, 0])   # a row's first pixel is kept

    def test_zlib_raw_lossless(self):
        rgb = synthetic_rgb(2)
        ref = hp.rgb_to_rgb565_be(rgb)
        for codec in ("raw", "zlib"):
            p = hp.encode(codec, rgb)
            np.testing.assert_array_equal(hp.decode(codec, p), ref, codec)
        self.assertLess(len(hp.encode("zlib", rgb)), hp.FRAME_BYTES // 2)

    def test_jpeg(self):
        rgb = synthetic_rgb(3)
        p = hp.encode("jpeg", rgb, 95)
        d = hp.rgb565_be_to_rgb(hp.decode("jpeg", p)).astype(int)
        self.assertLess(np.abs(d - (rgb.astype(int) & 0xF8)).mean(), 6.0)

    def test_rgb565_matches_compact_pipeline(self):
        from dms import compact_pipeline as cp

        rgb = synthetic_rgb(4)
        np.testing.assert_array_equal(hp.rgb565_be_to_rgb(hp.rgb_to_rgb565_be(rgb)), cp.quantize_rgb565(rgb))
        np.testing.assert_array_equal(hp.rgb565_be_to_rgb(hp.rgb_to_rgb565_be(rgb)), cp.rgb565_be_to_rgb(hp.rgb_to_rgb565_be(rgb)))

    def test_header_line(self):
        p = b"hello"
        line = hp.header_line(7, 1234567, "zlib", p, 3072)
        self.assertEqual(line, f"\nhilf 7 1234567 zlib 5 {zlib.crc32(p):08x} 3072\n".encode())
        self.assertNotIn(b"\r", line)

    def test_landmark_encoding(self):
        import base64

        lm = np.random.default_rng(5).uniform(0.1, 0.9, (478, 3))
        q = np.round(lm * np.array([hp.W, hp.H, hp.W]) * 32).astype("<i2")
        back = hp.decode_landmarks(base64.b64encode(q.tobytes()).decode())
        self.assertLess(np.abs((back - lm) * hp.W).max(), 1 / 32)


# ------------------------------------------------------------------------------------- the C side
def _lib():
    try:
        from hil_twin import build_host_lib
        return ctypes.CDLL(str(build_host_lib()))
    except Exception as exc:   # no compiler / Windows
        raise unittest.SkipTest(f"libhil_host unavailable: {exc}")


class Header(ctypes.Structure):
    _fields_ = [("seq", ctypes.c_uint32), ("t_us", ctypes.c_int64), ("codec", ctypes.c_int), ("len", ctypes.c_uint32),
                ("crc", ctypes.c_uint32), ("chunk", ctypes.c_uint32)]


class TestCProto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = L = _lib()
        L.hil_parse_header.argtypes = [ctypes.c_char_p, ctypes.POINTER(Header)]
        L.hil_filter_sub16.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.hil_unfilter_sub16.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.hil_crc32_soft.restype = ctypes.c_uint32
        L.hil_crc32_soft.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
        L.hil_codec_from_name.argtypes = [ctypes.c_char_p]

    def parse(self, line: bytes):
        h = Header()
        rc = self.lib.hil_parse_header(line, ctypes.byref(h))
        return None if rc else (h.seq, h.t_us, h.codec, h.len, h.crc, h.chunk)

    def test_parse_python_header(self):
        p = bytes(range(256)) * 3
        line = hp.header_line(4294967295, 9_000_000_000_123, "jpeg", p, 512).strip()
        self.assertEqual(self.parse(line), (4294967295, 9_000_000_000_123, 2, len(p), zlib.crc32(p), 512))
        self.assertEqual(self.parse(b"hilf 3 0 raw 614400 deadbeef"), (3, 0, 0, 614400, 0xDEADBEEF, 0))
        self.assertEqual(self.parse(b"hilf 3 0 zlib 10 0000000a \r"), (3, 0, 1, 10, 10, 0))

    def test_parse_rejects(self):
        for bad in (b"hilf", b"hilf 1 2 raw 3", b"hilf -1 2 raw 3 0", b"hilf 1 2 png 3 0", b"hilf 1 2 raw 3 xyz",
                    b"hilf 1 2 raw 3 0 4 5", b"hilf 4294967296 0 raw 1 0", b"hilx 1 2 raw 3 0", b"hilf 1 2 raw 3 123456789",
                    b"hil 1 2 raw 3 0", b"hilf 1 2 raw +3 0"):
            self.assertIsNone(self.parse(bad), bad)

    def test_codec_names(self):
        for i, n in enumerate(hp.CODECS):
            self.assertEqual(self.lib.hil_codec_from_name(n.encode()), i)
        self.assertEqual(self.lib.hil_codec_from_name(b"png"), -1)

    def test_filter_parity(self):
        f = hp.rgb_to_rgb565_be(synthetic_rgb(6))
        buf = np.ascontiguousarray(f.copy())
        self.lib.hil_filter_sub16(buf.ctypes.data, hp.W, hp.H)
        np.testing.assert_array_equal(buf, hp.filter_sub16(f))
        self.lib.hil_unfilter_sub16(buf.ctypes.data, hp.W, hp.H)
        np.testing.assert_array_equal(buf, f)
        # the device's decode path: zlib (Python) -> unfilter (C)
        z = np.frombuffer(zlib.decompress(hp.encode("zlib", synthetic_rgb(7))), np.uint8).copy()
        self.lib.hil_unfilter_sub16(z.ctypes.data, hp.W, hp.H)
        np.testing.assert_array_equal(z.reshape(hp.H, hp.W, 2), hp.rgb_to_rgb565_be(synthetic_rgb(7)))

    def test_crc(self):
        data = np.random.default_rng(1).integers(0, 256, 10007, dtype=np.uint8)
        self.assertEqual(self.lib.hil_crc32_soft(0, data.ctypes.data, len(data)), zlib.crc32(data.tobytes()))
        part = self.lib.hil_crc32_soft(0, data.ctypes.data, 5000)
        self.assertEqual(self.lib.hil_crc32_soft(part, data[5000:].ctypes.data, len(data) - 5000), zlib.crc32(data.tobytes()))


class TestHostBackend(unittest.TestCase):
    """hil_host.c: the device's back end on real LBW landmarks -> the device's result line."""

    @classmethod
    def setUpClass(cls):
        _lib()
        from hil_twin import HostBackend
        cls.HostBackend = HostBackend

    def test_result_lines(self):
        z = np.load(ROOT / "tests/data/lbw_frames_200.npz") if (ROOT / "tests/data/lbw_frames_200.npz").is_file() else None
        if z is None:
            self.skipTest("tests/data/lbw_frames_200.npz missing")
        back = self.HostBackend(1.1614, width=800, height=800)
        # the image-quality statistics main.cpp feeds the engine: a mid-grey frame reads ~128 (RGB565 truncation), flat
        grey = hp.rgb_to_rgb565_be(np.full((800, 800, 3), 130, np.uint8))
        luma, sharp, scene = back.image_quality(grey, z["landmarks"][0].astype(np.float32))
        self.assertAlmostEqual(luma, 128.0, delta=2.0)
        self.assertAlmostEqual(sharp, 0.0, delta=1e-3)
        self.assertAlmostEqual(scene, luma, delta=1e-3)                  # the whole frame's luma (flat: the same)
        half = np.full((800, 800, 3), 130, np.uint8)
        half[:, :400] = 10                                               # the face box (centre) half dark: the whole frame
        luma2, _, scene2 = back.image_quality(hp.rgb_to_rgb565_be(half), z["landmarks"][0].astype(np.float32))
        self.assertAlmostEqual(scene2, 0.5 * (luma + back.image_quality(hp.rgb_to_rgb565_be(np.full((800, 800, 3), 10, np.uint8)), None)[0]),
                               delta=2.0)
        self.assertEqual(back.image_quality(grey, None)[2], back.image_quality(grey, None)[0])   # no face: the same statistic
        lines = []
        for k in range(len(z["landmarks"])):
            lm = z["landmarks"][k].astype(np.float32)
            face = bool(np.abs(lm[33, :2] - lm[263, :2]).sum() > 1e-6)
            # landmarks only (the fixture has no images): no eye crops, so no egaze gaze and no behaviour run
            r = back.step(k, 0.2 * k, {"face": int(face), "tracked": int(k > 0), "ran_detector": int(k == 0), "presence": 0.95,
                                       "landmarks": lm if face else None, "closed_p": [0.1, 0.7]}, 120.0, 300.0)   # a well-lit, sharp face box
            lines.append(r)
        self.assertEqual([r["seq"] for r in lines], list(range(len(lines))))
        self.assertTrue(all(r["gv"] is None and r["gaze_ran"] == 0 for r in lines))
        for key in ("q", "zone", "cal", "calp", "open", "closed", "sound", "ev", "evt", "ms", "hrel", "head", "g", "cp", "bhv"):
            self.assertIn(key, lines[-1])
        rf = next(r for r in lines if r["face"])
        self.assertEqual(rf["cp"], [0.1, 0.7])                   # the eye model's P(closed) passes through (4 decimals)
        self.assertEqual(rf["bhv"], [0, None, 0])                # no frame: the behaviour model never ran
        r0 = next(r for r in lines if r.get("lm"))
        lm0 = hp.decode_landmarks(r0["lm"], 800, 800)
        np.testing.assert_allclose(lm0[:, :2], z["landmarks"][r0["seq"]][:, :2], atol=1 / 32 / 800 + 1e-9)
        self.assertGreater(sum(r["q"] in ("TRACKING", "HEAD_ONLY") for r in lines), 150)   # many sessions: no calibration
        back.reset()
        r = back.step(0, 0.0, {"face": 0, "tracked": 0, "ran_detector": 1, "presence": 0.0, "landmarks": None}, 0.0, 0.0)
        self.assertEqual(r["face"], 0)
        self.assertIsNone(r["gv"])
        self.assertEqual(r["cp"], [None, None])
        self.assertEqual(r["q"], "LOST")


# ------------------------------------------------------------------------------------- the mock device
def mock_run(n: int, codec: str = "zlib", faults: hp.Faults | None = None, chunk: int = 0, ack_timeout: float = 5.0, start: bool = True):
    dev_end, host_end = hp.pipe_pair()
    mock = hp.MockDevice(dev_end, hp.fake_processor, faults)
    link = hp.Link(host_end)
    client = hp.HilClient(link, ack_timeout=ack_timeout, chunk=chunk)
    frames = [synthetic_rgb(i % 3) for i in range(n)]
    acks = []
    try:
        if start:
            client.start()
        for i, rgb in enumerate(frames):
            acks.append(client.send(i, 200_000 * i, codec, hp.encode(codec, rgb)))
        end = time.monotonic() + 5
        while len(link.results) < n and time.monotonic() < end:
            time.sleep(0.02)
        stop = client.stop()
    finally:
        link.close()
        mock.close()
    return frames, acks, link, client, mock, stop


class TestMockRoundTrip(unittest.TestCase):
    def test_codecs(self):
        for codec in hp.CODECS:
            frames, acks, link, client, mock, stop = mock_run(6, codec)
            self.assertEqual([r["seq"] for r in link.results], list(range(6)), codec)
            self.assertEqual([round(r["t"], 3) for r in link.results], [round(0.2 * i, 3) for i in range(6)])
            self.assertEqual(mock.engine_resets, 1)
            self.assertEqual(stop["accepted"], 6)
            if codec != "jpeg":
                for rgb, a in zip(frames, acks):
                    self.assertEqual(a["img_crc"], f"{hp.crc32(hp.rgb_to_rgb565_be(rgb).tobytes()):08x}")

    def test_faults_recovered(self):
        f = hp.Faults(drop_bytes=0.25, corrupt=0.25, lose_ack=0.2, seed=3)
        frames, acks, link, client, mock, stop = mock_run(16, "zlib", f, ack_timeout=1.0)
        self.assertEqual([s for s, _, _ in mock.received], list(range(16)))   # each frame accepted once, in order
        self.assertEqual(sorted(r["seq"] for r in link.results), list(range(16)))
        self.assertGreater(client.stats.retries, 0)
        self.assertGreater(client.stats.naks.get("crc", 0) + client.stats.naks.get("timeout", 0), 0)
        self.assertGreater(client.stats.resumes, 0)

    def test_ring_overflow_falls_back_to_chunks(self):
        f = hp.Faults(ring_bytes=4096)
        frames, acks, link, client, mock, stop = mock_run(4, "zlib", f)
        self.assertTrue(client.stats.chunked)
        self.assertEqual([s for s, _, _ in mock.received], list(range(4)))

    def test_chunked(self):
        frames, acks, link, client, mock, stop = mock_run(3, "raw", chunk=65536)
        self.assertEqual(stop["accepted"], 3)

    def test_refusals(self):
        dev_end, host_end = hp.pipe_pair()
        mock = hp.MockDevice(dev_end)
        link = hp.Link(host_end)
        client = hp.HilClient(link, ack_timeout=2.0)
        p = hp.encode("zlib", synthetic_rgb(0))
        try:
            with self.assertRaises(hp.HilError):   # not started
                client.send(0, 0, "zlib", p)
            client.start()
            client.send(0, 1000, "zlib", p)
            with self.assertRaises(hp.HilError):   # time must increase
                client.send(1, 1000, "zlib", p)
            with self.assertRaises(hp.HilError):   # seq gap
                client.send(5, 9000, "zlib", p)
            a = client.send(0, 1000, "zlib", p)    # a resend of the last frame: acknowledged, not queued twice
            self.assertEqual(a.get("dup"), 1)
            client.send(1, 2000, "zlib", p)
            self.assertEqual(client.status()["next_seq"], 2)
        finally:
            link.close()
            mock.close()
        self.assertEqual([s for s, _, _ in mock.received], [0, 1])


# ------------------------------------------------------------------------------------- frames, summary, parity, CLI
class TestFrames(unittest.TestCase):
    def test_focal_geometry(self):
        g = hf.make_geometry("focal", 800, 800, hf.LBW_FOCAL, hf.DEVICE_FOCAL)
        self.assertEqual(g.size, (424, 424))
        self.assertAlmostEqual(g.focal_scale, hf.DEVICE_FOCAL, delta=0.002)
        c = g.to_canvas(np.array([[0.5 - 0.5 / 800, 0.5 - 0.5 / 800, 0.0]]))   # the source's centre pixel boundary
        self.assertAlmostEqual(c[0, 0] * hp.W, hp.W / 2 - 0.5, delta=0.3)
        canvas = hf.place(np.full((800, 800, 3), 200, np.uint8), g)
        self.assertEqual(canvas.shape, (480, 640, 3))
        self.assertEqual(int(canvas[240, 320, 0]), 200)
        self.assertEqual(int(canvas[240, 50, 0]), 0)

    def test_roi_geometry_centres_face(self):
        g = hf.make_geometry("roi", 800, 800, hf.LBW_FOCAL, scale=0.9, centre=(300.0, 500.0))
        c = g.to_canvas(np.array([[300.5 / 800, 500.5 / 800, 0.0]]))   # pixel coordinate 300 -> normalized (300 + 0.5) / 800
        self.assertAlmostEqual(c[0, 0] * hp.W, hp.W / 2, delta=1.0)
        self.assertAlmostEqual(c[0, 1] * hp.H, hp.H / 2, delta=1.0)

    def test_image_folder(self):
        import cv2

        d = Path(tempfile.mkdtemp())
        try:
            for i in range(3):
                cv2.imwrite(str(d / f"{i:03d}.png"), synthetic_rgb(i, 320, 240))
            src = hf.open_source(str(d), fps=4.0)
            self.assertEqual(len(src), 3)
            self.assertEqual([m.t for m in src.metas], [0.0, 0.25, 0.5])
            self.assertEqual(src.canvas(1).shape, (480, 640, 3))
            self.assertEqual(src.geometry.size, (640, 480))
        finally:
            shutil.rmtree(d)


def fake_rows(n: int = 300, offset=(3.0, -2.0), cal_at: int = 50) -> list[dict]:
    import hil_replay as hr

    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        ly, lp = float(rng.normal(0, 4)), float(rng.normal(-5, 3))
        py, pp = ly + offset[0] + float(rng.normal(0, 1)), lp + offset[1] + float(rng.normal(0, 1))
        evt = [["CALIBRATED", 0.2 * i, 0.2 * i, 0, 0, ""]] if i == cal_at else []
        if i == 200:
            evt.append(["LONG_GLANCE", 0.2 * i, 0.2 * i - 3.0, 2, 1, "OTHER"])
        rows.append({"seq": i, "t": 0.2 * i, "label_v": hr.vec(ly, lp).tolist(), "label": [ly, lp],
                     "res": {"seq": i, "t": 0.2 * i, "face": 1, "pres": 0.9, "trk": 1, "det": 0, "q": "TRACKING", "gv": hr.vec(py, pp).tolist(),
                             "g": [py, pp], "hrel": [0.0, 0.0], "cal": "CALIBRATED" if i >= cal_at else "NONE", "calp": 1.0, "r": 8.0,
                             "open": 1.0, "closed": 0, "sound": "warning" if i == 200 else "none", "ev": [e[0] for e in evt], "evt": evt,
                             "zone": "ROAD_CENTRE", "ms": {"face": 30.0}}})
    return rows


class TestSummary(unittest.TestCase):
    def test_summary(self):
        import hil_replay as hr

        rows = fake_rows()
        hr.finish_rows(rows)
        s = hr.summarize(rows)
        g = s["gaze_vs_label"]
        self.assertAlmostEqual(g["offset_yaw_pitch_deg"][0], 3.0, delta=0.3)
        self.assertGreater(g["raw_deg"]["mean"], 3.0)
        self.assertLess(g["after_offset_deg"]["mean"], 2.0)
        self.assertAlmostEqual(s["calibration"]["time_to_calibrated_s"], 10.0, delta=1e-6)
        self.assertEqual(s["audible"], {"LONG_GLANCE": 1})
        self.assertGreater(s["audible_per_hour"], 0)
        self.assertEqual(s["distraction_alerts"]["count"], 1)
        self.assertIn(s["distraction_alerts"]["alerts"][0]["class"], ("engine", "true_offroad", "label_uncertain"))

    def test_compare_identical(self):
        import hil_replay as hr

        d = Path(tempfile.mkdtemp())
        try:
            rows = fake_rows(50)
            hr.finish_rows(rows)
            for name in ("a", "b"):
                (d / name).mkdir()
                hr.write_outputs(d / name, rows)
            rep = hr.compare(d / "a", d / "b")
            self.assertEqual(rep["common"], 50)
            self.assertEqual(rep["face_agreement"], 1.0)
            self.assertEqual(rep["network_gaze_deg_diff"]["max"], 0.0)
            self.assertIsNone(rep["first_event_divergence_seq"])
        finally:
            shutil.rmtree(d)


class TestCliDryRun(unittest.TestCase):
    def test_dry_run_image_folder(self):
        import cv2

        import hil_replay as hr

        d = Path(tempfile.mkdtemp())
        try:
            (d / "img").mkdir()
            for i in range(5):
                cv2.imwrite(str(d / "img" / f"{i:03d}.png"), synthetic_rgb(i))
            rc = hr.main([str(d / "img"), "--dry-run", "--out", str(d / "out"), "--settle", "5", "--faults", "corrupt=0.3,seed=2"])
            self.assertEqual(rc, 0)
            s = json.loads((d / "out" / "summary.json").read_text())
            self.assertEqual(s["results"], 5)
            self.assertEqual(s["decoded_frame_crc_mismatch"], 0)
            self.assertEqual(len((d / "out" / "frames.csv").read_text().strip().splitlines()), 6)
        finally:
            shutil.rmtree(d)


class TestResume(unittest.TestCase):
    def test_interrupted_run_resumes(self):
        import argparse

        import cv2

        import hil_replay as hr

        d = Path(tempfile.mkdtemp())
        dev_end, host_end = hp.pipe_pair()
        mock = hp.MockDevice(dev_end)
        try:
            (d / "img").mkdir()
            for i in range(10):
                cv2.imwrite(str(d / "img" / f"{i:03d}.png"), synthetic_rgb(i))
            base = dict(echo_log=False, ack_timeout=5.0, chunk=0, mute=False, out=d / "out", codec="zlib", jpeg_quality=95, jpeg_420=False,
                        settle=5.0)
            (d / "out").mkdir()
            # the first 6 frames, the replay left active (as after a crash of the PC side)
            rows, info = hr.run_link(argparse.Namespace(**base, resume=False, keep_active=True), hf.open_source(str(d / "img"), count=6), host_end)
            hr.finish_rows(rows)
            hr.write_outputs(d / "out", rows)
            self.assertEqual(len(rows), 6)
            rows, info = hr.run_link(argparse.Namespace(**base, resume=True, keep_active=False), hf.open_source(str(d / "img")), host_end)
            self.assertEqual(info["first_seq"], 6)
            self.assertEqual([r["seq"] for r in rows], list(range(10)))
            self.assertTrue(all(r.get("res") for r in rows))
            self.assertEqual([s for s, _, _ in mock.received], list(range(10)))
            self.assertEqual(mock.engine_resets, 1)   # one replay, one engine reset
        finally:
            mock.close()
            shutil.rmtree(d)


class TestTwin(unittest.TestCase):
    """The host twin on the firmware's stored test frame (a held-out LBW driver at the mount's size)."""

    def test_bench_frame(self):
        try:
            import ai_edge_litert  # noqa: F401
            _lib()
            from hil_twin import TwinDevice
        except (ImportError, unittest.SkipTest) as exc:
            self.skipTest(f"twin unavailable: {exc}")
        frame = np.fromfile(ROOT / "firmware/xiao_esp32s3_sense/models/bench_face.rgb565", np.uint8).reshape(480, 640, 2)
        twin = TwinDevice(hf.DEVICE_FOCAL)                       # device.gaze_every_n's default: the gaze network on every 2nd frame
        r0 = twin(frame, {"seq": 0, "t": 0.0, "first": 1})
        r1 = twin(frame, {"seq": 1, "t": 0.2, "first": 0})
        r2 = twin(frame, {"seq": 2, "t": 0.4, "first": 0})
        self.assertEqual((r0["face"], r0["det"], r0["trk"]), (1, 1, 0))
        self.assertEqual((r1["face"], r1["det"], r1["trk"]), (1, 0, 1))
        self.assertEqual([r["gaze_ran"] for r in (r0, r1, r2)], [1, 0, 1])   # frames 0, 2, ... from the replay's first
        self.assertIsNone(r1["gv"])                              # in between: the last gaze, held by the front end
        self.assertTrue(all(math.isfinite(v) for v in r1["g"]), r1["g"])
        self.assertIsNotNone(r2["gv"])                           # egaze on the eye model's crops (tracked)
        self.assertAlmostEqual(float(np.linalg.norm(r2["gv"])), 1.0, places=3)
        self.assertTrue(all(0.0 <= p < 0.2 for p in r1["cp"]), r1["cp"])   # eyes open: low P(closed)
        self.assertEqual(r0["bhv"][0], 1)                        # the phone-at-ear model's first run (frame 0) ...
        self.assertLess(r0["bhv"][1], 32)                        # ... below the strict margin (the device: 12 on this frame)
        self.assertEqual(r1["bhv"], [0, None, 0])                # next run 0.8 s later
        lm = hp.decode_landmarks(r1["lm"])
        box = (lm[:, 0].max() - lm[:, 0].min()) * hp.W
        self.assertTrue(120 < box < 300, box)


if __name__ == "__main__":
    unittest.main()
