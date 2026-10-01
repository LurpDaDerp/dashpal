"""Parity of the portable C core (firmware/components/dms_core) with the Python reference
and the ONNX graph: the gaze network on the export parity fixture, the landmark front end
on real Look Both Ways frames, and the whole C pipeline against onnxruntime.

Builds ``firmware/host/build/libdms_core.so`` on first use (CMake if available — the
ESP-IDF tools' cmake is found automatically — otherwise plain ``cc``)."""

from __future__ import annotations

import ctypes
import glob
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CORE = ROOT / "firmware/components/dms_core"
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
MODELS = ROOT / "models"
WEIGHTS = ROOT / "firmware/xiao_esp32s3_sense/models"
LBW_DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
LBW_FRAMES = ROOT / "tests/data/lbw_frames_200.npz"
LBW_FOCAL = 1.1614
LBW_SIDE = 800
N = 478


def _find_cmake() -> str | None:
    found = shutil.which("cmake")
    if found:
        return found
    candidates = sorted(glob.glob(str(Path.home() / ".espressif/tools/cmake/*/bin/cmake")))
    return candidates[-1] if candidates else None


def build_library() -> Path:
    """Build (if stale) and return the shared library path."""

    lib = BUILD / "libdms_core.so"
    sources = sorted((CORE / "src").glob("*.c")) + sorted((CORE / "include").glob("*.h"))
    if lib.is_file() and lib.stat().st_mtime >= max(s.stat().st_mtime for s in sources):
        return lib
    BUILD.mkdir(parents=True, exist_ok=True)
    cmake = _find_cmake()
    if cmake:
        subprocess.run([cmake, "-S", str(HOST), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([cmake, "--build", str(BUILD)], check=True, stdout=subprocess.DEVNULL)
    else:
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise unittest.SkipTest("no C compiler")
        subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", f"-I{CORE / 'include'}",
                        *[str(s) for s in (CORE / "src").glob("*.c")], "-lm", "-o", str(lib)], check=True)
    return lib


class GazeInputs(ctypes.Structure):
    _fields_ = [
        ("cloud", ctypes.c_float * (N * 3)),
        ("context", ctypes.c_float * 3),
        ("validity", ctypes.c_float * N),
        ("stats", ctypes.c_float * 4),
        ("iris_x_in_eye", ctypes.c_float),
        ("ear_right", ctypes.c_float),
        ("ear_left", ctypes.c_float),
        ("mar", ctypes.c_float),
        ("vis_right", ctypes.c_float),
        ("vis_left", ctypes.c_float),
        ("eye_center_x", ctypes.c_float),
        ("eye_center_y", ctypes.c_float),
        ("iod", ctypes.c_float),
        ("in_frame_count", ctypes.c_int),
    ]


class Core:
    """ctypes wrapper of libdms_core."""

    def __init__(self) -> None:
        self.lib = ctypes.CDLL(str(build_library()))
        lib = self.lib
        lib.gazenet_sizeof.restype = ctypes.c_size_t
        lib.gazenet_workspace_bytes.restype = ctypes.c_size_t
        lib.gazenet_workspace_bytes.argtypes = [ctypes.c_int]
        lib.gazenet_init.restype = ctypes.c_int
        lib.gazenet_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.gazenet_run.restype = ctypes.c_int
        lib.gazenet_run.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 5
        lib.gazenet_mac_count.restype = ctypes.c_uint32
        lib.gaze_inputs_compute.restype = ctypes.c_int
        lib.gaze_inputs_compute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        lib.gaze_inputs_full_context.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.head_direction_from_rotation.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    class Net:
        def __init__(self, core: "Core", blob_path: Path, kv_mode: int) -> None:
            self.lib = core.lib
            self.blob = np.frombuffer(blob_path.read_bytes(), dtype=np.uint8).copy()  # writable, aligned copy
            self.ctx = ctypes.create_string_buffer(int(self.lib.gazenet_sizeof()))
            self.workspace_bytes = int(self.lib.gazenet_workspace_bytes(kv_mode))
            self.workspace = np.zeros(self.workspace_bytes + 64, dtype=np.uint8)
            rc = self.lib.gazenet_init(self.ctx, self.blob.ctypes.data, self.blob.nbytes, self.workspace.ctypes.data, self.workspace.nbytes, kv_mode)
            if rc != 0:
                raise RuntimeError(f"gazenet_init failed: {rc}")

        def run(self, cloud: np.ndarray, context: np.ndarray, validity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            c = np.ascontiguousarray(cloud, dtype=np.float32).reshape(N * 3)
            x = np.ascontiguousarray(context, dtype=np.float32).reshape(7)
            v = np.ascontiguousarray(validity, dtype=np.float32).reshape(N)
            gaze = np.zeros(3, dtype=np.float32)
            rot = np.zeros(9, dtype=np.float32)
            rc = self.lib.gazenet_run(self.ctx, c.ctypes.data, x.ctypes.data, v.ctypes.data, gaze.ctypes.data, rot.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"gazenet_run failed: {rc}")
            return gaze, rot.reshape(3, 3)

    def net(self, blob: Path, kv_mode: int) -> "Core.Net":
        return Core.Net(self, blob, kv_mode)

    def inputs(self, landmarks: np.ndarray, width: int, height: int, focal_scale: float) -> GazeInputs:
        lm = np.ascontiguousarray(landmarks, dtype=np.float32).reshape(N * 3)
        out = GazeInputs()
        rc = self.lib.gaze_inputs_compute(lm.ctypes.data, width, height, focal_scale, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError("gaze_inputs_compute failed")
        return out

    def head_direction(self, rotation: np.ndarray) -> np.ndarray:
        r = np.ascontiguousarray(rotation, dtype=np.float32).reshape(9)
        d = np.zeros(3, dtype=np.float32)
        self.lib.head_direction_from_rotation(r.ctypes.data, d.ctypes.data)
        return d


def angular_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between unit vectors in float64 via atan2(|a x b|, a . b) (arccos loses ~0.02 deg
    of resolution near zero in float32)."""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1)))


def lbw_frames() -> dict:
    """200 single-pass Look Both Ways frames (cached under tests/data, regenerated from the
    research archive when missing)."""

    if LBW_FRAMES.is_file():
        with np.load(LBW_FRAMES) as z:
            return {k: z[k] for k in z.files}
    if not LBW_DENSE.is_file():
        raise unittest.SkipTest("the Look Both Ways dense archive is not available")
    with np.load(LBW_DENSE, allow_pickle=False) as z:
        n = len(z["frame_ids"])
        idx = np.sort(np.random.default_rng(0).choice(n, 200, replace=False))
        landmarks = z["landmarks_direct"][idx]
        gaze = z["gaze_camera"][idx]
    LBW_FRAMES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LBW_FRAMES, landmarks=landmarks, gaze=gaze, index=idx)
    return {"landmarks": landmarks, "gaze": gaze, "index": idx}


def reference_iris_x(cloud: np.ndarray) -> float:
    """The lateral eye-in-head cue of docs/DESIGN.md 3.1: iris centre along the eye axis
    (outer -> inner corner) over the corner width, LEFT EYE SIGN FLIPPED, mean of both eyes;
    positive = irises displaced toward image right."""

    total = 0.0
    for (a, b), iris, sign in (((33, 133), 468, 1.0), ((263, 362), 473, -1.0)):
        u = cloud[b, :2] - cloud[a, :2]
        w = float(np.linalg.norm(u))
        centre = 0.5 * (cloud[a, :2] + cloud[b, :2])
        total += float(np.dot(cloud[iris, :2] - centre, u / w)) / w * sign
    return 0.5 * total


class TestGazeNetParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.core = Core()
        with np.load(MODELS / "gaze_direct.parity.npz") as z:
            cls.fixture = {k: z[k] for k in ("cloud", "context", "validity", "gaze", "rotation")}

    def _run_fixture(self, net: Core.Net) -> tuple[np.ndarray, np.ndarray]:
        f = self.fixture
        gaze = np.zeros_like(f["gaze"])
        rot = np.zeros_like(f["rotation"])
        for i in range(len(f["cloud"])):
            gaze[i], rot[i] = net.run(f["cloud"][i], f["context"][i], f["validity"][i])
        return gaze, rot

    def test_f32_blob_exact(self) -> None:
        net = self.core.net(WEIGHTS / "gazenet_weights_f32.bin", 0)
        gaze, rot = self._run_fixture(net)
        dg = float(np.abs(gaze - self.fixture["gaze"]).max())
        dr = float(np.abs(rot - self.fixture["rotation"]).max())
        print(f"\n[f32 blob, f32 KV] max |dgaze| {dg:.2e}, max |dR| {dr:.2e}, workspace {net.workspace_bytes:,} B")
        self.assertLess(dg, 2e-5)
        self.assertLess(dr, 2e-4)

    def test_f16_blob_angular(self) -> None:
        net = self.core.net(WEIGHTS / "gazenet_weights_f16.bin", 1)
        gaze, rot = self._run_fixture(net)
        ang = angular_deg(gaze, self.fixture["gaze"])
        dr = float(np.abs(rot - self.fixture["rotation"]).max())
        print(f"[f16 blob, f16 KV] angular error max {ang.max():.4f} deg (mean {ang.mean():.4f}), max |dR| {dr:.2e}, workspace {net.workspace_bytes:,} B")
        self.assertLess(float(ang.max()), 0.05)

    def test_f16_blob_f32_kv(self) -> None:
        net = self.core.net(WEIGHTS / "gazenet_weights_f16.bin", 0)
        gaze, _ = self._run_fixture(net)
        ang = angular_deg(gaze, self.fixture["gaze"])
        print(f"[f16 blob, f32 KV] angular error max {ang.max():.4f} deg")
        self.assertLess(float(ang.max()), 0.05)

    def test_f16_blob_bf16_kv(self) -> None:
        net = self.core.net(WEIGHTS / "gazenet_weights_f16.bin", 2)
        gaze, rot = self._run_fixture(net)
        ang = angular_deg(gaze, self.fixture["gaze"])
        dr = float(np.abs(rot - self.fixture["rotation"]).max())
        print(f"[f16 blob, bf16 KV] angular error max {ang.max():.4f} deg (mean {ang.mean():.4f}), max |dR| {dr:.2e}, workspace {net.workspace_bytes:,} B")
        self.assertLess(float(ang.max()), 0.05)

    def test_rejects_bad_blob(self) -> None:
        lib = self.core.lib
        blob = bytearray((WEIGHTS / "gazenet_weights_f16.bin").read_bytes())
        blob[0:4] = b"NOPE"
        buf = np.frombuffer(bytes(blob), dtype=np.uint8).copy()
        ctx = ctypes.create_string_buffer(int(lib.gazenet_sizeof()))
        ws = np.zeros(int(lib.gazenet_workspace_bytes(1)) + 64, dtype=np.uint8)
        self.assertEqual(lib.gazenet_init(ctx, buf.ctypes.data, buf.nbytes, ws.ctypes.data, ws.nbytes, 1), -1)
        good = np.frombuffer((WEIGHTS / "gazenet_weights_f16.bin").read_bytes(), dtype=np.uint8).copy()
        self.assertEqual(lib.gazenet_init(ctx, good.ctypes.data, good.nbytes, ws.ctypes.data, 1000, 1), -7)
        self.assertEqual(lib.gazenet_init(ctx, good.ctypes.data, 1000, ws.ctypes.data, ws.nbytes, 1), -4)

    def test_timing_and_macs(self) -> None:
        macs = int(self.core.lib.gazenet_mac_count())
        f = self.fixture
        for label, blob, kv in (("f32 weights / f32 KV", "f32", 0), ("f16 weights / f32 KV", "f16", 0), ("f16 weights / f16 KV", "f16", 1), ("f16 weights / bf16 KV", "f16", 2)):
            net = self.core.net(WEIGHTS / f"gazenet_weights_{blob}.bin", kv)
            net.run(f["cloud"][0], f["context"][0], f["validity"][0])
            t0 = time.perf_counter()
            n = 20
            for _ in range(n):
                net.run(f["cloud"][0], f["context"][0], f["validity"][0])
            ms = 1000.0 * (time.perf_counter() - t0) / n
            print(f"[timing {label}] {ms:.1f} ms per frame on the host (single thread), {macs / 1e6:.1f} M MACs -> {macs / ms / 1e6:.2f} GMAC/s")
        self.assertGreater(macs, 200_000_000)
        self.assertLess(macs, 260_000_000)


class TestGazeInputsParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.core = Core()
        cls.frames = lbw_frames()
        from dms import gaze_inputs as G

        cls.G = G

    def test_front_end_matches_python(self) -> None:
        G = self.G
        worst = {}
        for lm in self.frames["landmarks"]:
            lm = lm.astype(np.float64)
            out = self.core.inputs(lm, LBW_SIDE, LBW_SIDE, LBW_FOCAL)
            cloud = G.weak3d_cloud(lm, LBW_SIDE, LBW_SIDE)
            checks = {
                "cloud": (np.asarray(out.cloud).reshape(N, 3), cloud),
                "context": (np.asarray(out.context), G.camera_context(lm, LBW_SIDE, LBW_SIDE, LBW_FOCAL)),
                "validity": (np.asarray(out.validity), G.landmark_validity(lm)),
                "stats": (np.asarray(out.stats), G.row_statistics(cloud)),
                "ear": (np.asarray([out.ear_right, out.ear_left]), np.asarray(G.eye_aspect_ratios(cloud))),
                "mar": (np.asarray([out.mar]), np.asarray([G.mouth_aspect_ratio(cloud)])),
                "visibility": (np.asarray([out.vis_right, out.vis_left]), np.asarray(G.eye_visibility(cloud))),
                "iris_x (design 3.1 definition)": (np.asarray([out.iris_x_in_eye]), np.asarray([reference_iris_x(cloud)])),
            }
            center, iod = G.eye_center_and_iod(lm, LBW_SIDE, LBW_SIDE)
            checks["eye_center_iod"] = (np.asarray([out.eye_center_x, out.eye_center_y, out.iod]), np.asarray([center[0], center[1], iod]))
            for name, (c_val, py_val) in checks.items():
                diff = float(np.abs(np.asarray(c_val, dtype=np.float64) - np.asarray(py_val, dtype=np.float64)).max())
                worst[name] = max(worst.get(name, 0.0), diff)
            self.assertEqual(out.in_frame_count, int(G.landmark_validity(lm).sum()))
        print("\n[front end] max |C - Python| per quantity: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
        for name, diff in worst.items():
            self.assertLess(diff, 1e-5, name)

    def test_head_direction(self) -> None:
        from dms.util import head_direction

        rng = np.random.default_rng(1)
        for _ in range(20):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            w, x, y, z = q
            R = np.asarray([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            np.testing.assert_allclose(self.core.head_direction(R), head_direction(R), atol=1e-6)

    def test_full_pipeline_matches_onnx(self) -> None:
        import onnxruntime as ort

        G = self.G
        session = ort.InferenceSession(str(MODELS / "gaze_direct.onnx"), providers=["CPUExecutionProvider"])
        nets = {"f32/f32": self.core.net(WEIGHTS / "gazenet_weights_f32.bin", 0), "f16/f16": self.core.net(WEIGHTS / "gazenet_weights_f16.bin", 1),
                "f16/bf16": self.core.net(WEIGHTS / "gazenet_weights_f16.bin", 2)}
        ref, outs = [], {k: [] for k in nets}
        for lm in self.frames["landmarks"]:
            lm = lm.astype(np.float64)
            cloud = G.weak3d_cloud(lm, LBW_SIDE, LBW_SIDE)
            context = np.concatenate([G.camera_context(lm, LBW_SIDE, LBW_SIDE, LBW_FOCAL), G.row_statistics(cloud)]).astype(np.float32)
            validity = G.landmark_validity(lm)
            gaze, _ = session.run(None, {"cloud": cloud[None].astype(np.float32), "context": context[None], "validity": validity[None]})
            ref.append(gaze[0])
            c_in = self.core.inputs(lm, LBW_SIDE, LBW_SIDE, LBW_FOCAL)
            ctx7 = np.zeros(7, dtype=np.float32)
            self.core.lib.gaze_inputs_full_context(ctypes.byref(c_in), np.asarray(c_in.stats, dtype=np.float32).ctypes.data, ctx7.ctypes.data)
            for k, net in nets.items():
                g, _ = net.run(np.asarray(c_in.cloud), ctx7, np.asarray(c_in.validity))
                outs[k].append(g)
        ref = np.asarray(ref)
        for k in nets:
            got = np.asarray(outs[k])
            ang = angular_deg(got, ref)
            print(f"[pipeline {k} vs onnxruntime, 200 LBW frames] angular error max {ang.max():.4f} deg, mean {ang.mean():.5f}; max |dgaze| {np.abs(got - ref).max():.2e}")
            self.assertLess(float(ang.max()), 0.05)
        err = angular_deg(np.asarray(outs["f16/bf16"]), self.frames["gaze"] / np.linalg.norm(self.frames["gaze"], axis=1, keepdims=True))
        print(f"[sanity] C f16/bf16 pipeline vs LBW labels on these 200 single-pass frames: {err.mean():.2f} deg mean")


if __name__ == "__main__":
    unittest.main()
