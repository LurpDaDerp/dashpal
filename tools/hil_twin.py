#!/usr/bin/env python3
"""Host twin of the firmware's frame path for the hardware-in-the-loop replay.

* ``TwinPipeline``: main/pipeline.cc in Python - the BlazeFace int8 detector only to acquire a face
  (dms.mcu_pipeline, MediaPipe's pre / post-processing), the tracking ROI from the previous
  landmarks, the compact int8 face model (LiteRT) on the dms.compact_pipeline crop (bit-identical to
  main/glue/mp_compact.c), presence >= 0.5, the eye model on both eye crops replacing the lid / iris
  points, one re-detection on the same frame when tracking is lost.  The models are the ones the
  firmware ships (firmware/xiao_esp32s3_sense/models: *.tflite + *.norm).
* ``HostBackend``: the device's own C after the landmarks (firmware/host/hil_host.c built as
  libhil_host.so): the compact gaze network (gazec), the front end, dms-core and the result line
  formatter - so a host run prints exactly the device's {"hil":"r",...} lines.

LiteRT's int8 kernels are not ESP-NN's: the landmarks agree with the device to a fraction of a
pixel, not bit for bit; everything downstream is the same C.  Needs Linux (WSL) with ai_edge_litert
and a C compiler (cmake from ~/.espressif is found automatically).
"""

from __future__ import annotations

import ctypes
import glob
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dms import compact_pipeline as cp  # noqa: E402
from hil_proto import rgb565_be_to_rgb  # noqa: E402

MODELS = ROOT / "firmware/xiao_esp32s3_sense/models"
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
FW_MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
CORE = ROOT / "firmware/components/dms_core"
PRESENCE_MIN = 0.5
SCORE_CLIP = 100.0


# ------------------------------------------------------------------------------------- the C library
def _find_cmake() -> str | None:
    found = shutil.which("cmake")
    if found:
        return found
    candidates = sorted(glob.glob(str(Path.home() / ".espressif/tools/cmake/*/bin/cmake")))
    return candidates[-1] if candidates else None


def build_host_lib() -> Path:
    """firmware/host/build/libhil_host.so, rebuilt when a source is newer."""
    lib = BUILD / "libhil_host.so"
    srcs = [HOST / "hil_host.c", HOST / "CMakeLists.txt", FW_MAIN / "hil_proto.c", FW_MAIN / "hil_proto.h", FW_MAIN / "image_quality.c",
            *(CORE / "src").glob("*.[ch]"), *(CORE / "include").glob("*.h")]
    if lib.is_file() and lib.stat().st_mtime >= max(s.stat().st_mtime for s in srcs):
        return lib
    if sys.platform.startswith("win"):
        raise RuntimeError("the host twin's C library builds on Linux: run the --host mode in WSL")
    BUILD.mkdir(parents=True, exist_ok=True)
    cmake = _find_cmake()
    if cmake:
        subprocess.run([cmake, "-S", str(HOST), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([cmake, "--build", str(BUILD), "--target", "hil_host"], check=True, stdout=subprocess.DEVNULL)
    else:
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("no cmake and no C compiler: cannot build libhil_host")
        subprocess.run([cc, "-O2", "-std=gnu99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", f"-I{CORE / 'include'}", f"-I{FW_MAIN}",
                        str(HOST / "hil_host.c"), str(FW_MAIN / "hil_proto.c"), str(FW_MAIN / "image_quality.c"),
                        *[str(s) for s in (CORE / "src").glob("*.c")], "-lm", "-o", str(lib)], check=True)
    return lib


class HostBackend:
    """The device's back end (hil_host.c) through ctypes."""

    def __init__(self, focal_scale: float, overrides: dict[str, float] | None = None, weights: Path = MODELS / "gazec_weights.bin",
                 width: int = 640, height: int = 480, lib: Path | None = None):
        self.lib = L = ctypes.CDLL(str(lib or build_host_lib()))
        L.hil_host_sizeof.restype = ctypes.c_size_t
        L.hil_host_init.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                    ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        L.hil_host_reset.argtypes = [ctypes.c_void_p]
        L.hil_host_free.argtypes = [ctypes.c_void_p]
        L.hil_host_image_quality.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                             ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
        L.hil_host_step.restype = ctypes.c_char_p
        L.hil_host_step.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                                    ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        self.width, self.height = width, height
        self.h = ctypes.create_string_buffer(L.hil_host_sizeof())
        items = sorted((overrides or {}).items())
        keys = (ctypes.c_char_p * max(1, len(items)))(*[k.encode() for k, _ in items])
        vals = (ctypes.c_double * max(1, len(items)))(*[float(v) for _, v in items])
        rc = L.hil_host_init(self.h, str(weights).encode(), width, height, focal_scale, keys, vals, len(items))
        if rc != 0:
            raise RuntimeError(f"hil_host_init failed ({rc}): weights {weights}, overrides {items}")
        self.focal_scale = focal_scale

    def reset(self) -> None:
        self.lib.hil_host_reset(self.h)

    def image_quality(self, frame: np.ndarray, landmarks: np.ndarray | None) -> tuple[float, float]:
        f = np.ascontiguousarray(frame)
        lm = None if landmarks is None else np.ascontiguousarray(landmarks, dtype=np.float32)
        luma, sharp = ctypes.c_float(), ctypes.c_float()
        self.lib.hil_host_image_quality(f.ctypes.data, self.width, self.height, None if lm is None else lm.ctypes.data,
                                        ctypes.byref(luma), ctypes.byref(sharp))
        return luma.value, sharp.value

    def step(self, seq: int, t: float, res: dict, luma: float, sharp: float, want_gaze: bool = True, send_landmarks: bool = True,
             ms_rx: float = 0.0, ms_dec: float = 0.0) -> dict:
        lm = res.get("landmarks")
        lm32 = None if lm is None else np.ascontiguousarray(lm, dtype=np.float32)
        line = self.lib.hil_host_step(self.h, seq, t, int(res["face"]), int(res["tracked"]), int(res["ran_detector"]), float(res["presence"]),
                                      None if lm32 is None else lm32.ctypes.data, luma, sharp, int(want_gaze), int(send_landmarks), ms_rx, ms_dec)
        if not line:
            raise RuntimeError("hil_format_result overflow")
        return json.loads(line)


# ------------------------------------------------------------------------------------- the landmarks
class CompactModel:
    """An int8 compact model as the firmware runs it (tflm_models.cc): s2d int8 input, outputs
    de-quantized, the first n_norm de-normalized with <stem>.norm (float32 mean[n], std[n])."""

    def __init__(self, stem: str, models: Path = MODELS):
        from ai_edge_litert.interpreter import Interpreter, OpResolverType

        self.it = Interpreter(model_path=str(models / f"{stem}.tflite"),
                              experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        norm = np.fromfile(models / f"{stem}.norm", "<f4").astype(np.float64)
        n = len(norm) // 2
        self.mean, self.std = norm[:n], norm[n:]
        self.scale, self.zp = self.out["quantization"]
        self.s2d = int(round(math.sqrt(int(self.inp["shape"][3]) / 3)))
        self.size = int(self.inp["shape"][1]) * self.s2d

    def run(self, x: np.ndarray) -> np.ndarray:
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        y = (self.it.get_tensor(self.out["index"]).reshape(-1).astype(np.float64) - self.zp) * self.scale
        k = len(self.mean)
        return np.concatenate([y[:k] * self.std + self.mean, y[k:]])


def _sigmoid_clipped(v: float) -> float:
    v = max(-SCORE_CLIP, min(SCORE_CLIP, v))
    return 1.0 / (1.0 + math.exp(-v))


class TwinPipeline:
    """main/pipeline.cc pipeline_process on (H, W, 2) big-endian RGB565 frames."""

    def __init__(self, models: Path = MODELS, redetect_every: int = 0):
        from dms.mcu_pipeline import LiteRtBackend, McuFacePipeline

        self.face = CompactModel("face_landmarks_compact", models)
        self.eye = CompactModel("eye_landmarks_compact", models)
        self.detector = McuFacePipeline(LiteRtBackend(models / "face_detector_int8.tflite"), None)
        self.redetect_every = redetect_every
        self.reset()

    def reset(self) -> None:
        self.prev: np.ndarray | None = None
        self.since_detect = 0

    def _landmarks(self, img: np.ndarray, roi) -> tuple[np.ndarray | None, float]:
        h, w = img.shape[:2]
        fr = cp.Rect(roi.cx, roi.cy, roi.w, roi.h, roi.rotation, False)
        fs = self.face.size
        y = self.face.run(cp.space_to_depth_int8(cp.crop(img, fr, fs, fs), self.face.s2d))
        presence = _sigmoid_clipped(float(y[478 * 3]))
        if presence < PRESENCE_MIN:
            return None, presence
        lm = cp.project_face(y[: 478 * 3].reshape(478, 3), fr, w, h, fs)
        rects = cp.eye_rects(lm, w, h)
        eyes = [self.eye.run(cp.space_to_depth_int8(cp.crop(img, er, cp.EYE_W, cp.EYE_H), self.eye.s2d))[:42].reshape(21, 2) for er in rects]
        return cp.merge_eyes(lm, eyes, rects, w, h), presence

    def process(self, frame: np.ndarray) -> dict:
        from dms.mcu_pipeline import detection_to_roi, landmarks_to_roi

        img = rgb565_be_to_rgb(frame)
        h, w = img.shape[:2]
        out = {"face": 0, "presence": 0.0, "tracked": 0, "ran_detector": 0, "landmarks": None}
        stale = self.redetect_every > 0 and self.since_detect >= self.redetect_every
        for attempt in (1, 2):
            if self.prev is not None and not stale:
                roi, tracked = landmarks_to_roi(self.prev, w, h), 1
                self.since_detect += 1
            else:
                out["ran_detector"] = 1
                self.since_detect = 0
                det, _ = self.detector.detect(img)
                if det is None:
                    self.prev = None
                    return out
                roi, tracked = detection_to_roi(det, w, h), 0
            lm, presence = self._landmarks(img, roi)
            out["presence"], out["tracked"], out["roi"] = presence, tracked, roi
            if lm is None:
                self.prev = None
                if tracked and attempt == 1:
                    stale = True   # tracking lost: MediaPipe re-runs the detector on the same frame
                    continue
                return out
            self.prev = lm
            out["face"], out["landmarks"] = 1, lm
            return out
        return out


class TwinDevice:
    """Pipeline + back end: one frame -> the device's result dict (MockDevice processor)."""

    def __init__(self, focal_scale: float, overrides: dict[str, float] | None = None, gaze_every_n: int = 1, send_landmarks: bool = True):
        self.pipe = TwinPipeline()
        self.back = HostBackend(focal_scale, overrides)
        self.gaze_every_n = max(1, gaze_every_n)
        self.send_landmarks = send_landmarks
        self.n = 0

    def __call__(self, frame: np.ndarray, info: dict) -> dict:
        if info.get("first"):
            self.pipe.reset()
            self.back.reset()
            self.n = 0
        res = self.pipe.process(frame)
        luma, sharp = self.back.image_quality(frame, res["landmarks"] if res["face"] else None)
        want = bool(res["face"]) and (self.gaze_every_n <= 1 or self.n % self.gaze_every_n == 0)
        self.n += 1
        r = self.back.step(int(info["seq"]), float(info["t"]), res, luma, sharp, want, self.send_landmarks,
                           float(info.get("rx_ms", 0.0)), float(info.get("dec_ms", 0.0)))
        for k in ("hil", "seq", "t"):
            r.pop(k, None)
        return r
