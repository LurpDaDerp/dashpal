#!/usr/bin/env python3
"""Host twin of the firmware's frame path for the hardware-in-the-loop replay (firmware 3.1+).

* ``TwinPipeline``: main/pipeline.cc in Python - the compact int8 detector only to acquire a face
  (LiteRT on the 128-px letterbox crop in space-to-depth 4; the decode / NMS / ROI are the device's
  own C, det_compact.c + mp_glue.c), the tracking ROI from the previous landmarks, the compact int8
  face model (LiteRT) on the dms.compact_pipeline crop (bit-identical to main/glue/mp_compact.c),
  presence >= 0.5, the eye model on both eye crops replacing the lid / iris points and giving each
  eye's P(closed) (its output[42]: sigmoid(2 x out)), one re-detection on the same frame when
  tracking is lost.  The models are the ones the firmware ships (firmware/xiao_esp32s3_sense/models).
* ``HostBackend``: the device's own C around the back end's models (firmware/host/hil_host.c built
  as libhil_host.so): the egaze head on the gaze CNN's int8 embeddings (egaze_eye_int8.tflite runs
  in LiteRT on the eye model's very crops), the phone-at-ear model's schedule / crop / k-of-n rule
  (behavior_int8.tflite in LiteRT), the front end, dms-core and the result line formatter - so a
  host run prints exactly the device's {"hil":"r",...} lines.

LiteRT's int8 kernels are not ESP-NN's: the landmarks agree with the device to a fraction of a
pixel and an int8 output can differ by a step, not bit for bit; everything downstream is the same
C.  Needs Linux (WSL) with ai_edge_litert and a C compiler (cmake from ~/.espressif is found
automatically).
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
BEHAVIOR_MARGIN_Q = 32          # device.behavior_margin_q's default (app_config.h APP_BEHAVIOR_MARGIN_Q)
GAZE_EVERY_N = 2                # device.gaze_every_n's default (app_config.h APP_GAZE_EVERY_N_FRAMES)
HOST_C = ["hil_proto.c", "image_quality.c", "egaze.c", "glue/mp_glue.c", "glue/det_compact.c", "bhv_preproc.c", "bhv_rule.c"]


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
    srcs = [HOST / "hil_host.c", HOST / "CMakeLists.txt", *(FW_MAIN / s for s in HOST_C), *FW_MAIN.glob("*.h"), *(FW_MAIN / "glue").glob("*.h"),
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
        subprocess.run([cc, "-O2", "-std=gnu99", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fPIC", "-shared", f"-I{CORE / 'include'}",
                        f"-I{FW_MAIN}", f"-I{FW_MAIN / 'glue'}", str(HOST / "hil_host.c"), *[str(FW_MAIN / s) for s in HOST_C],
                        *[str(s) for s in (CORE / "src").glob("*.c")], "-lm", "-o", str(lib)], check=True)
    return lib


def _interpreter(path: Path):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    it = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    return it


class CompactModel:
    """An int8 compact model as the firmware runs it (tflm_models.cc): s2d int8 input, outputs
    de-quantized, the first n_norm de-normalized with <stem>.norm (float32 mean[n], std[n])."""

    def __init__(self, stem: str, models: Path = MODELS):
        self.it = _interpreter(models / f"{stem}.tflite")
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


class Int8Model:
    """An int8 model whose raw int8 output(s) the firmware uses (detector, gaze CNN, behaviour)."""

    def __init__(self, path: Path):
        self.it = _interpreter(path)
        self.inp = self.it.get_input_details()[0]
        self.outs = self.it.get_output_details()

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        self.it.set_tensor(self.inp["index"], x.reshape(self.inp["shape"]).astype(np.int8))
        self.it.invoke()
        return [self.it.get_tensor(o["index"]) for o in self.outs]


def _sigmoid_clipped(v: float) -> float:
    v = max(-SCORE_CLIP, min(SCORE_CLIP, v))
    return 1.0 / (1.0 + math.exp(-v))


def p_closed(out42: float) -> float:
    """tflm_models.cc eye_outputs: P(closed) = sigmoid(2 x output[42]) clipped at +-30, in float32."""
    z = np.float32(2.0) * np.float32(out42)
    z = np.float32(min(30.0, max(-30.0, float(z))))
    return float(np.float32(1.0) / (np.float32(1.0) + np.exp(-z, dtype=np.float32)))


class TwinPipeline:
    """main/pipeline.cc pipeline_process on (H, W, 2) big-endian RGB565 frames."""

    def __init__(self, models: Path = MODELS, redetect_every: int = 0, lib: ctypes.CDLL | None = None,
                 face_rule: tuple[float, float, float] | None = None):
        # pipeline_set_face_rule: quality.other_face_box, other_face_iod_ratio, other_face_accept_s (the defaults)
        if face_rule is None:
            from dms.config import QualityConfig
            q = QualityConfig()
            face_rule = (q.other_face_box, q.other_face_iod_ratio, q.other_face_accept_s)
        self.face_rule = tuple(float(v) for v in face_rule)
        self.face = CompactModel("face_landmarks_compact", models)
        self.eye = CompactModel("eye_landmarks_compact", models)
        self.has_closed = int(self.eye.out["shape"][-1]) > 42
        self.detector = Int8Model(models / "face_detector_compact.tflite")
        self.det_norm = np.ascontiguousarray(np.fromfile(models / "face_detector_compact.norm", "<f4"))
        self.lib = lib or _host_lib()
        self.redetect_every = redetect_every
        self.reset()

    def reset(self) -> None:
        self.prev: np.ndarray | None = None
        self.since_detect = 0
        self.ref: tuple[float, float, float, float] | None = None   # pipeline.cc s_ref: (cx, cy, w, t) of the kept face

    def _detect(self, img: np.ndarray, t: float):
        """run_detector: the letterbox crop -> the compact detector -> the device's decode / NMS / ROI."""
        from dms.mcu_pipeline import Roi

        h, w = img.shape[:2]
        side = max(w, h)
        lb = cp.Rect(w / 2.0, h / 2.0, float(side), float(side), 0.0, False)   # mp_letterbox_roi for a 128 x 128 input
        x = cp.space_to_depth_int8(cp.crop(img, lb, 128, 128), 4)
        outs = self.detector.run(x)
        by_last = {}
        for d, o in zip(self.detector.outs, outs):
            s, z = d["quantization"]
            by_last[int(d["shape"][-1])] = (np.ascontiguousarray(o.reshape(-1), dtype=np.int8), float(s), int(z))
        args = []
        for last in (2, 32, 6, 96):   # cls8, reg8, cls16, reg16
            a, s, z = by_last[last]
            args += [a.ctypes.data, s, z]
        roi = (ctypes.c_double * 5)()
        ref = (ctypes.c_double * 5)(*([1.0, *self.ref] if self.ref is not None else [0.0, 0.0, 0.0, 0.0, 0.0]))
        keep = ctypes.c_int(1)
        box, ratio, accept_s = self.face_rule
        found = self.lib.hil_host_detect(*args, self.det_norm.ctypes.data, w, h, ref, t, box, ratio, accept_s, roi, ctypes.byref(keep))
        if not found:
            return None, 1
        return Roi(roi[0], roi[1], roi[2], roi[3], roi[4]), keep.value

    def _landmarks(self, img: np.ndarray, roi) -> tuple[dict | None, float]:
        h, w = img.shape[:2]
        fr = cp.Rect(roi.cx, roi.cy, roi.w, roi.h, roi.rotation, False)
        fs = self.face.size
        y = self.face.run(cp.space_to_depth_int8(cp.crop(img, fr, fs, fs), self.face.s2d))
        presence = _sigmoid_clipped(float(y[478 * 3]))
        if presence < PRESENCE_MIN:
            return None, presence
        lm = cp.project_face(y[: 478 * 3].reshape(478, 3), fr, w, h, fs)
        rects = cp.eye_rects(lm, w, h)
        crops, eyes, pc = [], [], []
        for er in rects:
            x = cp.space_to_depth_int8(cp.crop(img, er, cp.EYE_W, cp.EYE_H), self.eye.s2d)
            out = self.eye.run(x)
            crops.append(np.ascontiguousarray(x.reshape(-1), dtype=np.int8))
            eyes.append(out[:42].reshape(21, 2))
            pc.append(p_closed(out[42]) if self.has_closed else math.nan)
        return {"landmarks": cp.merge_eyes(lm, eyes, rects, w, h), "eye_input": crops,
                "eye_rect": [(r.cx, r.cy, r.w, r.h, r.rotation) for r in rects], "closed_p": pc}, presence

    def process(self, frame: np.ndarray, t: float = math.nan) -> dict:
        """pipeline_process(fb, t, out): t is the frame time (the engine's clock; NaN: the re-acquisition rule off)."""
        from dms.mcu_pipeline import landmarks_to_roi

        img = rgb565_be_to_rgb(frame)
        h, w = img.shape[:2]
        out = {"face": 0, "presence": 0.0, "tracked": 0, "ran_detector": 0, "kept_other": 0, "landmarks": None,
               "closed_p": [math.nan, math.nan]}
        stale = self.redetect_every > 0 and self.since_detect >= self.redetect_every
        for attempt in (1, 2):
            keep = 1
            if self.prev is not None and not stale:
                roi, tracked = landmarks_to_roi(self.prev, w, h), 1
                self.since_detect += 1
            else:
                out["ran_detector"] = 1
                self.since_detect = 0
                roi, keep = self._detect(img, t)
                if roi is None:
                    self.prev = None
                    return out
                tracked = 0
            res, presence = self._landmarks(img, roi)
            out["presence"], out["tracked"], out["roi"] = presence, tracked, roi
            if res is None:
                self.prev = None
                if tracked and attempt == 1:
                    stale = True   # tracking lost: MediaPipe re-runs the detector on the same frame
                    continue
                return out
            out.update(res)
            out["face"] = 1
            if not keep:
                # only another face: reported, not tracked (the detector runs again on the next frame)
                self.prev = None
                out["kept_other"] = 1
                return out
            self.prev = res["landmarks"]
            self.ref = (roi.cx, roi.cy, roi.w, t)
            return out
        return out


_LIB: ctypes.CDLL | None = None


def _host_lib(lib: Path | None = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and lib is None:
        return _LIB
    L = ctypes.CDLL(str(lib or build_host_lib()))
    P, D, F, I = ctypes.c_void_p, ctypes.c_double, ctypes.c_float, ctypes.c_int
    L.hil_host_sizeof.restype = ctypes.c_size_t
    L.hil_host_init.argtypes = [P, ctypes.c_char_p, I, I, D, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(D), I, I]
    L.hil_host_egaze_info.argtypes = [P, ctypes.POINTER(I), ctypes.POINTER(F), ctypes.POINTER(I)]
    L.hil_host_reset.argtypes = [P]
    L.hil_host_free.argtypes = [P]
    L.hil_host_detect.argtypes = [P, F, I, P, F, I, P, F, I, P, F, I, P, I, I, ctypes.POINTER(D), D, D, D, D, ctypes.POINTER(D),
                                  ctypes.POINTER(I)]
    L.hil_host_detect.restype = I
    L.hil_host_image_quality.argtypes = [P, I, I, P, ctypes.POINTER(F), ctypes.POINTER(F), ctypes.POINTER(F)]
    L.hil_host_bhv_begin.argtypes = [P, D, I, P, P, P]
    L.hil_host_bhv_begin.restype = I
    L.hil_host_bhv_end.argtypes = [P, D, P]
    L.hil_host_step.restype = ctypes.c_char_p
    L.hil_host_step.argtypes = [P, ctypes.c_uint, D, I, I, I, F, P, F, F, F, I, P, P, P, P, I, F, F]
    if lib is None:
        _LIB = L
    return L


class HostBackend:
    """The device's back end (hil_host.c through ctypes; the gaze CNN and the behaviour model in LiteRT)."""

    def __init__(self, focal_scale: float, overrides: dict[str, float] | None = None, models: Path = MODELS,
                 width: int = 640, height: int = 480, lib: Path | None = None, behavior_margin_q: int = BEHAVIOR_MARGIN_Q):
        self.lib = L = _host_lib(lib)
        self.width, self.height = width, height
        self.h = ctypes.create_string_buffer(L.hil_host_sizeof())
        items = sorted((overrides or {}).items())
        keys = (ctypes.c_char_p * max(1, len(items)))(*[k.encode() for k, _ in items])
        vals = (ctypes.c_double * max(1, len(items)))(*[float(v) for _, v in items])
        head = models / "egaze_head.bin"
        bq = behavior_margin_q if (models / "behavior_int8.tflite").is_file() else 0
        rc = L.hil_host_init(self.h, str(head).encode(), width, height, focal_scale, keys, vals, len(items), bq)
        if rc != 0:
            raise RuntimeError(f"hil_host_init failed ({rc}): egaze head {head}, overrides {items}")
        self.focal_scale = focal_scale
        self.gaze = Int8Model(models / "egaze_eye_int8.tflite")
        n, s, z = ctypes.c_int(), ctypes.c_float(), ctypes.c_int()
        L.hil_host_egaze_info(self.h, ctypes.byref(n), ctypes.byref(s), ctypes.byref(z))
        q = self.gaze.outs[0]["quantization"]
        if int(np.prod(self.gaze.outs[0]["shape"])) != n.value or abs(q[0] - s.value) > 1e-9 or q[1] != z.value:
            raise RuntimeError("egaze_eye_int8.tflite's output does not match egaze_head.bin (gaze_worker_init's check)")
        self.behavior = Int8Model(models / "behavior_int8.tflite") if bq else None
        self.bhv_in = np.zeros(96 * 96, np.int8)

    def reset(self) -> None:
        self.lib.hil_host_reset(self.h)

    def image_quality(self, frame: np.ndarray, landmarks: np.ndarray | None) -> tuple[float, float, float]:
        """main.cpp's image statistics: (face-region luma, its Laplacian variance, the whole frame's luma)."""
        f = np.ascontiguousarray(frame)
        lm = None if landmarks is None else np.ascontiguousarray(landmarks, dtype=np.float32)
        luma, sharp, scene = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
        self.lib.hil_host_image_quality(f.ctypes.data, self.width, self.height, None if lm is None else lm.ctypes.data,
                                        ctypes.byref(luma), ctypes.byref(sharp), ctypes.byref(scene))
        return luma.value, sharp.value, scene.value

    def behavior_frame(self, t: float, frame: np.ndarray | None, res: dict) -> None:
        """main.cpp backend_task: behavior_frame before the engine step (no-op without the model)."""
        lm = res.get("landmarks")
        lm32 = None if lm is None else np.ascontiguousarray(lm, dtype=np.float32)
        f = None if frame is None else np.ascontiguousarray(frame)
        due = self.lib.hil_host_bhv_begin(self.h, t, int(bool(res["face"]) and f is not None), None if f is None else f.ctypes.data,
                                          None if lm32 is None else lm32.ctypes.data, self.bhv_in.ctypes.data)
        if due == 2 and self.behavior is not None:
            q = np.ascontiguousarray(self.behavior.run(self.bhv_in)[0].reshape(-1), dtype=np.int8)
            self.lib.hil_host_bhv_end(self.h, t, q.ctypes.data)

    def step(self, seq: int, t: float, res: dict, luma: float, sharp: float, want_gaze: bool = True, send_landmarks: bool = True,
             ms_rx: float = 0.0, ms_dec: float = 0.0, frame: np.ndarray | None = None, scene: float = math.nan) -> dict:
        self.behavior_frame(t, frame, res)
        lm = res.get("landmarks")
        lm32 = None if lm is None else np.ascontiguousarray(lm, dtype=np.float32)
        emb = rects = None
        if res["face"] and want_gaze and res.get("eye_input") is not None:
            emb = [np.ascontiguousarray(self.gaze.run(x)[0].reshape(-1), dtype=np.int8) for x in res["eye_input"]]
            rects = np.ascontiguousarray(np.asarray(res["eye_rect"], dtype=np.float32).reshape(-1))
        cpv = np.ascontiguousarray(np.asarray(res.get("closed_p", [math.nan, math.nan]), dtype=np.float32))
        line = self.lib.hil_host_step(self.h, seq, t, int(res["face"]), int(res["tracked"]), int(res["ran_detector"]), float(res["presence"]),
                                      None if lm32 is None else lm32.ctypes.data, luma, sharp, scene, int(want_gaze),
                                      None if emb is None else emb[0].ctypes.data, None if emb is None else emb[1].ctypes.data,
                                      None if rects is None else rects.ctypes.data, cpv.ctypes.data, int(send_landmarks), ms_rx, ms_dec)
        if not line:
            raise RuntimeError("hil_format_result overflow")
        return json.loads(line)


class TwinDevice:
    """Pipeline + back end: one frame -> the device's result dict (MockDevice processor)."""

    def __init__(self, focal_scale: float, overrides: dict[str, float] | None = None, gaze_every_n: int = GAZE_EVERY_N, send_landmarks: bool = True,
                 behavior_margin_q: int = BEHAVIOR_MARGIN_Q):
        ov = overrides or {}
        self.pipe = TwinPipeline(face_rule=(ov.get("quality.other_face_box", 0.15), ov.get("quality.other_face_iod_ratio", 0.4),
                                            ov.get("quality.other_face_accept_s", 30.0)))
        self.back = HostBackend(focal_scale, overrides, behavior_margin_q=behavior_margin_q)
        self.gaze_every_n = max(1, gaze_every_n)
        self.send_landmarks = send_landmarks
        self.n = 0

    def __call__(self, frame: np.ndarray, info: dict) -> dict:
        if info.get("first"):
            self.pipe.reset()
            self.back.reset()
            self.n = 0
        res = self.pipe.process(frame, float(info["t"]))
        luma, sharp, scene = self.back.image_quality(frame, res["landmarks"] if res["face"] else None)
        want = bool(res["face"]) and (self.gaze_every_n <= 1 or self.n % self.gaze_every_n == 0)
        self.n += 1
        r = self.back.step(int(info["seq"]), float(info["t"]), res, luma, sharp, want, self.send_landmarks,
                           float(info.get("rx_ms", 0.0)), float(info.get("dec_ms", 0.0)), frame=frame, scene=scene)
        for k in ("hil", "seq", "t"):
            r.pop(k, None)
        return r
