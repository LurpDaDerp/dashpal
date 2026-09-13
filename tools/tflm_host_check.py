#!/usr/bin/env python3
"""Build TensorFlow Lite Micro for the host from the fetched component and check both int8
models exactly as the firmware uses them: the op resolver resolves every op, AllocateTensors
succeeds, the arena bytes used are reported (same planner as the device), and the TFLM outputs
on a real letterboxed frame / face crop match LiteRT's (the reference-kernel int8 arithmetic
is the same code path on x86 and, up to ESP-NN's bit-exact kernels, on the ESP32-S3).

    python tools/tflm_host_check.py            -> artifacts/tflm_host_check.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dms import mcu_pipeline as mp  # noqa: E402
from tools.mcu_glue_parity import find_cmake, sample_frames  # noqa: E402

HOST = ROOT / "firmware/host_tflm"
EXE = HOST / "build/tflm_check"
MODELS = ROOT / "firmware/xiao_esp32s3_sense/models"
SCRATCH = ROOT / "artifacts/tflm_scratch"


def build() -> Path:
    if not EXE.is_file():
        cmake = find_cmake()
        subprocess.run([cmake, "-S", str(HOST), "-B", str(HOST / "build"), "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run([cmake, "--build", str(HOST / "build"), "-j"], check=True)
    return EXE


def run_check(model: Path, arena: int, inp: np.ndarray | None = None) -> tuple[dict, np.ndarray | None]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    args = [str(build()), str(model), str(arena)]
    out_path = SCRATCH / (model.stem + ".out.f32")
    if inp is not None:
        in_path = SCRATCH / (model.stem + ".in.i8")
        in_path.write_bytes(np.ascontiguousarray(inp, dtype=np.int8).tobytes())
        args += [str(in_path), str(out_path)]
    proc = subprocess.run(args, capture_output=True, text=True)
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "{}"
    info = json.loads(line)
    info["returncode"] = proc.returncode
    outputs = np.fromfile(out_path, dtype=np.float32) if inp is not None and proc.returncode == 0 else None
    return info, outputs


def main() -> int:
    import cv2

    frame = sample_frames(1, seed=3)[0]
    rgb = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    report = {"frame": str(frame)}
    # detector
    det_path = MODELS / "face_detector_int8.tflite"
    pad = mp.letterbox_roi(w, h, 128, 128)
    crop = mp.crop_rotated_rect(rgb, pad, 128, 128)
    det_in = crop.astype(np.int16) - 128
    info, out = run_check(det_path, 4 << 20, det_in)
    lite = mp.LiteRtBackend(det_path).run(crop.astype(np.float32) * (2.0 / 255.0) - 1.0)
    ref = np.concatenate([mp._by_size(lite, 896 * 16), mp._by_size(lite, 896)])
    tflm = out
    # tflm_check writes the outputs in interpreter order; match by size
    if tflm is not None:
        sizes = info.get("output_sizes", [])
        parts, off = {}, 0
        for s in sizes:
            parts[s] = tflm[off:off + s]
            off += s
        d_reg = float(np.abs(parts[896 * 16] - mp._by_size(lite, 896 * 16)).max())
        d_sc = float(np.abs(parts[896] - mp._by_size(lite, 896)).max())
        info.update({"max_abs_diff_regressors": d_reg, "max_abs_diff_scores": d_sc})
        dets = mp.weighted_nms(mp.decode_detections(parts[896 * 16], parts[896]))
        info["detections"] = len(dets)
    report["detector"] = info
    # mesh on the detected ROI
    dets = mp.weighted_nms(mp.decode_detections(mp._by_size(lite, 896 * 16), mp._by_size(lite, 896)))
    best = mp.unletterbox(max(dets, key=lambda d: d.score), pad, w, h)
    roi = mp.detection_to_roi(best, w, h)
    mcrop = mp.crop_rotated_rect(rgb, roi, 256, 256)
    mesh_path = MODELS / "face_landmarks_detector_int8.tflite"
    info, out = run_check(mesh_path, 6 << 20, mcrop.astype(np.int16) - 128)
    lite_m = mp.LiteRtBackend(mesh_path).run(mcrop.astype(np.float32) / 255.0)
    if out is not None:
        sizes = info.get("output_sizes", [])
        parts, off = {}, 0
        for s in sizes:
            parts.setdefault(s, []).append(out[off:off + s])
            off += s
        raw_t = parts[1434][0]
        raw_l = mp._by_size(lite_m, 1434)
        info["max_abs_diff_landmarks_px"] = float(np.abs(raw_t - raw_l).max())
        info["mean_abs_diff_landmarks_px"] = float(np.abs(raw_t - raw_l).mean())
        lm = mp.project_landmarks(raw_t, roi, w, h)
        info["iris_centre_px"] = [float(lm[468, 0] * w), float(lm[468, 1] * h)]
    report["mesh"] = info
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts/tflm_host_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
