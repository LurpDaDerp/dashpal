"""ONNX Runtime wrapper for ``models/gaze_direct.onnx`` (single pass, optional mirror TTA)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .gaze_inputs import NUM_LANDMARKS, mirror_cloud, mirror_context, mirror_validity

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
PERMUTATION_NAME = "mediapipe_mirror_permutation_478.npy"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_metadata(models_dir: Path = MODELS_DIR) -> dict:
    return json.loads((Path(models_dir) / "gaze_direct.meta.json").read_text(encoding="utf-8"))


def load_permutation(models_dir: Path = MODELS_DIR) -> np.ndarray:
    perm = np.load(Path(models_dir) / PERMUTATION_NAME).astype(np.int64)
    if perm.shape != (NUM_LANDMARKS,) or not np.array_equal(perm[perm], np.arange(NUM_LANDMARKS)):
        raise RuntimeError("mirror permutation must be a 478-point involution")
    return perm


class GazeModel:
    """``predict(cloud, context7, validity) -> (unit gaze (3,), rotation (3, 3))``."""

    def __init__(self, models_dir: Path = MODELS_DIR, *, tta: bool = False, threads: int = 2, verify: bool = True) -> None:
        import onnxruntime as ort

        models_dir = Path(models_dir)
        self.meta = load_metadata(models_dir)
        onnx_path = models_dir / "gaze_direct.onnx"
        if verify and sha256_of(onnx_path) != self.meta.get("onnx_sha256"):
            raise RuntimeError("gaze_direct.onnx does not match gaze_direct.meta.json; copy the complete bundle")
        if self.meta.get("output_frame") != "camera":
            raise RuntimeError("the bundle must declare output_frame 'camera'")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.context_width = int(self.session.get_inputs()[1].shape[1])
        stats = self.meta.get("subject_stats") or {}
        self.stats_training_mean = np.asarray(stats.get("training_mean", [0.0] * 4), dtype=np.float64)
        gate = self.meta.get("eye_gate") or {"low": 0.45, "high": 0.65}
        self.eye_gate = (float(gate["low"]), float(gate["high"]))
        self.tta = bool(tta)
        self.permutation = load_permutation(models_dir) if self.tta else None
        warm = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
        warm[33, 0], warm[263, 0] = -0.5, 0.5
        self.predict(warm, np.zeros(self.context_width))

    def run_batch(self, cloud: np.ndarray, context: np.ndarray, validity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gaze, rotation = self.session.run(
            ["gaze", "rotation"],
            {"cloud": np.ascontiguousarray(cloud, dtype=np.float32),
             "context": np.ascontiguousarray(context, dtype=np.float32),
             "validity": np.ascontiguousarray(validity, dtype=np.float32)},
        )
        return gaze, rotation

    def predict(self, cloud: np.ndarray, context: np.ndarray, validity: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        cloud = np.asarray(cloud, dtype=np.float64)
        context = np.asarray(context, dtype=np.float64).reshape(-1)
        if context.shape[0] != self.context_width:
            raise ValueError(f"context must have {self.context_width} entries")
        valid = np.ones(NUM_LANDMARKS, dtype=np.float32) if validity is None else np.asarray(validity, dtype=np.float32)
        if not self.tta:
            gaze, rotation = self.run_batch(cloud[None], context[None], valid[None])
            g = gaze[0].astype(np.float64)
            return (g / max(float(np.linalg.norm(g)), 1e-9)).astype(np.float32), rotation[0].astype(np.float64)
        batch_cloud = np.stack([cloud, mirror_cloud(cloud, self.permutation)])
        batch_context = np.stack([context, mirror_context(context)])
        batch_valid = np.stack([valid, mirror_validity(valid, self.permutation)])
        gaze, rotation = self.run_batch(batch_cloud, batch_context, batch_valid)
        total = gaze[0].astype(np.float64) + gaze[1].astype(np.float64) * np.asarray([-1.0, 1.0, 1.0])
        return (total / max(float(np.linalg.norm(total)), 1e-9)).astype(np.float32), rotation[0].astype(np.float64)

    def parity_self_test(self, models_dir: Path = MODELS_DIR, tolerance: float = 1e-4) -> float:
        with np.load(Path(models_dir) / "gaze_direct.parity.npz") as case:
            gaze, rotation = self.run_batch(case["cloud"], case["context"], case["validity"])
            d_gaze = float(np.abs(gaze - case["gaze"]).max())
            d_rot = float(np.abs(rotation - case["rotation"]).max())
        if not (d_gaze <= tolerance and d_rot <= tolerance):
            raise RuntimeError(f"parity failed: gaze {d_gaze:.2e}, rotation {d_rot:.2e}")
        return d_gaze
