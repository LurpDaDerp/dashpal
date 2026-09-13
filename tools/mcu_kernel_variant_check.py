#!/usr/bin/env python3
"""Gaze accuracy of the MCU pipeline under LiteRT's REFERENCE int8 kernels (what TFLM / ESP-NN
compute, bit-exact per tools/tflm_host_check.py) versus the OPTIMIZED kernels used by
tools/mcu_pipeline_validate.py, on N labelled Look Both Ways frames in image mode (detector on
every frame, as the firmware ships).  Writes artifacts/mcu_kernel_variant_check.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_edge_litert.interpreter import Interpreter, OpResolverType  # noqa: E402

from dms import mcu_pipeline as mp  # noqa: E402
from dms.gaze_inputs import camera_context, landmark_validity, weak3d_cloud  # noqa: E402
from dms.gaze_model import GazeModel  # noqa: E402
from dms.util import angular_distance_deg  # noqa: E402

MODELS = ROOT / "firmware/xiao_esp32s3_sense/models"
DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")


class Backend(mp.LiteRtBackend):
    def __init__(self, path, kind):
        self.path = Path(path)
        self.interp = Interpreter(model_path=str(self.path), num_threads=1, experimental_op_resolver_type=kind)
        self.interp.allocate_tensors()
        self.inputs = self.interp.get_input_details()
        self.outputs = self.interp.get_output_details()
        self.input = self.inputs[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=500)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    import cv2

    with np.load(DENSE, allow_pickle=False) as z:
        sess, fid, gaze_true = z["session_ids"], z["frame_ids"], z["gaze_camera"]
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(fid), args.frames, replace=False)
    model = GazeModel(tta=False)
    stat_mean = model.stats_training_mean
    results = {}
    for name, kind in (("optimized", OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES), ("reference", OpResolverType.BUILTIN_REF)):
        pipe = mp.McuFacePipeline(Backend(MODELS / "face_detector_int8.tflite", kind), Backend(MODELS / "face_landmarks_detector_int8.tflite", kind))
        errors, missed = [], 0
        for i in idx:
            path = LBW / str(sess[i]) / "face_ims" / f"{int(fid[i]):08d}_face.png"
            if not path.is_file():
                continue
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            pipe.reset()
            r = pipe.process(rgb, track=False)
            if r.landmarks is None:
                missed += 1
                continue
            lm = r.landmarks
            cloud = weak3d_cloud(lm, 800, 800)
            ctx = np.concatenate([camera_context(lm, 800, 800, 1.1614), stat_mean])
            g, _ = model.predict(cloud, ctx, landmark_validity(lm))
            errors.append(angular_distance_deg(g, gaze_true[i]))
        results[name] = {"gaze_mae": float(np.mean(errors)), "frames": len(errors), "missed": missed}
        print(name, results[name])
    (ROOT / "artifacts/mcu_kernel_variant_check.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
