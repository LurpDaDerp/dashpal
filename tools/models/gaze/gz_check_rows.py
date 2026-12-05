"""Checks that rows/diff2000.npz are gaze-deploy's diff rows: fp32 ONNX vs gaze-deploy's int8dyn ONNX must give the numbers in runs/m3_compute/sensitivity.json (median 0.4642, p99 1.8912)."""
import json
import numpy as np
import onnxruntime as ort
from paths import BUILD, GD_ONNX, GD_ONNX_INT8DYN, GD_SENSITIVITY

def run(path, x, per_frame):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1 if per_frame else 4
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    i, o = s.get_inputs()[0].name, s.get_outputs()[0].name
    g = np.concatenate([s.run([o], {i: x[j:j + 1]})[0] for j in range(len(x))]) if per_frame else s.run([o], {i: x})[0]
    g = g.astype(np.float64)
    return g / np.linalg.norm(g, axis=1, keepdims=True)

def ang(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))

x = np.load(BUILD / "rows" / "diff2000.npz")["features"]
a = ang(run(GD_ONNX, x, False), run(GD_ONNX_INT8DYN, x, True))
ref = json.loads(GD_SENSITIVITY.read_text())["models"]["control_s0"][0]
print("int8dyn vs fp32: median %.6f p99 %.6f max %.6f" % (np.median(a), np.percentile(a, 99), a.max()))
print("gaze-deploy sensitivity.json: median %.6f p99 %.6f max %.6f" % (ref["median"], ref["p99"], ref["max"]))
