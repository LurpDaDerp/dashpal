"""Golden test vectors for the firmware's host test of the gaze path (C pre/post-processing around the two NPU graphs).

Inputs are synthetic: MediaPipe's canonical face mesh (468 points, Apache-2.0, read from gaze-deploy's cache) plus 10 iris points
placed on the eye-contour centres, posed with a few head rotations and iris shifts and projected with a 640 x 480 pinhole camera.
No dataset frame is used. Each frame records every stage: landmarks, features, gathered tokens, quantised graph inputs, raw graph
outputs, dequantised outputs, R, e, g_ray, the camera->face ray and g_cam. The graph outputs come from the TFLite reference kernels on
the host; the Vela-compiled graphs on the Ethos-U55 are expected to match them closely but bit-exactness is not guaranteed (LUT ops).

Usage: $PY_TF tools/models/gaze/gz_golden.py --a A.tflite --b B.tflite --out firmware/we2/models/gaze_golden.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

import cside
from paths import GD, out_path

W_IMG, H_IMG, FOCAL, DIST_CM = 640, 480, 560.0, 60.0
IRIS_R_CM = 0.585
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
POSES = [  # head yaw, pitch, roll (deg), iris shift (x, y) in cm in the face plane; what each frame exercises
    (0.0, 0.0, 0.0, (0.0, 0.0)),            # frontal
    (15.0, -5.0, 3.0, (0.15, 0.0)),
    (-20.0, 8.0, -4.0, (-0.2, -0.08)),
    (5.0, -15.0, 0.0, (0.0, 0.12)),
    (45.0, -40.0, 30.0, (-0.3, -0.15)),      # yaw 45: max |feature| 3.5, above the first shipped graphs' 2.83 clip, inside +-8
    (-45.0, -40.0, -30.0, (-0.3, -0.15)),    # max |feature| 4.0
    (60.0, -40.0, 30.0, (-0.3, -0.15)),      # the largest |feature| of the pose sweep (6.6)
    (0.0, 0.0, 0.0, (-0.3, -0.15)),          # largest |a6| of the sweep (0.97 of the first graphs' output range; 0.65 now)
    (-15.0, 20.0, 0.0, (0.0, 0.15)),         # largest |e3| of the sweep
    (70.0, 0.0, 0.0, (0.3, 0.0)),            # max |feature| 11.5 > FEATURE_LIMIT: gaze invalid by rule b, graphs not run
]
DEGENERATE = "frame 0 with landmark 263 moved onto landmark 33 (s = 0): gaze invalid by rule a, no features"


def canonical():
    v = [list(map(float, l.split()[1:4])) for l in (GD / "cache" / "canonical_face_model.obj").read_text().splitlines() if l.startswith("v ")]
    return np.array(v)


def landmarks(pose):
    yaw, pitch, roll, (sx, sy) = pose
    V = canonical()
    assert V.shape == (468, 3) and V[33, 0] < V[263, 0]
    pts = [V]
    for eye in (RIGHT_EYE, LEFT_EYE):
        c = V[eye].mean(0) + np.array([sx, sy, 0.0])
        ring = [c + IRIS_R_CM * np.array(d) for d in ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0))]
        pts.append(np.array([c] + ring))
    P = np.concatenate(pts)                              # 478 x 3, cm, y up, z toward the viewer
    X = np.stack([P[:, 0], -P[:, 1], -P[:, 2]], 1)       # camera axes: x right, y down, z away from the camera
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    X = X @ (Ry @ Rx @ Rz).T + np.array([1.5, -1.0, DIST_CM])
    u = FOCAL * X[:, 0] / X[:, 2] + W_IMG / 2
    v = FOCAL * X[:, 1] / X[:, 2] + H_IMG / 2
    z = (X[:, 2] - X[:, 2].mean()) * FOCAL / X[:, 2].mean()
    return np.stack([u / W_IMG, v / H_IMG, z / W_IMG], 1).astype(np.float32)


def interp(path):
    it = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    return it


def qin(it, shape, x):
    d = [d for d in it.get_input_details() if list(d["shape"]) == list(shape)][0]
    s, z = d["quantization"]
    q = cside.quantize(x, s, z, d["dtype"]).reshape(shape)
    it.set_tensor(d["index"], q)
    return q


def qout(it):
    d = it.get_output_details()[0]
    v = it.get_tensor(d["index"])
    s, z = d["quantization"]
    return v, cside.dequantize(v, s, z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, Bm = interp(a.a), interp(a.b)
    frames = []
    lens = dict(model="pinhole", fx=FOCAL, fy=FOCAL, cx=W_IMG / 2, cy=H_IMG / 2)
    for pose in POSES:
        lm = landmarks(pose)
        flags = dict(landmarks_ok=bool(cside.landmarks_ok(lm, W_IMG, H_IMG)))
        feat = cside.features_from_landmarks(lm, W_IMG, H_IMG)
        flags["inputs_in_range"] = bool(cside.inputs_in_range(feat))
        pose_j = list(map(lambda x: x if not isinstance(x, tuple) else list(x), pose))
        if not (flags["landmarks_ok"] and flags["inputs_in_range"]):
            flags["gaze_valid"] = False
            frames.append(dict(pose_deg_and_iris_cm=pose_j, width=W_IMG, height=H_IMG, landmarks=lm.tolist(), features=feat.tolist(),
                               max_abs_feature=float(np.abs(feat).max()), valid=flags, lens=lens))
            continue
        ht, et = cside.gather(feat)
        qa = qin(A, (40, 2), ht)
        A.invoke()
        a_raw, a6 = qout(A)
        R = cside.rot6d(a6.reshape(6))
        qe = qin(Bm, (62, 4), et)
        qr = qin(Bm, (1, 9), R.reshape(1, 9))
        Bm.invoke()
        b_raw, e3 = qout(Bm)
        e, g = cside.post(R, e3.reshape(3))
        flags["rot6d_ok"] = bool(cside.rot6d_ok(a6.reshape(6)))
        flags["post_ok"] = bool(cside.post_ok(R, e3.reshape(3)))
        flags["gaze_valid"] = all(flags.values())
        oa, ob = A.get_output_details()[0], Bm.get_output_details()[0]
        # camera->face ray through the pixel midpoint of landmarks 33 and 263, pinhole lens of this synthetic camera
        mid = 0.5 * (lm[33, :2] + lm[263, :2]) * np.array([W_IMG, H_IMG])
        ray = np.array([(mid[0] - W_IMG / 2) / FOCAL, (mid[1] - H_IMG / 2) / FOCAL, 1.0])
        ray /= np.linalg.norm(ray)
        frames.append(dict(pose_deg_and_iris_cm=pose_j, width=W_IMG, height=H_IMG, valid=flags, max_abs_feature=float(np.abs(feat).max()),
                           a6_of_output_range=float(np.abs(a_raw).max() / 32767), e3_of_output_range=float(np.abs(b_raw).max() / 32767),
                           landmarks=lm.tolist(), features=feat.tolist(), head_tokens=ht.tolist(), eye_tokens=et.tolist(),
                           graph_a_input_q=qa.tolist(), graph_a_output_q=a_raw.tolist(), a6=a6.reshape(6).tolist(), R=R.tolist(),
                           graph_b_input_tokens_q=qe.tolist(), graph_b_input_R_q=qr.tolist(), graph_b_output_q=b_raw.tolist(), e3=e3.reshape(3).tolist(),
                           e=e.tolist(), g_ray=g.tolist(), ray=ray.tolist(), g_cam=cside.ray_to_cam(g, ray).tolist(), lens=lens))
        assert oa["quantization"][1] == 0 and ob["quantization"][1] == 0
    lm = landmarks(POSES[0]).copy()
    lm[263] = lm[33]
    assert not cside.landmarks_ok(lm, W_IMG, H_IMG)
    frames.append(dict(pose_deg_and_iris_cm=None, note=DEGENERATE, width=W_IMG, height=H_IMG, landmarks=lm.tolist(),
                       valid=dict(landmarks_ok=False, gaze_valid=False), lens=lens))
    doc = dict(about="Golden vectors for the gaze path (tools/models/gaze/gz_golden.py). Synthetic canonical-face inputs; graph outputs from "
                     "the TFLite reference kernels of the listed .tflite files. Check C features/gathers/quantisation/rot6d/post/ray_to_cam exactly "
                     "(float32, tolerance 1e-5) and graph outputs on the device within a few output steps.",
               validity="valid: the C-side gaze-valid rules a-d of tools/models/gaze/cside.py; frames that fail rule a or b stop there "
                        "(no graph outputs), as the firmware must",
               graph_a=a.a.split("/")[-1], graph_b=a.b.split("/")[-1], frames=frames)
    out_path(a.out).write_text(json.dumps(doc) + "\n")
    print("wrote", a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
