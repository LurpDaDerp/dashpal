"""Int8 head of ridge V6 (run under .venv-models, TensorFlow; no torch). Reads build_models/gaze/arms/v6_int8_inputs.npz written by
v6_device.py (401 x 3 matrix A and bias b of the cv0 fold model on the standardised input [(feat - mu) / sd, H], representative float training inputs, device-path inputs per
set), exports an int8 TFLite Dense 401 -> 3 (per-tensor input scale from the representative rows), runs it with the TFLite
interpreter on the device rows, and compares with the float head: direction difference and error change.
Label: host device-path, float-fitted V6. Adds key "int8" to tools/models/gaze/results/a3/v6_device.json and writes
build_models/gaze/arms/v6_int8.tflite.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[3]
OUT = WT / "build_models/gaze/arms"
RES = WT / "tools/models/gaze/results/a3/v6_device.json"


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rot_t(ray):
    """Rn(ray): the rotation taking the ray to +z (a1_ceiling.ray_rotation), rows = basis."""
    from tools.gaze_eval.a1_ceiling import ray_rotation
    return ray_rotation(ray)


def ang(a, b):
    return np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1)))


def main():
    import tensorflow as tf
    z = np.load(OUT / "v6_int8_inputs.npz")
    A, b, rep = z["A"], z["b"], z["rep"]
    inp = tf.keras.Input((401,), batch_size=1)
    dense = tf.keras.layers.Dense(3)
    m = tf.keras.Model(inp, dense(inp))
    dense.set_weights([A.astype(np.float32), b.astype(np.float32)])
    sel = rep[np.random.default_rng(0).choice(len(rep), min(2000, len(rep)), replace=False)]

    def gen():
        for r in sel:
            yield [r[None]]
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = OUT / "v6_int8.tflite"
    tfl.write_bytes(conv.convert())
    res = json.loads(RES.read_text())
    res["int8"] = {}
    for k in z.files:
        if not k.startswith("X_"):
            continue
        s = k[2:]
        X, ray, lab = z[k].astype(np.float64), z[f"ray_{s}"], z[f"label_{s}"]
        it = tf.lite.Interpreter(model_path=str(tfl))
        it.resize_tensor_input(it.get_input_details()[0]["index"], [len(X), 401])
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]
        si, zi = i["quantization"]
        so, zo = o["quantization"]
        it.set_tensor(i["index"], np.clip(np.round(X / si + zi), -128, 127).astype(np.int8))
        it.invoke()
        q = (it.get_tensor(o["index"]).astype(np.float64) - zo) * so
        f = X @ A + b
        R = rot_t(ray)
        gq = (R.transpose(0, 2, 1) @ unit(q)[..., None])[..., 0]
        gf = (R.transpose(0, 2, 1) @ unit(f)[..., None])[..., 0]
        dd = ang(gq, gf)
        ok = np.isfinite(lab).all(1)
        clip = float(((X / si + zi) > 127).mean() + ((X / si + zi) < -128).mean())
        res["int8"][s] = dict(rows=int(len(X)), fold_model="cv0" if bool(z[f"cv0_{s}"]) else "cv0, subjects of other folds (export check)",
                              int8_vs_float_deg=dict(median=float(np.median(dd)), p99=float(np.percentile(dd, 99)), max=float(dd.max())),
                              frame_mean_err_float=float(ang(gf[ok], lab[ok]).mean()), frame_mean_err_int8=float(ang(gq[ok], lab[ok]).mean()),
                              input_clipped_share=clip, quant=dict(input_scale=float(si), input_zero=int(zi), output_scale=float(so),
                                                                   output_zero=int(zo)))
    res["int8_file"] = dict(path=str(tfl.relative_to(WT)), bytes=tfl.stat().st_size,
                            note="Dense 401 -> 3 int8; input = [(392 device features - mu) / sd (C float, mu / sd in v6_int8_inputs.npz), "
                                 "9 entries of Rn(ray) head_R]; output unnormalised g_ray (normalise and rotate to the camera in C). One per-tensor input "
                                 "scale over features and head entries.")
    RES.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["int8"], indent=1))


if __name__ == "__main__":
    main()
