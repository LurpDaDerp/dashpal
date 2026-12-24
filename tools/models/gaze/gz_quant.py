"""Post-training quantisation of graphs A and B.

Variants (--mode):
  tfc8     TFLite converter, full integer int8 (int8 weights per channel, int8 activations), int8 inputs/outputs
  tfc16    TFLite converter, int16 activations / int8 weights (16x8) where TFLite has a 16x8 kernel; other ops fall back to float

Range rule (--range-rule, review fix for input saturation on oblique mounts): the 1 % trim (--calib-trim 0.99) gives fine steps
but clips the token inputs at |feature| 2.83 and the layers before each LayerNorm normalises. With --range-rule the per-tensor
min/max of the trimmed calibration are edited before quantisation (calibrate-only pass, edit, then the converter's own quantiser,
so the result is a normal 16x8 model):
  - graph token inputs: [-input_range, +input_range] (default 8; frames beyond it are marked gaze-invalid in C, cside.inputs_in_range)
  - tensors whose untrimmed range is wider than the trimmed one (embedding, residual stream, LayerNorm centring before the
    normalisation): the union of the trimmed and untrimmed ranges; the non-negative ones (d*d, variance, variance + eps, 0.5 v)
    at most var_factor x the trimmed range (default 3), because a wide variance range costs precision on every frame
  - graph outputs (a6, e3): out_headroom x the calibrated range (default 1.5)
The untrimmed ranges come from a calibrate-only pass on all 6,000 calibration frames.

Calibration: build_models/gaze/rows/calib.npz (real MediaPipe landmarks: MPIIFaceGaze, Gaze4HRI, RGBDGaze open rows and 100-Driver
day and night tune rows, 6,000 frames). Graph B's R input is the float model's R on the same frames.

Usage: $PY_TF tools/models/gaze/gz_quant.py --mode tfc8 --tag ptq_tfc8 [--weights W.npz] [--n-calib 6000]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import cside
from paths import BUILD, out_path

QDIR = BUILD / "quant"


def calib_inputs(weights, n, float_dir, trim=1.0):
    """(head tokens (n, 40, 2), eye tokens (n, 62, 4), R (n, 9)) from calib.npz, R from the float graphs of these weights.
    trim < 1 drops the calibration frames whose largest |feature| is above that quantile of the per-frame maxima (extreme poses,
    for example brows far outside the eye box), so the ranges fit the typical frame; such frames saturate at run time."""
    import pipeline
    z = np.load(BUILD / "rows" / "calib.npz")
    rng = np.random.default_rng(7)
    x = z["features"]
    idx = np.sort(rng.choice(len(x), min(n, len(x)), replace=False))
    x = x[idx]
    if trim < 1.0:
        mx = np.abs(x).max((1, 2))
        x = x[mx <= np.quantile(mx, trim)]
    tag = float_dir["tag"]
    cache = BUILD / "quant" / f"calib_R_{tag}_{n}_{trim}.npy"
    if cache.exists():
        R = np.load(cache)
    else:
        R = pipeline.run_many(float_dir["A"], float_dir["B"], x, workers=8, chunk=500)["R"].reshape(-1, 9)
        np.save(out_path(cache), R)
    ht, et = cside.gather(x)
    return ht, et, R.astype(np.float32)


RANGE_RULES = {"r8v3": dict(input_range=8.0, var_factor=3.0, out_headroom=1.5)}


def edit_ranges(cal_t, cal_u, input_range, var_factor, out_headroom, widen_pre=True):
    """Calibrated float model (bytes, per-tensor min/max) of the trimmed calibration, edited by the range rule (module docstring)
    with the untrimmed calibration cal_u of the same graph. Returns (bytes, log of edited tensors)."""
    from ai_edge_litert.tools import flatbuffer_utils as fu
    mt = fu.convert_bytearray_to_object(bytearray(cal_t))
    mu = fu.convert_bytearray_to_object(bytearray(cal_u))
    gt, gu = mt.subgraphs[0], mu.subgraphs[0]
    ins, outs = {int(i) for i in gt.inputs}, {int(i) for i in gt.outputs}
    log = []
    for t, (a, b) in enumerate(zip(gt.tensors, gu.tensors)):
        assert a.name == b.name
        if a.quantization is None or a.quantization.min is None or len(a.quantization.min) != 1:
            continue
        rt = (float(a.quantization.min[0]), float(a.quantization.max[0]))
        ru = (float(b.quantization.min[0]), float(b.quantization.max[0]))
        name = a.name.decode()
        new = None
        if t in ins and name.endswith("tokens"):
            new = (-input_range, input_range)
        elif t in outs:
            new = (rt[0] * out_headroom, rt[1] * out_headroom)
        elif widen_pre and max(abs(ru[0]), abs(ru[1])) > 1.05 * max(abs(rt[0]), abs(rt[1]), 1e-12):
            if rt[0] >= -1e-6:                    # non-negative: d*d, variance, variance + eps, 0.5 v
                new = (rt[0], min(ru[1], rt[1] * var_factor))
            else:
                new = (min(rt[0], ru[0]), max(rt[1], ru[1]))
        if new is not None:
            a.quantization.min = np.array([new[0]], np.float32)
            a.quantization.max = np.array([new[1]], np.float32)
            log.append(dict(tensor=name, trimmed=rt, untrimmed=ru, used=new))
    return bytes(fu.convert_object_to_bytearray(mt)), log


class _RangeEdit:
    """Context manager: the converter's calibrate-and-quantise step becomes calibrate, edit_ranges, quantise (same quantiser)."""

    def __init__(self, cal_u, rule):
        self.cal_u, self.rule, self.logs, self.k = cal_u, rule, [], 0

    def __enter__(self):
        from tensorflow.lite.python.optimize import calibrator as C
        self.C, self.orig = C, C.Calibrator.calibrate_and_quantize
        ctx = self

        def patched(cal, dataset_gen, input_type, output_type, allow_float, activations_type, bias_type, resize_input=True,
                    disable_per_channel=False, disable_per_channel_quantization_for_dense_layers=False):
            edited, log = edit_ranges(cal.calibrate(dataset_gen), ctx.cal_u[ctx.k], **ctx.rule)
            ctx.logs.append(log)
            ctx.k += 1
            num = lambda t: np.dtype(t.as_numpy_dtype()).num  # noqa: E731
            return C.Calibrator(edited)._calibrator.QuantizeModel(num(input_type), num(output_type), allow_float, num(activations_type),
                                                                    num(bias_type), disable_per_channel, disable_per_channel_quantization_for_dense_layers)
        C.Calibrator.calibrate_and_quantize = patched
        return self

    def __exit__(self, *exc):
        self.C.Calibrator.calibrate_and_quantize = self.orig


def tfc(weights, mode, cal, tag, split=(), calibrate_only=False):
    import tensorflow as tf
    import gz_graphs
    z = np.load(weights)
    W = {k: z[k].astype(np.float32) for k in z.files}
    ga, gb = gz_graphs.build_fns(W, tf, split)
    ht, et, R = cal
    out = {}
    for name, fn, rep in (("A", ga, lambda: ([h] for h in ht)), ("B", gb, lambda: ([e, r[None]] for e, r in zip(et, R)))):
        conv = tf.lite.TFLiteConverter.from_concrete_functions([fn.get_concrete_function()], fn)
        conv._experimental_calibrate_only = calibrate_only
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep
        if mode == "tfc8":
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            conv.inference_input_type = tf.int8
            conv.inference_output_type = tf.int8
        else:
            conv.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
            conv.inference_input_type = tf.int16
            conv.inference_output_type = tf.int16
        if calibrate_only:                  # float model with min/max only: no int16 input/output conversion
            conv.inference_input_type = tf.float32
            conv.inference_output_type = tf.float32
        b = conv.convert()
        if calibrate_only:
            out[name] = bytes(b)
            continue
        p = out_path(QDIR / f"gaze_{name}_{tag}.tflite")
        p.write_bytes(b)
        out[name] = str(p)
        print("wrote", p, len(b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--weights", default=str(BUILD / "weights_control_s0.npz"))
    ap.add_argument("--float-tag", default="control_s0")
    ap.add_argument("--n-calib", type=int, default=6000)
    ap.add_argument("--calib-trim", type=float, default=1.0, help="drop calibration frames above this quantile of per-frame max |feature|")
    ap.add_argument("--split", default="", help="linear kinds computed as hi + lo int8-weight FCs (gz_graphs.split_weight)")
    ap.add_argument("--range-rule", default="", help="edit calibrated ranges before quantisation: " + ", ".join(RANGE_RULES))
    a = ap.parse_args()
    fd = dict(tag=a.float_tag, A=str(BUILD / "graphs" / f"gaze_A_{a.float_tag}_f32.tflite"), B=str(BUILD / "graphs" / f"gaze_B_{a.float_tag}_f32.tflite"))
    cal = calib_inputs(a.weights, a.n_calib, fd, a.calib_trim)
    if a.mode not in ("tfc8", "tfc16"):
        raise SystemExit("mode must be tfc8 or tfc16 (mixed precision: gz_mixed.py)")
    split = [k for k in a.split.split(",") if k]
    info = dict(mode=a.mode, weights=a.weights, n_calib=a.n_calib, split=a.split, calib_trim=a.calib_trim, range_rule=a.range_rule)
    if a.range_rule:
        if a.mode != "tfc16":
            raise SystemExit("--range-rule needs --mode tfc16")
        cal_u = tfc(a.weights, a.mode, calib_inputs(a.weights, a.n_calib, fd, 1.0), a.tag, split, calibrate_only=True)
        with _RangeEdit([cal_u["A"], cal_u["B"]], RANGE_RULES[a.range_rule]) as ed:
            out = tfc(a.weights, a.mode, cal, a.tag, split)
        info.update(range_params=RANGE_RULES[a.range_rule], range_edits=dict(A=ed.logs[0], B=ed.logs[1]))
    else:
        out = tfc(a.weights, a.mode, cal, a.tag, split)
    info["files"] = out
    out_path(QDIR / f"{a.tag}.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
