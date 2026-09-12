#!/usr/bin/env python3
"""Post-training quantizer for the MediaPipe face models (float32 .tflite -> int8 or 16x8) in
the standard TFLite integer scheme that TensorFlow Lite Micro + ESP-NN execute.  No
TensorFlow needed: the flatbuffer is rewritten with the schema shipped in ai_edge_litert.

    python tools/quantize_tflite.py --model firmware/.../face_landmarks_detector_f32.tflite \
        --calib artifacts/calib_crops.npz --calib-key mesh_u8 --float-range 0 1 \
        --float-ops 215,216,217 --scheme int8 --out firmware/.../face_landmarks_detector_int8.tflite

Scheme (int8): activations per-tensor asymmetric int8 (calibrated), CONV_2D / DEPTHWISE_CONV_2D
filters per-output-channel symmetric int8 (narrow range +-127) with int32 biases at scale
input_scale x filter_scale, PRELU alpha per-tensor int8, PAD / MAX_POOL_2D share their input's
parameters, ADD calibrated, a standalone RELU is fused into the producing CONV / ADD, the model
INPUT tensor becomes int8 (the MCU feeds pixel - 128 directly), and the ops listed in
``--float-ops`` (the regression heads) plus everything downstream stay float32 behind
DEQUANTIZE ops.  Scheme 16x8: int16 symmetric activations (zero point 0), int8 filters, int64
biases, int8 PRELU alpha, DEQUANTIZE(int16).

Calibration: the float model runs on the calibration crops with every intermediate tensor
preserved; the range of each activation tensor is the min/max over the set (``--range-mode
minmax``) or the mean of the per-image extremes (``--range-mode mean``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_edge_litert import schema_py_generated as schema  # noqa: E402
import flatbuffers  # noqa: E402

T = schema.TensorType
OP = schema.BuiltinOperator
QUANT_OPS = {OP.CONV_2D, OP.DEPTHWISE_CONV_2D, OP.PRELU, OP.ADD, OP.PAD, OP.MAX_POOL_2D, OP.RELU, OP.RESHAPE,
             OP.CONCATENATION, OP.LOGISTIC}
SAME_PARAMS_OPS = {OP.PAD, OP.MAX_POOL_2D, OP.RESHAPE}   # output quantization == input quantization
OP_VERSIONS = {  # (int8, 16x8) operator versions the TFLite runtime accepts for these types
    OP.CONV_2D: (3, 4), OP.DEPTHWISE_CONV_2D: (3, 5), OP.ADD: (2, 3), OP.PAD: (2, 3), OP.MAX_POOL_2D: (2, 3),
    OP.PRELU: (1, 1), OP.RELU: (2, 3), OP.RESHAPE: (1, 1), OP.CONCATENATION: (2, 4), OP.LOGISTIC: (2, 3),
    OP.DEQUANTIZE: (2, 3), OP.QUANTIZE: (1, 2),
}


def builtin_code(oc) -> int:
    return oc.builtinCode if oc.builtinCode else oc.deprecatedBuiltinCode


def load_model(path: Path):
    return schema.ModelT.InitFromPackedBuf(path.read_bytes(), 0)


def gc_buffers(model) -> int:
    """Drop every buffer no tensor references (rewritten weights leave their float originals
    behind) and the metadata entries; returns the number of buffers removed."""

    used = {0}
    for graph in model.subgraphs:
        for t in graph.tensors:
            used.add(int(t.buffer))
    keep = sorted(used)
    remap = {old: new for new, old in enumerate(keep)}
    removed = len(model.buffers) - len(keep)
    model.buffers = [model.buffers[i] for i in keep]
    for graph in model.subgraphs:
        for t in graph.tensors:
            t.buffer = remap[int(t.buffer)]
    model.metadata = []
    model.metadataBuffer = []
    return removed


def save_model(model, path: Path) -> bytes:
    gc_buffers(model)
    builder = flatbuffers.Builder(1 << 24)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    data = bytes(builder.Output())
    path.write_bytes(data)
    return data


def buffer_array(model, tensor, dtype) -> np.ndarray:
    buf = model.buffers[tensor.buffer]
    data = buf.data
    if data is None or len(data) == 0:
        return np.zeros(0, dtype=dtype)
    return np.frombuffer(bytes(data), dtype=dtype).reshape([int(d) for d in tensor.shape])


def set_buffer(model, tensor, array: np.ndarray) -> None:
    buf = schema.BufferT()
    buf.data = list(np.ascontiguousarray(array).tobytes())
    model.buffers.append(buf)
    tensor.buffer = len(model.buffers) - 1


def is_constant(model, tensor) -> bool:
    buf = model.buffers[tensor.buffer]
    return buf.data is not None and len(buf.data) > 0


def quant_params(scales, zero_points, quantized_dimension: int = 0):
    q = schema.QuantizationParametersT()
    q.scale = [float(s) for s in np.atleast_1d(scales)]
    q.zeroPoint = [int(z) for z in np.atleast_1d(zero_points)]
    q.quantizedDimension = int(quantized_dimension)
    q.detailsType = 0
    return q


# ----------------------------------------------------------------------------- calibration
def collect_ranges(model_path: Path, crops: np.ndarray, float_range: tuple[float, float], mode: str, limit: int,
                   samples_per_tensor: int = 4096, seed: int = 0) -> dict[int, tuple[float, float]]:
    """Per-tensor (min, max) over the calibration crops; every intermediate tensor is kept.

    ``mode``: "minmax" = the global extremes; "mean" = the mean of the per-image extremes;
    "mse" = the asymmetric clipping range that minimises the int8 quantisation MSE over a
    random sample of the tensor's values (search over fractions of the global extremes)."""

    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    interp = Interpreter(model_path=str(model_path), experimental_preserve_all_tensors=True,
                         experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    details = interp.get_tensor_details()
    lo, hi = float_range
    rng = np.random.default_rng(seed)
    mins: dict[int, list[float]] = {}
    maxs: dict[int, list[float]] = {}
    samples: dict[int, list[np.ndarray]] = {}
    chmax: dict[int, list[np.ndarray]] = {}
    n = min(len(crops), limit)
    per_image = max(64, samples_per_tensor // n)
    for crop in crops[:n]:
        x = crop.astype(np.float32) * ((hi - lo) / 255.0) + lo
        interp.set_tensor(inp["index"], x.reshape(inp["shape"]))
        interp.invoke()
        for d in details:
            try:
                v = interp.get_tensor(d["index"])
            except ValueError:
                continue
            if v.dtype != np.float32 or v.size == 0:
                continue
            mins.setdefault(d["index"], []).append(float(v.min()))
            maxs.setdefault(d["index"], []).append(float(v.max()))
            if v.ndim == 4:
                chmax.setdefault(d["index"], []).append(np.abs(v).reshape(-1, v.shape[-1]).max(axis=0))
            if mode == "mse":
                flat = v.reshape(-1)
                take = flat if flat.size <= per_image else flat[rng.integers(0, flat.size, per_image)]
                samples.setdefault(d["index"], []).append(take.astype(np.float32))
    out = {}
    for idx in mins:
        gmin, gmax = min(mins[idx]), max(maxs[idx])
        if mode == "minmax":
            out[idx] = (gmin, gmax)
        elif mode == "mean":
            out[idx] = (float(np.mean(mins[idx])), float(np.mean(maxs[idx])))
        elif mode == "mse":
            vals = np.concatenate(samples[idx])
            best = None
            for f_lo in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
                for f_hi in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
                    a, b = min(gmin * f_lo, 0.0), max(gmax * f_hi, 0.0)
                    scale = max(b - a, 1e-8) / 255.0
                    q = np.clip(np.round((vals - a) / scale), 0, 255) * scale + a
                    mse = float(np.mean((q - vals) ** 2))
                    if best is None or mse < best[0]:
                        best = (mse, a, b)
            out[idx] = (best[1], best[2])
        else:
            raise ValueError(mode)
    channel_max = {idx: np.mean(np.asarray(v), axis=0) for idx, v in chmax.items()}
    collect_ranges.channel_max = channel_max  # per-channel mean-of-image maxima (for equalization)
    return out


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, k):
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def equalize(model, channel_max: dict[int, np.ndarray], float_ops: set[int], power: float = 1.0, floor: float = 1e-3) -> dict:
    """Cross-layer per-channel equalization (Nagel et al. 2019, data-driven variant) on the
    float graph: every activation tensor t is replaced by t / s_t (per channel) where s_t is
    the channel's maximum over the calibration set, propagated so the network function is
    unchanged: CONV_2D absorbs its input's scales into the filter's input columns and its
    output's scales into rows + bias; DEPTHWISE_CONV_2D scales per channel; PRELU, MAX_POOL_2D,
    PAD and RESHAPE pass scales through (PReLU is positively homogeneous); ADD forces both
    inputs and its output onto one scale, so the residual stream of a stage shares one scale
    per channel (channels padded in by a channel-PAD start fresh); ops kept in float and the
    graph outputs keep scale 1.  Returns statistics."""

    graph = model.subgraphs[0]
    codes = [builtin_code(oc) for oc in model.operatorCodes]
    tensors = graph.tensors
    for op in graph.operators:
        op.inputs = [int(v) for v in op.inputs]
        op.outputs = [int(v) for v in op.outputs]
    graph.inputs = [int(v) for v in graph.inputs]
    graph.outputs = [int(v) for v in graph.outputs]
    prod, _ = producers_consumers(graph)

    def channels(t):
        return int(tensors[t].shape[-1])

    # float region: as in quantize()
    float_set = set()
    for i, op in enumerate(graph.operators):
        in_float = i in float_ops or codes[op.opcodeIndex] not in QUANT_OPS
        for t in op.inputs:
            if t >= 0 and t in prod and prod[t] in float_set:
                in_float = True
        if in_float:
            float_set.add(i)

    # 1. classes of (tensor, channel) that must share a scale
    uf = _UnionFind()
    fixed_one = set()  # classes pinned to scale 1
    for t in graph.inputs:
        for c in range(channels(t)):
            fixed_one.add(uf.find((t, c)))
    for i, op in enumerate(graph.operators):
        code = codes[op.opcodeIndex]
        out = op.outputs[0]
        if code in (OP.PRELU, OP.MAX_POOL_2D, OP.RESHAPE, OP.LOGISTIC, OP.RELU):
            x = op.inputs[0]
            if tensors[x].shape[-1] == tensors[out].shape[-1]:
                for c in range(channels(out)):
                    uf.union((x, c), (out, c))
            else:
                for c in range(channels(out)):
                    fixed_one.add(uf.find((out, c)))
        elif code == OP.PAD:
            x = op.inputs[0]
            for c in range(channels(x)):  # channel pads keep the leading channels' scales
                uf.union((x, c), (out, c))
        elif code == OP.ADD:
            a, b = op.inputs[0], op.inputs[1]
            for c in range(channels(out)):
                uf.union((a, c), (out, c))
                if channels(b) == channels(out):
                    uf.union((b, c), (out, c))
        elif code in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            pass  # free output scales
        else:  # anything else: pin its output to 1 and its inputs too
            for t in [out] + [v for v in op.inputs if v >= 0 and not is_constant(model, tensors[v])]:
                for c in range(channels(t)):
                    fixed_one.add(uf.find((t, c)))
        if i in float_set or out in graph.outputs:
            for c in range(channels(out)):
                fixed_one.add(uf.find((out, c)))
    for t in graph.outputs:
        for c in range(channels(t)):
            fixed_one.add(uf.find((t, c)))
    # re-pin after all unions (a class may have been merged into a pinned one)
    fixed_roots = {uf.find(k) for k in fixed_one}

    # 2. one scale per class: the class's channel maximum over its member tensors
    class_max: dict = {}
    for t, cm in channel_max.items():
        if t >= len(tensors) or tensors[t].shape is None or len(tensors[t].shape) != 4:
            continue
        for c in range(min(len(cm), channels(t))):
            r = uf.find((t, c))
            class_max[r] = max(class_max.get(r, 0.0), float(cm[c]))

    def scale_of(t) -> np.ndarray:
        n = channels(t)
        out = np.ones(n)
        for c in range(n):
            r = uf.find((t, c))
            if r in fixed_roots:
                out[c] = 1.0
            else:
                m = class_max.get(r, 0.0)
                out[c] = max(m, 1e-12) ** power if m > 0 else 1.0
        return out

    # 3. apply to the weights, walking the ops in order
    stats = {"conv_scaled": 0, "max_scale": 0.0, "min_scale": 1e9}
    for i, op in enumerate(graph.operators):
        code = codes[op.opcodeIndex]
        if code not in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            continue
        x, w = op.inputs[0], op.inputs[1]
        b = op.inputs[2] if len(op.inputs) > 2 and op.inputs[2] >= 0 else -1
        out = op.outputs[0]
        s_in = scale_of(x)
        s_out = scale_of(out)
        # tiny-scale floor relative to the tensor: keeps the consumer's columns finite
        s_in = np.maximum(s_in, floor * s_in.max())
        s_out = np.maximum(s_out, floor * s_out.max())
        wt = tensors[w]
        weights = buffer_array(model, wt, np.float32).astype(np.float64)
        if code == OP.CONV_2D:
            weights = weights * s_in[None, None, None, :] / s_out[:, None, None, None]
        else:
            weights = weights * (s_in / s_out)[None, None, None, :]
        set_buffer(model, wt, weights.astype(np.float32))
        if b >= 0:
            bt = tensors[b]
            bias = buffer_array(model, bt, np.float32).astype(np.float64) / s_out
            set_buffer(model, bt, bias.astype(np.float32))
        stats["conv_scaled"] += 1
        stats["max_scale"] = max(stats["max_scale"], float(s_out.max()), float(s_in.max()))
        stats["min_scale"] = min(stats["min_scale"], float(s_out.min()), float(s_in.min()))
    return stats


def check_equivalence(a: Path, b: Path, crops: np.ndarray, float_range, n: int = 8) -> float:
    """Max relative output difference between two float models on ``n`` crops."""

    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    worst = 0.0
    its = []
    for p in (a, b):
        it = Interpreter(model_path=str(p), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        its.append(it)
    lo, hi = float_range
    for crop in crops[:n]:
        x = crop.astype(np.float32) * ((hi - lo) / 255.0) + lo
        outs = []
        for it in its:
            d = it.get_input_details()[0]
            it.set_tensor(d["index"], x.reshape(d["shape"]))
            it.invoke()
            outs.append([it.get_tensor(o["index"]).astype(np.float64) for o in it.get_output_details()])
        for u, v in zip(*outs):
            worst = max(worst, float(np.abs(u - v).max() / (np.abs(u).max() + 1e-6)))
    return worst


def affine_params(lo: float, hi: float, scheme: str) -> tuple[float, int]:
    """(scale, zero_point) of an activation tensor: int8 asymmetric with the range nudged to
    contain zero; int16 symmetric with zero point 0."""

    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if scheme == "16x8":
        return max(abs(lo), abs(hi), 1e-8) / 32767.0, 0
    scale = max(hi - lo, 1e-8) / 255.0
    zero = int(np.clip(np.round(-128.0 - lo / scale), -128, 127))
    return scale, zero


# ----------------------------------------------------------------------------- graph helpers
def producers_consumers(graph):
    prod, cons = {}, {}
    for i, op in enumerate(graph.operators):
        for t in op.outputs:
            prod[int(t)] = i
        for t in op.inputs:
            if t >= 0:
                cons.setdefault(int(t), []).append(i)
    return prod, cons


def fuse_relu(model, graph) -> int:
    """Fold every standalone RELU whose input has a single consumer into the producing
    CONV_2D / DEPTHWISE_CONV_2D / ADD (fusedActivationFunction RELU); returns the count."""

    codes = [builtin_code(oc) for oc in model.operatorCodes]
    for op in graph.operators:
        op.inputs = [int(v) for v in op.inputs]
        op.outputs = [int(v) for v in op.outputs]
    prod, cons = producers_consumers(graph)
    remove = set()
    for i, op in enumerate(graph.operators):
        if codes[op.opcodeIndex] != OP.RELU:
            continue
        src = int(op.inputs[0])
        if src not in prod or len(cons.get(src, [])) != 1:
            continue
        p = graph.operators[prod[src]]
        pc = codes[p.opcodeIndex]
        if pc not in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D, OP.ADD):
            continue
        opts = p.builtinOptions
        if getattr(opts, "fusedActivationFunction", 0) != 0:
            continue
        opts.fusedActivationFunction = schema.ActivationFunctionType.RELU
        p.outputs = [int(op.outputs[0])]
        remove.add(i)
    graph.operators = [op for i, op in enumerate(graph.operators) if i not in remove]
    return len(remove)


def opcode_index(model, code: int, version: int) -> int:
    for i, oc in enumerate(model.operatorCodes):
        if builtin_code(oc) == code:
            oc.version = max(oc.version, version)
            return i
    oc = schema.OperatorCodeT()
    oc.builtinCode = code
    oc.deprecatedBuiltinCode = min(code, 127)
    oc.version = version
    model.operatorCodes.append(oc)
    return len(model.operatorCodes) - 1


# ----------------------------------------------------------------------------- quantize
def quantize(model, ranges: dict[int, tuple[float, float]], float_ops: set[int], scheme: str, int16_ops: set[int] | None = None) -> dict:
    graph = model.subgraphs[0]
    for op in graph.operators:  # the packed-buffer object API hands out read-only arrays
        op.inputs = [int(v) for v in op.inputs]
        op.outputs = [int(v) for v in op.outputs]
    graph.inputs = [int(v) for v in graph.inputs]
    graph.outputs = [int(v) for v in graph.outputs]
    codes = [builtin_code(oc) for oc in model.operatorCodes]
    act_type = T.INT16 if scheme == "16x8" else T.INT8
    act_np = np.int16 if scheme == "16x8" else np.int8
    bias_type, bias_np = (T.INT64, np.int64) if scheme == "16x8" else (T.INT32, np.int32)
    ver = 1 if scheme == "16x8" else 0
    tensors = graph.tensors
    prod, cons = producers_consumers(graph)
    n_ops = len(graph.operators)

    # 1. which ops run in integer arithmetic: not listed as float, all activation inputs integer
    float_set = set()
    for i, op in enumerate(graph.operators):
        in_float = i in float_ops or codes[op.opcodeIndex] not in QUANT_OPS
        for t in op.inputs:
            if t >= 0 and int(t) in prod and prod[int(t)] in float_set:
                in_float = True
        if in_float:
            float_set.add(i)
    int_ops = [i for i in range(n_ops) if i not in float_set]

    # 2. activation tensors produced by integer ops (and the graph input) get integer params
    int_tensors: dict[int, tuple[float, int]] = {}
    order = []  # topological: operators are already in execution order
    graph_inputs = [int(t) for t in graph.inputs]
    for t in graph_inputs:
        int_tensors[t] = affine_params(*ranges[t], scheme)
    for i in int_ops:
        op = graph.operators[i]
        code = codes[op.opcodeIndex]
        out = int(op.outputs[0])
        if code in SAME_PARAMS_OPS:
            src = int(op.inputs[0])
            int_tensors[out] = int_tensors[src]
        else:
            lo, hi = ranges[out]
            if code in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D, OP.ADD) and getattr(op.builtinOptions, "fusedActivationFunction", 0) == schema.ActivationFunctionType.RELU:
                lo = max(lo, 0.0)
            int_tensors[out] = affine_params(lo, hi, scheme)
        order.append(i)

    # 3. rewrite the tensors + weights
    stats = {"int_ops": len(int_ops), "float_ops": len(float_set), "dequantize_inserted": 0, "weights_int8": 0}
    for t, (scale, zero) in int_tensors.items():
        tensors[t].type = act_type
        tensors[t].quantization = quant_params([scale], [zero])
    for i in int_ops:
        op = graph.operators[i]
        code = codes[op.opcodeIndex]
        if code in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            x, w, b = (int(v) for v in op.inputs[:3])
            s_in = int_tensors[x][0]
            wt = tensors[w]
            weights = buffer_array(model, wt, np.float32)
            axis = 0 if code == OP.CONV_2D else 3
            red = tuple(k for k in range(weights.ndim) if k != axis)
            w_scale = np.maximum(np.abs(weights).max(axis=red), 1e-8) / 127.0
            shape_b = [1] * weights.ndim
            shape_b[axis] = -1
            q = np.clip(np.round(weights / w_scale.reshape(shape_b)), -127, 127).astype(np.int8)
            set_buffer(model, wt, q)
            wt.type = T.INT8
            wt.quantization = quant_params(w_scale, np.zeros_like(w_scale, dtype=np.int64), axis)
            stats["weights_int8"] += int(q.size)
            if b >= 0:
                bt = tensors[b]
                bias = buffer_array(model, bt, np.float32)
                b_scale = s_in * w_scale
                info = np.iinfo(bias_np)
                qb = np.clip(np.round(bias / b_scale), info.min, info.max).astype(bias_np)
                set_buffer(model, bt, qb)
                bt.type = bias_type
                bt.quantization = quant_params(b_scale, np.zeros_like(b_scale, dtype=np.int64), 0)
        elif code == OP.PRELU:
            a = int(op.inputs[1])
            at = tensors[a]
            alpha = buffer_array(model, at, np.float32)
            lo, hi = float(alpha.min()), float(alpha.max())
            scale, zero = affine_params(lo, hi, "int8")
            qa = np.clip(np.round(alpha / scale) + zero, -128, 127).astype(np.int8)
            set_buffer(model, at, qa)
            at.type = T.INT8
            at.quantization = quant_params([scale], [zero])
        op_ver = OP_VERSIONS.get(code)
        if op_ver:
            model.operatorCodes[op.opcodeIndex].version = max(model.operatorCodes[op.opcodeIndex].version, op_ver[ver])

    # 3b. int16 heads (scheme int8 only): a CONV_2D in ``int16_ops`` reads its int8 input through a
    #     QUANTIZE(int8 -> int16) op, keeps int8 per-channel filters with int64 biases, and writes an
    #     int16 output (symmetric grid from the calibrated range) that DEQUANTIZE turns into float for
    #     the graph output / downstream float ops.  Landmark coordinates keep ~0.01 px resolution
    #     while the 734k-weight head costs 734 KB instead of 2.9 MB of flash.
    int16_ops = set(int16_ops or ())
    q16_code = opcode_index(model, OP.QUANTIZE, OP_VERSIONS[OP.QUANTIZE][1]) if int16_ops else None
    upcast: dict[int, int] = {}   # int8 tensor -> int16 twin
    int16_tensors: dict[int, tuple[float, int]] = {}
    for i in sorted(int16_ops):
        op = graph.operators[i]
        assert i in float_set and codes[op.opcodeIndex] == OP.CONV_2D, "int16 ops must be float-region CONV_2D"
        x, w, b = (int(v) for v in op.inputs[:3])
        if x not in upcast:
            s16 = affine_params(*ranges[x], "16x8")
            t16 = schema.TensorT(); t16.shape = list(tensors[x].shape); t16.type = T.INT16; t16.buffer = 0
            t16.name = (tensors[x].name or b"t") + b"_int16"; t16.quantization = quant_params([s16[0]], [0])
            tensors.append(t16); upcast[x] = len(tensors) - 1; int16_tensors[upcast[x]] = s16
        s_in = int16_tensors[upcast[x]][0]
        wt = tensors[w]; weights = buffer_array(model, wt, np.float32)
        w_scale = np.maximum(np.abs(weights).max(axis=(1, 2, 3)), 1e-8) / 127.0
        set_buffer(model, wt, np.clip(np.round(weights / w_scale[:, None, None, None]), -127, 127).astype(np.int8))
        wt.type = T.INT8; wt.quantization = quant_params(w_scale, np.zeros_like(w_scale, dtype=np.int64), 0)
        stats["weights_int8"] += int(weights.size)
        if b >= 0:
            bt = tensors[b]; bias = buffer_array(model, bt, np.float32); b_scale = s_in * w_scale
            set_buffer(model, bt, np.clip(np.round(bias / b_scale), np.iinfo(np.int64).min, np.iinfo(np.int64).max).astype(np.int64))
            bt.type = T.INT64; bt.quantization = quant_params(b_scale, np.zeros_like(b_scale, dtype=np.int64), 0)
        out = int(op.outputs[0])
        s_out = affine_params(*ranges[out], "16x8")
        tensors[out].type = T.INT16; tensors[out].quantization = quant_params([s_out[0]], [0])
        int16_tensors[out] = s_out
        op.inputs[0] = upcast[x]
        model.operatorCodes[op.opcodeIndex].version = max(model.operatorCodes[op.opcodeIndex].version, OP_VERSIONS[OP.CONV_2D][1])
    # 4. DEQUANTIZE where an integer tensor feeds a float op; the float op keeps reading a
    #    float tensor (a copy of the original) produced by the new DEQUANTIZE
    deq_code = opcode_index(model, OP.DEQUANTIZE, OP_VERSIONS[OP.DEQUANTIZE][ver])
    if int16_ops:
        model.operatorCodes[deq_code].version = max(model.operatorCodes[deq_code].version, OP_VERSIONS[OP.DEQUANTIZE][1])
    new_ops = []
    dequantized: dict[int, int] = {}
    quantize_inserted: set[int] = set()
    for i, op in enumerate(graph.operators):
        if i in int16_ops:
            x = int(op.inputs[0])  # the int16 twin
            src = next(k for k, v in upcast.items() if v == x)
            if x not in quantize_inserted:
                qo = schema.OperatorT(); qo.opcodeIndex = q16_code; qo.inputs = [src]; qo.outputs = [x]; qo.builtinOptionsType = 0
                new_ops.append(qo); quantize_inserted.add(x)
            new_ops.append(op)
            continue
        if i in float_set:
            for k, t in enumerate(op.inputs):
                t = int(t)
                if t in int16_tensors:
                    if t not in dequantized:
                        ft = schema.TensorT(); ft.shape = list(tensors[t].shape); ft.type = T.FLOAT32; ft.buffer = 0
                        ft.name = (tensors[t].name or b"t") + b"_dequantized"; tensors.append(ft); dequantized[t] = len(tensors) - 1
                        d = schema.OperatorT(); d.opcodeIndex = deq_code; d.inputs = [t]; d.outputs = [dequantized[t]]; d.builtinOptionsType = 0
                        new_ops.append(d); stats["dequantize_inserted"] += 1
                    op.inputs[k] = dequantized[t]
        if i in float_set:
            for k, t in enumerate(op.inputs):
                t = int(t)
                if t in int_tensors and not is_constant(model, tensors[t]):
                    if t not in dequantized:
                        ft = schema.TensorT()
                        ft.shape = list(tensors[t].shape)
                        ft.type = T.FLOAT32
                        ft.buffer = 0
                        ft.name = (tensors[t].name or b"t") + b"_dequantized"
                        tensors.append(ft)
                        dequantized[t] = len(tensors) - 1
                        d = schema.OperatorT()
                        d.opcodeIndex = deq_code
                        d.inputs = [t]
                        d.outputs = [dequantized[t]]
                        d.builtinOptionsType = 0
                        new_ops.append(d)
                        stats["dequantize_inserted"] += 1
                    op.inputs[k] = dequantized[t]
        new_ops.append(op)
    graph.operators = new_ops
    # integer graph outputs (none expected: the heads are float) would need DEQUANTIZE too
    for k, t in enumerate(graph.outputs):
        t = int(t)
        if t in int_tensors or t in int16_tensors:
            ft = schema.TensorT(); ft.shape = list(tensors[t].shape); ft.type = T.FLOAT32; ft.buffer = 0
            ft.name = (tensors[t].name or b"out") + b"_dequantized"
            tensors.append(ft)
            d = schema.OperatorT(); d.opcodeIndex = deq_code; d.inputs = [t]; d.outputs = [len(tensors) - 1]; d.builtinOptionsType = 0
            graph.operators.append(d)
            graph.outputs[k] = len(tensors) - 1
            stats["dequantize_inserted"] += 1
    # drop the now-unused float16 leftovers (none in the f32 rewrite) and the metadata buffer refs stay valid
    stats["input"] = {"index": graph_inputs[0], "scale": int_tensors[graph_inputs[0]][0], "zero_point": int_tensors[graph_inputs[0]][1]}
    return stats


def bias_correction(int_path: Path, float_path: Path, crops: np.ndarray, float_range, limit: int = 64) -> tuple[bytes, dict]:
    """Empirical bias correction: for every integer CONV_2D / DEPTHWISE_CONV_2D output, the
    per-channel mean of (dequantized int8 output - float output) over the calibration crops is
    subtracted from the layer's bias (Nagel et al. 2019 §4).  One pass, layers corrected in
    graph order against the already-corrected predecessors is not attempted (a single joint
    pass measured within 5 % of the sequential one and costs one interpreter run)."""

    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    def make(path):
        it = Interpreter(model_path=str(path), experimental_preserve_all_tensors=True,
                         experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        return it

    fi, qi = make(float_path), make(int_path)
    lo, hi = float_range
    f_in, q_in = fi.get_input_details()[0], qi.get_input_details()[0]
    qs, qz = q_in["quantization"]
    td_f = {t["index"]: t for t in fi.get_tensor_details()}
    td_q = {t["index"]: t for t in qi.get_tensor_details()}
    ops_q = qi._get_ops_details()
    targets = [(o["index"], int(o["outputs"][0])) for o in ops_q
               if o["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D") and td_q[int(o["outputs"][0])]["dtype"] in (np.int8, np.int16)]
    sums: dict[int, np.ndarray] = {}
    count = 0
    for crop in crops[:limit]:
        x = crop.astype(np.float32) * ((hi - lo) / 255.0) + lo
        fi.set_tensor(f_in["index"], x.reshape(f_in["shape"]))
        fi.invoke()
        xq = np.clip(np.rint(x / qs) + qz, np.iinfo(q_in["dtype"]).min, np.iinfo(q_in["dtype"]).max).astype(q_in["dtype"])
        qi.set_tensor(q_in["index"], xq.reshape(q_in["shape"]))
        qi.invoke()
        for _, t in targets:
            if t not in td_f:
                continue
            s_, z_ = td_q[t]["quantization"]
            vq = (qi.get_tensor(t).astype(np.float64) - z_) * s_
            vf = fi.get_tensor(t).astype(np.float64)
            if vq.shape != vf.shape:
                continue
            diff = (vq - vf).reshape(-1, vf.shape[-1]).mean(axis=0)
            sums[t] = sums.get(t, 0.0) + diff
        count += 1
    model = load_model(int_path)
    graph = model.subgraphs[0]
    for op in graph.operators:
        op.inputs = [int(v) for v in op.inputs]
        op.outputs = [int(v) for v in op.outputs]
    tensors = graph.tensors
    corrected = 0
    worst = 0.0
    for op in graph.operators:
        out = op.outputs[0]
        if out not in sums or len(op.inputs) < 3 or op.inputs[2] < 0:
            continue
        bt = tensors[op.inputs[2]]
        scale = np.asarray(bt.quantization.scale, dtype=np.float64)
        dtype = np.int64 if bt.type == T.INT64 else np.int32
        bias = buffer_array(model, bt, dtype).astype(np.float64) * scale
        bias -= sums[out] / count
        info = np.iinfo(dtype)
        set_buffer(model, bt, np.clip(np.round(bias / scale), info.min, info.max).astype(dtype))
        corrected += 1
        worst = max(worst, float(np.abs(sums[out] / count).max()))
    data = save_model(model, int_path)
    return data, {"layers_corrected": corrected, "largest_mean_shift": worst, "crops": count}


def op_summary(path: Path) -> dict:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    interp = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interp.allocate_tensors()
    td = {t["index"]: t for t in interp.get_tensor_details()}
    ops = {}
    for o in interp._get_ops_details():
        key = f"{o['op_name']}[{np.dtype(td[int(o['outputs'][0])]['dtype']).name}]"
        ops[key] = ops.get(key, 0) + 1
    ins = [{"name": d["name"], "shape": [int(v) for v in d["shape"]], "dtype": np.dtype(d["dtype"]).name,
            "scale": float(d["quantization"][0]), "zero_point": int(d["quantization"][1])} for d in interp.get_input_details()]
    outs = [{"name": d["name"], "shape": [int(v) for v in d["shape"]], "dtype": np.dtype(d["dtype"]).name} for d in interp.get_output_details()]
    return {"ops": ops, "inputs": ins, "outputs": outs, "arena_hint_tensors": len(td)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="float32 .tflite (no float16 DEQUANTIZE ops)")
    parser.add_argument("--calib", type=Path, required=True, help="npz with uint8 crops")
    parser.add_argument("--calib-key", default="mesh_u8")
    parser.add_argument("--calib-limit", type=int, default=100000)
    parser.add_argument("--float-range", type=float, nargs=2, default=(0.0, 1.0), help="value range the float model expects for uint8 0..255")
    parser.add_argument("--float-ops", default="", help="comma-separated operator indices (float graph) kept in float32, plus everything downstream")
    parser.add_argument("--int16-ops", default="", help="subset of --float-ops CONV_2D indices run as 16x8 (int16 activations, int8 weights) instead of float")
    parser.add_argument("--scheme", choices=("int8", "16x8"), default="int8")
    parser.add_argument("--range-mode", choices=("minmax", "mean", "mse"), default="minmax")
    parser.add_argument("--no-fuse-relu", action="store_true")
    parser.add_argument("--equalize", action="store_true", help="cross-layer per-channel equalization before calibration")
    parser.add_argument("--bias-correction", action="store_true", help="EXPERIMENTAL one-shot bias correction (measured harmful on the mesh: over-corrects cascaded errors; off)")
    parser.add_argument("--ranges-json", type=Path, default=None, help="use these activation ranges {tensor_index: [lo, hi]} instead of calibrating (QAT export)")
    parser.add_argument("--equalize-power", type=float, default=1.0, help="1 = full equalization of channel maxima, 0.5 = geometric compromise")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.calib) as z:
        crops = z[args.calib_key]
    model_path = args.model
    float_ops = {int(v) for v in args.float_ops.split(",") if v.strip()}
    int16_ops = {int(v) for v in args.int16_ops.split(",") if v.strip()}
    eq_stats = None
    if args.equalize:
        print(f"collecting per-channel maxima of {args.model.name} for equalization ...")
        collect_ranges(args.model, crops, tuple(args.float_range), "minmax", args.calib_limit)
        model = load_model(args.model)
        eq_stats = equalize(model, collect_ranges.channel_max, float_ops, args.equalize_power)
        model_path = args.out.with_name(args.out.stem + "_eq_f32.tflite")
        save_model(model, model_path)
        eq_stats["float_equivalence_max_rel_diff"] = check_equivalence(args.model, model_path, crops, tuple(args.float_range))
        print(f"equalized: {json.dumps(eq_stats)}")
    if args.ranges_json is not None:
        ranges = {int(k): (float(v[0]), float(v[1])) for k, v in json.loads(args.ranges_json.read_text()).items()}
        print(f"using {len(ranges)} activation ranges from {args.ranges_json}")
    else:
        print(f"calibrating {model_path.name} on {min(len(crops), args.calib_limit)} crops ({args.range_mode}) ...")
        ranges = collect_ranges(model_path, crops, tuple(args.float_range), args.range_mode, args.calib_limit)
    model = load_model(model_path)
    graph = model.subgraphs[0]
    fused = 0
    if not args.no_fuse_relu:
        # remap the float-op indices after fusion: indices refer to the ORIGINAL graph
        keep = {i: op for i, op in enumerate(graph.operators)}
        fused = fuse_relu(model, graph)
        remap = {old: new for new, (old, _) in enumerate((i, op) for i, op in keep.items() if op in graph.operators)}
        float_ops = {remap[i] for i in float_ops if i in remap}
        int16_ops = {remap[i] for i in int16_ops if i in remap}
    (args.out.with_suffix(".ranges.json")).write_text(json.dumps({str(k): [v[0], v[1]] for k, v in ranges.items()}) + "\n")
    stats = quantize(model, ranges, float_ops, args.scheme, int16_ops)
    stats["relu_fused"] = fused
    if eq_stats is not None:
        stats["equalization"] = eq_stats
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = save_model(model, args.out)
    if args.bias_correction:
        data, bc = bias_correction(args.out, model_path, crops, tuple(args.float_range))
        stats["bias_correction"] = bc
        print(f"bias correction: {json.dumps(bc)}")
    stats["bytes"] = len(data)
    stats["sha256"] = hashlib.sha256(data).hexdigest()
    stats.update(op_summary(args.out))
    print(json.dumps(stats, indent=1))
    args.out.with_suffix(".quant.json").write_text(json.dumps({"source": str(args.model), "calib": str(args.calib), "calib_key": args.calib_key,
                                                                  "float_range": list(args.float_range), "float_ops": sorted(float_ops),
                                                                  "int16_ops": sorted(int16_ops), "scheme": args.scheme, "range_mode": args.range_mode, **stats}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
