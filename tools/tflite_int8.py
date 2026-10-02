#!/usr/bin/env python3
"""Write int8 TensorFlow Lite graphs directly (no TensorFlow): the exporter of the compact
on-device models.  The integer scheme is the standard one TFLite / TFLM / ESP-NN execute:
per-tensor asymmetric int8 activations, per-output-channel symmetric int8 filters (zero point 0,
+-127), int32 biases at input_scale * filter_scale, fused RELU / RELU6 as output clamps.

    g = GraphBuilder()
    x = g.input("crop", (1, 128, 128, 3), scale=1 / 255, zero_point=-128)
    y = g.conv2d(x, w, b, stride=2, act="RELU", out_scale=0.05, out_zp=-128)      # w: (O, kh, kw, I) float
    ...
    open("m.tflite", "wb").write(g.finish([y]))

Padding follows TFLite SAME (the extra row / column at the bottom / right for an even input at
stride 2); the PyTorch twin (tools/student_nets.py) pads the same way so the float, the
fake-quantized and the exported graphs agree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema

OP = schema.BuiltinOperator
TT = schema.TensorType
ACT = {"NONE": schema.ActivationFunctionType.NONE, "RELU": schema.ActivationFunctionType.RELU,
       "RELU6": schema.ActivationFunctionType.RELU6}
PAD = {"SAME": schema.Padding.SAME, "VALID": schema.Padding.VALID}
OP_VERSION = {OP.CONV_2D: 3, OP.DEPTHWISE_CONV_2D: 3, OP.ADD: 2, OP.FULLY_CONNECTED: 4, OP.RESHAPE: 1,
              OP.AVERAGE_POOL_2D: 2, OP.MAX_POOL_2D: 2, OP.CONCATENATION: 2, OP.MEAN: 2, OP.PAD: 2,
              OP.DEQUANTIZE: 2, OP.LOGISTIC: 2}


@dataclass
class Tensor:
    index: int
    shape: tuple
    scale: float
    zero_point: int


def quantize_filter(w: np.ndarray, axis: int, scales: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel symmetric int8 along ``axis`` (scale = max|w| / 127 unless given)."""
    moved = np.moveaxis(w, axis, 0).reshape(w.shape[axis], -1)
    if scales is None:
        scales = np.maximum(np.abs(moved).max(axis=1), 1e-12) / 127.0
    scales = np.asarray(scales, np.float64)
    shape = [1] * w.ndim
    shape[axis] = -1
    q = np.clip(np.round(w / scales.reshape(shape)), -127, 127).astype(np.int8)
    return q, scales.astype(np.float32)


def act_range(act: str, scale: float, zp: int) -> tuple[int, int]:
    lo, hi = -128, 127
    if act in ("RELU", "RELU6"):
        lo = max(lo, zp)
    if act == "RELU6":
        hi = min(hi, zp + int(round(6.0 / scale)))
    return lo, hi


class GraphBuilder:
    def __init__(self, description: str = "dms compact model"):
        self.model = schema.ModelT()
        self.model.version = 3
        self.model.description = description
        empty = schema.BufferT()
        empty.data = []
        self.model.buffers = [empty]
        self.model.operatorCodes = []
        self.graph = schema.SubGraphT()
        self.graph.tensors, self.graph.operators, self.graph.inputs, self.graph.outputs = [], [], [], []
        self.graph.name = "main"
        self.tensors: list[Tensor] = []

    # ------------------------------------------------------------------ tensors
    def _tensor(self, name: str, shape, ttype: int, scale=None, zero_point=None, data: np.ndarray | None = None,
                axis: int = 0) -> int:
        t = schema.TensorT()
        t.name = name
        t.shape = [int(s) for s in shape]
        t.type = ttype
        if data is not None:
            buf = schema.BufferT()
            buf.data = list(np.ascontiguousarray(data).tobytes())
            self.model.buffers.append(buf)
            t.buffer = len(self.model.buffers) - 1
        else:
            t.buffer = 0
        if scale is not None:
            q = schema.QuantizationParametersT()
            q.scale = [float(s) for s in np.atleast_1d(scale)]
            q.zeroPoint = [int(z) for z in np.atleast_1d(zero_point if zero_point is not None else 0)]
            if len(q.zeroPoint) == 1 and len(q.scale) > 1:
                q.zeroPoint = q.zeroPoint * len(q.scale)
            q.quantizedDimension = int(axis)
            t.quantization = q
        self.graph.tensors.append(t)
        idx = len(self.graph.tensors) - 1
        return idx

    def _act(self, name: str, shape, scale: float, zp: int) -> Tensor:
        idx = self._tensor(name, shape, TT.INT8, scale, zp)
        t = Tensor(idx, tuple(int(s) for s in shape), float(scale), int(zp))
        self.tensors.append(t)
        return t

    def _opcode(self, code: int) -> int:
        for i, oc in enumerate(self.model.operatorCodes):
            if (oc.builtinCode or oc.deprecatedBuiltinCode) == code:
                return i
        oc = schema.OperatorCodeT()
        oc.builtinCode = code
        oc.deprecatedBuiltinCode = min(code, 127)
        oc.version = OP_VERSION.get(code, 1)
        self.model.operatorCodes.append(oc)
        return len(self.model.operatorCodes) - 1

    def _op(self, code: int, inputs, outputs, opt_type=0, opt=None) -> None:
        op = schema.OperatorT()
        op.opcodeIndex = self._opcode(code)
        op.inputs = [int(i) for i in inputs]
        op.outputs = [int(o) for o in outputs]
        op.builtinOptionsType = opt_type
        op.builtinOptions = opt
        self.graph.operators.append(op)

    # ------------------------------------------------------------------ graph API
    def input(self, name: str, shape, scale: float, zero_point: int) -> Tensor:
        t = self._act(name, shape, scale, zero_point)
        self.graph.inputs.append(t.index)
        return t

    @staticmethod
    def _out_hw(h: int, w: int, k: int, stride: int, padding: str) -> tuple[int, int]:
        if padding == "SAME":
            return math.ceil(h / stride), math.ceil(w / stride)
        return (h - k) // stride + 1, (w - k) // stride + 1

    def conv2d(self, x: Tensor, w: np.ndarray, b: np.ndarray | None, stride: int = 1, padding: str = "SAME", act: str = "NONE",
               out_scale: float = 1.0, out_zp: int = 0, w_scales=None, name: str = "conv") -> Tensor:
        """w: float (O, kh, kw, I)."""
        o, kh, kw, i = w.shape
        assert i == x.shape[3], (w.shape, x.shape)
        wq, ws = quantize_filter(w, 0, w_scales)
        bias = np.zeros(o) if b is None else b
        bq = np.round(bias / (x.scale * ws.astype(np.float64))).astype(np.int32)
        ho, wo = self._out_hw(x.shape[1], x.shape[2], kh, stride, padding)
        wt = self._tensor(f"{name}/w", wq.shape, TT.INT8, ws, 0, wq, axis=0)
        bt = self._tensor(f"{name}/b", (o,), TT.INT32, x.scale * ws, 0, bq, axis=0)
        y = self._act(name, (1, ho, wo, o), out_scale, out_zp)
        opt = schema.Conv2DOptionsT()
        opt.padding, opt.strideH, opt.strideW = PAD[padding], stride, stride
        opt.dilationHFactor = opt.dilationWFactor = 1
        opt.fusedActivationFunction = ACT[act]
        self._op(OP.CONV_2D, [x.index, wt, bt], [y.index], schema.BuiltinOptions.Conv2DOptions, opt)
        return y

    def dwconv2d(self, x: Tensor, w: np.ndarray, b: np.ndarray | None, stride: int = 1, padding: str = "SAME", act: str = "NONE",
                 out_scale: float = 1.0, out_zp: int = 0, w_scales=None, name: str = "dw") -> Tensor:
        """w: float (1, kh, kw, C) (depth multiplier 1)."""
        _, kh, kw, c = w.shape
        assert c == x.shape[3]
        wq, ws = quantize_filter(w, 3, w_scales)
        bias = np.zeros(c) if b is None else b
        bq = np.round(bias / (x.scale * ws.astype(np.float64))).astype(np.int32)
        ho, wo = self._out_hw(x.shape[1], x.shape[2], kh, stride, padding)
        wt = self._tensor(f"{name}/w", wq.shape, TT.INT8, ws, 0, wq, axis=3)
        bt = self._tensor(f"{name}/b", (c,), TT.INT32, x.scale * ws, 0, bq, axis=0)
        y = self._act(name, (1, ho, wo, c), out_scale, out_zp)
        opt = schema.DepthwiseConv2DOptionsT()
        opt.padding, opt.strideH, opt.strideW = PAD[padding], stride, stride
        opt.depthMultiplier = 1
        opt.dilationHFactor = opt.dilationWFactor = 1
        opt.fusedActivationFunction = ACT[act]
        self._op(OP.DEPTHWISE_CONV_2D, [x.index, wt, bt], [y.index], schema.BuiltinOptions.DepthwiseConv2DOptions, opt)
        return y

    def add(self, a: Tensor, b: Tensor, act: str = "NONE", out_scale: float = 1.0, out_zp: int = 0, name: str = "add") -> Tensor:
        assert a.shape == b.shape
        y = self._act(name, a.shape, out_scale, out_zp)
        opt = schema.AddOptionsT()
        opt.fusedActivationFunction = ACT[act]
        self._op(OP.ADD, [a.index, b.index], [y.index], schema.BuiltinOptions.AddOptions, opt)
        return y

    def avgpool(self, x: Tensor, k: int, stride: int, padding: str = "VALID", out_scale=None, out_zp=None, name: str = "avgpool") -> Tensor:
        ho, wo = self._out_hw(x.shape[1], x.shape[2], k, stride, padding)
        y = self._act(name, (1, ho, wo, x.shape[3]), x.scale if out_scale is None else out_scale,
                      x.zero_point if out_zp is None else out_zp)
        opt = schema.Pool2DOptionsT()
        opt.padding, opt.strideH, opt.strideW, opt.filterHeight, opt.filterWidth = PAD[padding], stride, stride, k, k
        opt.fusedActivationFunction = ACT["NONE"]
        self._op(OP.AVERAGE_POOL_2D, [x.index], [y.index], schema.BuiltinOptions.Pool2DOptions, opt)
        return y

    def maxpool(self, x: Tensor, k: int, stride: int, padding: str = "SAME", name: str = "maxpool") -> Tensor:
        ho, wo = self._out_hw(x.shape[1], x.shape[2], k, stride, padding)
        y = self._act(name, (1, ho, wo, x.shape[3]), x.scale, x.zero_point)
        opt = schema.Pool2DOptionsT()
        opt.padding, opt.strideH, opt.strideW, opt.filterHeight, opt.filterWidth = PAD[padding], stride, stride, k, k
        opt.fusedActivationFunction = ACT["NONE"]
        self._op(OP.MAX_POOL_2D, [x.index], [y.index], schema.BuiltinOptions.Pool2DOptions, opt)
        return y

    def reshape(self, x: Tensor, shape, name: str = "reshape") -> Tensor:
        y = self._act(name, shape, x.scale, x.zero_point)
        st = self._tensor(f"{name}/shape", (len(shape),), TT.INT32, data=np.asarray(shape, np.int32))
        opt = schema.ReshapeOptionsT()
        opt.newShape = [int(s) for s in shape]
        self._op(OP.RESHAPE, [x.index, st], [y.index], schema.BuiltinOptions.ReshapeOptions, opt)
        return y

    def concat(self, xs: list[Tensor], axis: int, out_scale: float, out_zp: int, name: str = "concat") -> Tensor:
        shape = list(xs[0].shape)
        shape[axis] = sum(t.shape[axis] for t in xs)
        y = self._act(name, shape, out_scale, out_zp)
        opt = schema.ConcatenationOptionsT()
        opt.axis = axis
        opt.fusedActivationFunction = ACT["NONE"]
        self._op(OP.CONCATENATION, [t.index for t in xs], [y.index], schema.BuiltinOptions.ConcatenationOptions, opt)
        return y

    def fully_connected(self, x: Tensor, w: np.ndarray, b: np.ndarray | None, act: str = "NONE", out_scale: float = 1.0,
                        out_zp: int = 0, name: str = "fc") -> Tensor:
        """w: float (O, I); per-tensor weight scale (the TFLM FC kernels' common denominator)."""
        o, i = w.shape
        s = max(float(np.abs(w).max()), 1e-12) / 127.0
        wq = np.clip(np.round(w / s), -127, 127).astype(np.int8)
        bias = np.zeros(o) if b is None else b
        bq = np.round(bias / (x.scale * s)).astype(np.int32)
        wt = self._tensor(f"{name}/w", wq.shape, TT.INT8, s, 0, wq)
        bt = self._tensor(f"{name}/b", (o,), TT.INT32, x.scale * s, 0, bq)
        y = self._act(name, (1, o), out_scale, out_zp)
        opt = schema.FullyConnectedOptionsT()
        opt.fusedActivationFunction = ACT[act]
        opt.keepNumDims = False
        self._op(OP.FULLY_CONNECTED, [x.index, wt, bt], [y.index], schema.BuiltinOptions.FullyConnectedOptions, opt)
        return y

    def finish(self, outputs: list[Tensor]) -> bytes:
        self.graph.outputs = [t.index for t in outputs]
        self.model.subgraphs = [self.graph]
        builder = flatbuffers.Builder(1 << 22)
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        return bytes(builder.Output())
