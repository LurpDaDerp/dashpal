#!/usr/bin/env python3
"""Quantization-aware distillation of a (channel-equalized) float MediaPipe mesh graph.

Post-training int8 quantization of the attention mesh plateaus at ~2.5 crop pixels because
its high-pass depthwise filters amplify per-tensor activation noise (docs/MCU_MODELS.md).
This script rebuilds the float TFLite graph as a PyTorch computation with fake quantization
exactly where the int8 model quantizes (activation grids fixed to the calibrated ranges the
exporter uses, per-output-channel symmetric int8 weights with straight-through rounding) and
fine-tunes the weights, biases and PReLU slopes so that the FAKE-QUANTIZED network matches
the float teacher on augmented face crops.  The trained float weights are written back into
the flatbuffer; ``tools/quantize_tflite.py --ranges-json`` then produces the int8 model on the
same grids.

    python tools/qat_distill.py --model <equalized f32 tflite> --ranges <ranges.json> \
        --calib artifacts/calib_crops.npz --heldout <held-out crops npz> --float-ops 215,216,217 \
        --steps 3000 --out <trained f32 tflite>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ai_edge_litert import schema_py_generated as schema  # noqa: E402
from quantize_tflite import (QUANT_OPS, SAME_PARAMS_OPS, affine_params, buffer_array, builtin_code, load_model,  # noqa: E402
                             producers_consumers, save_model, set_buffer)

OP = schema.BuiltinOperator
T = schema.TensorType


# ----------------------------------------------------------------------------- fake quant
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def fake_quant_act(x: torch.Tensor, scale: float, zero: int, bits: int = 8) -> torch.Tensor:
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    q = torch.clamp(RoundSTE.apply(x / scale) + zero, qmin, qmax)
    return (q - zero) * scale


def fake_quant_weight(w: torch.Tensor, axis: int) -> torch.Tensor:
    red = [k for k in range(w.ndim) if k != axis]
    amax = w.detach().abs().amax(dim=red, keepdim=True).clamp_min(1e-8)
    scale = amax / 127.0
    return torch.clamp(RoundSTE.apply(w / scale), -127, 127) * scale


# ----------------------------------------------------------------------------- graph executor
class TfliteGraph(torch.nn.Module):
    """Executes the flatbuffer graph in NHWC semantics (tensors kept NCHW inside torch)."""

    def __init__(self, model, ranges: dict[int, tuple[float, float]], float_ops: set[int], scheme: str = "int8",
                 int16_ops: set[int] | None = None) -> None:
        super().__init__()
        self.model = model
        self.int16_ops = set(int16_ops or ())  # float-region convs exported as 16x8: their WEIGHTS are int8
        graph = model.subgraphs[0]
        self.graph = graph
        self.codes = [builtin_code(oc) for oc in model.operatorCodes]
        for op in graph.operators:
            op.inputs = [int(v) for v in op.inputs]
            op.outputs = [int(v) for v in op.outputs]
        graph.inputs = [int(v) for v in graph.inputs]
        graph.outputs = [int(v) for v in graph.outputs]
        prod, _ = producers_consumers(graph)
        self.float_set = set()
        for i, op in enumerate(graph.operators):
            in_float = i in float_ops or self.codes[op.opcodeIndex] not in QUANT_OPS
            for t in op.inputs:
                if t >= 0 and t in prod and prod[t] in self.float_set:
                    in_float = True
            if in_float:
                self.float_set.add(i)
        self.bits = 16 if scheme == "16x8" else 8
        self.act_params: dict[int, tuple[float, int]] = {}
        for t in graph.inputs:
            self.act_params[t] = affine_params(*ranges[t], scheme)
        for i, op in enumerate(graph.operators):
            if i in self.float_set:
                continue
            code = self.codes[op.opcodeIndex]
            out = op.outputs[0]
            if code in SAME_PARAMS_OPS:
                self.act_params[out] = self.act_params[op.inputs[0]]
            else:
                lo, hi = ranges[out]
                if getattr(op.builtinOptions, "fusedActivationFunction", 0) == schema.ActivationFunctionType.RELU:
                    lo = max(lo, 0.0)
                self.act_params[out] = affine_params(lo, hi, scheme)
        # learnable parameters: conv / dwconv weights + biases, prelu alphas
        self.params = torch.nn.ParameterDict()
        self.constants: dict[int, torch.Tensor] = {}
        tensors = graph.tensors
        for i, op in enumerate(graph.operators):
            code = self.codes[op.opcodeIndex]
            if code in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
                w = buffer_array(model, tensors[op.inputs[1]], np.float32)
                self.params[f"w{op.inputs[1]}"] = torch.nn.Parameter(torch.from_numpy(w.copy()))
                if len(op.inputs) > 2 and op.inputs[2] >= 0:
                    b = buffer_array(model, tensors[op.inputs[2]], np.float32)
                    self.params[f"b{op.inputs[2]}"] = torch.nn.Parameter(torch.from_numpy(b.copy()))
            elif code == OP.PRELU:
                a = buffer_array(model, tensors[op.inputs[1]], np.float32)
                self.params[f"a{op.inputs[1]}"] = torch.nn.Parameter(torch.from_numpy(a.copy()))
            elif code == OP.PAD:
                self.constants[op.inputs[1]] = torch.from_numpy(buffer_array(model, tensors[op.inputs[1]], np.int32).copy())
            elif code == OP.RESHAPE and len(op.inputs) > 1 and op.inputs[1] >= 0:
                self.constants[op.inputs[1]] = torch.from_numpy(buffer_array(model, tensors[op.inputs[1]], np.int32).copy())
        self.fake_quant = True

    # -- helpers
    def _act(self, t: int, x: torch.Tensor) -> torch.Tensor:
        if not self.fake_quant or t not in self.act_params:
            return x
        s, z = self.act_params[t]
        return fake_quant_act(x, s, z, self.bits)

    def _weight(self, key: str, axis: int) -> torch.Tensor:
        w = self.params[key]
        return fake_quant_weight(w, axis) if self.fake_quant else w

    @staticmethod
    def _same_pad(x: torch.Tensor, k: tuple[int, int], s: tuple[int, int]) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        oh, ow = -(-h // s[0]), -(-w // s[1])
        ph = max((oh - 1) * s[0] + k[0] - h, 0)
        pw = max((ow - 1) * s[1] + k[1] - w, 0)
        return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))

    def forward(self, x_nhwc: torch.Tensor) -> list[torch.Tensor]:
        graph = self.graph
        vals: dict[int, torch.Tensor] = {}
        t0 = graph.inputs[0]
        vals[t0] = self._act(t0, x_nhwc).permute(0, 3, 1, 2)  # NCHW
        for i, op in enumerate(graph.operators):
            code = self.codes[op.opcodeIndex]
            quant = i not in self.float_set
            out = op.outputs[0]
            if code == OP.CONV_2D:
                x = vals[op.inputs[0]]
                w = self._weight(f"w{op.inputs[1]}", 0) if (quant or i in self.int16_ops) else self.params[f"w{op.inputs[1]}"]
                w = w.permute(0, 3, 1, 2)  # (O, kh, kw, I) -> (O, I, kh, kw)
                b = self.params.get(f"b{op.inputs[2]}") if len(op.inputs) > 2 and op.inputs[2] >= 0 else None
                o = op.builtinOptions
                s = (int(o.strideH), int(o.strideW))
                if int(o.padding) == schema.Padding.SAME:
                    x = self._same_pad(x, (w.shape[2], w.shape[3]), s)
                y = F.conv2d(x, w, b, stride=s)
            elif code == OP.DEPTHWISE_CONV_2D:
                x = vals[op.inputs[0]]
                w = self._weight(f"w{op.inputs[1]}", 3) if quant else self.params[f"w{op.inputs[1]}"]
                w = w.permute(3, 0, 1, 2)  # (1, kh, kw, C) -> (C, 1, kh, kw)
                b = self.params.get(f"b{op.inputs[2]}") if len(op.inputs) > 2 and op.inputs[2] >= 0 else None
                o = op.builtinOptions
                s = (int(o.strideH), int(o.strideW))
                if int(o.padding) == schema.Padding.SAME:
                    x = self._same_pad(x, (w.shape[2], w.shape[3]), s)
                y = F.conv2d(x, w, b, stride=s, groups=w.shape[0])
            elif code == OP.PRELU:
                x = vals[op.inputs[0]]
                a = self.params[f"a{op.inputs[1]}"].reshape(-1)  # (1,1,C)
                y = torch.where(x >= 0, x, x * a.view(1, -1, 1, 1))
            elif code == OP.ADD:
                y = vals[op.inputs[0]] + vals[op.inputs[1]]
            elif code == OP.PAD:
                p = self.constants[op.inputs[1]]  # (4, 2) NHWC: [[n0,n1],[h0,h1],[w0,w1],[c0,c1]]
                y = F.pad(vals[op.inputs[0]], (int(p[2, 0]), int(p[2, 1]), int(p[1, 0]), int(p[1, 1]), int(p[3, 0]), int(p[3, 1])))
            elif code == OP.MAX_POOL_2D:
                o = op.builtinOptions
                x = vals[op.inputs[0]]
                k = (int(o.filterHeight), int(o.filterWidth))
                s = (int(o.strideH), int(o.strideW))
                if int(o.padding) == schema.Padding.SAME:
                    x = self._same_pad(x, k, s)
                y = F.max_pool2d(x, k, s)
            elif code == OP.RESHAPE:
                y = vals[op.inputs[0]]
            elif code == OP.LOGISTIC:
                y = torch.sigmoid(vals[op.inputs[0]])
            else:
                raise NotImplementedError(f"op {code}")
            if getattr(op.builtinOptions, "fusedActivationFunction", 0) == schema.ActivationFunctionType.RELU:
                y = torch.relu(y)
            vals[out] = self._act(out, y) if quant else y
        outs = []
        for t in graph.outputs:
            v = vals[t]
            outs.append(v.permute(0, 2, 3, 1).reshape(v.shape[0], -1) if v.ndim == 4 else v.reshape(v.shape[0], -1))
        return outs

    def export(self, path: Path) -> None:
        tensors = self.graph.tensors
        for key, p in self.params.items():
            idx = int(key[1:])
            set_buffer(self.model, tensors[idx], p.detach().cpu().numpy().astype(np.float32))
        save_model(self.model, path)


# ----------------------------------------------------------------------------- data
def augment(crops: np.ndarray, rng: np.random.Generator, float_range) -> np.ndarray:
    """Photometric jitter + small shifts + horizontal flips of uint8 crops -> float (N, H, W, 3)."""

    lo, hi = float_range
    n = len(crops)
    out = crops.astype(np.float32)
    gain = rng.uniform(0.7, 1.3, size=(n, 1, 1, 1))
    offset = rng.uniform(-25, 25, size=(n, 1, 1, 1))
    out = np.clip(out * gain + offset, 0, 255)
    for k in range(n):
        if rng.random() < 0.5:
            out[k] = out[k, :, ::-1]
        dx, dy = rng.integers(-6, 7, size=2)
        out[k] = np.roll(out[k], (dy, dx), axis=(0, 1))
        if rng.random() < 0.3:
            g = rng.uniform(0.7, 1.4)
            out[k] = 255.0 * (out[k] / 255.0) ** g
    return np.round(out) * ((hi - lo) / 255.0) + lo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="float32 (equalized) tflite")
    parser.add_argument("--ranges", type=Path, required=True, help="activation ranges json written by quantize_tflite.py")
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--calib-key", default="mesh_u8")
    parser.add_argument("--heldout", type=Path, required=True, help="npz with held-out crops (same key) for validation")
    parser.add_argument("--float-range", type=float, nargs=2, default=(0.0, 1.0))
    parser.add_argument("--float-ops", default="")
    parser.add_argument("--int16-ops", default="", help="float-region CONV_2D ops exported as 16x8: their weights are fake-quantized too")
    parser.add_argument("--scheme", choices=("int8", "16x8"), default="int8")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--landmark-output-size", type=int, default=1434)
    parser.add_argument("--iris-weight", type=float, default=1.0, help="loss weight of the 10 iris landmarks (468-477)")
    parser.add_argument("--eye-weight", type=float, default=1.0, help="loss weight of the 32 eyelid-contour landmarks")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ranges = {int(k): (float(v[0]), float(v[1])) for k, v in json.loads(args.ranges.read_text()).items()}
    float_ops = {int(v) for v in args.float_ops.split(",") if v.strip()}
    int16_ops = {int(v) for v in args.int16_ops.split(",") if v.strip()}
    with np.load(args.calib) as z:
        train = z[args.calib_key]
    with np.load(args.heldout) as z:
        held = z[args.calib_key]
    teacher = TfliteGraph(load_model(args.model), ranges, float_ops, args.scheme, int16_ops).to(dev)
    teacher.fake_quant = False
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = TfliteGraph(load_model(args.model), ranges, float_ops, args.scheme, int16_ops).to(dev)

    # sanity: the torch executor reproduces the flatbuffer (litert) on one crop
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    it = Interpreter(model_path=str(args.model), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    lo, hi = args.float_range
    x0 = held[:2].astype(np.float32) * ((hi - lo) / 255.0) + lo
    ref = []
    for k in range(2):
        it.set_tensor(it.get_input_details()[0]["index"], x0[k:k + 1])
        it.invoke()
        ref.append([it.get_tensor(o["index"]).reshape(-1) for o in it.get_output_details()])
    with torch.no_grad():
        outs = teacher(torch.from_numpy(x0).to(dev))
    worst = 0.0
    for k in range(2):
        for j, o in enumerate(outs):
            worst = max(worst, float(np.abs(o[k].cpu().numpy() - ref[k][j]).max()))
    print(f"torch executor vs litert float: max |diff| {worst:.3e}")
    if worst > 0.25:  # crop pixels; float accumulation order differs across 220 layers
        raise SystemExit("executor mismatch; fix before training")

    def landmark_index(outs):
        for j, o in enumerate(outs):
            if o.shape[1] == args.landmark_output_size:
                return j
        raise KeyError

    def evaluate(model) -> tuple[float, float]:
        model.eval()
        errs, pres = [], []
        with torch.no_grad():
            for s in range(0, len(held), 16):
                x = torch.from_numpy(held[s:s + 16].astype(np.float32) * ((hi - lo) / 255.0) + lo).to(dev)
                a, b = model(x), teacher(x)
                j = landmark_index(a)
                la = a[j].reshape(len(x), -1, 3)[:, :, :2]
                lb = b[j].reshape(len(x), -1, 3)[:, :, :2]
                errs.append(torch.linalg.norm(la - lb, dim=-1).mean(dim=1).cpu().numpy())
                for jj, o in enumerate(a):
                    if o.shape[1] == 1 and b[jj].shape[1] == 1:
                        pres.append(((o[:, 0] > 0) == (b[jj][:, 0] > 0)).float().cpu().numpy())
                        break
        model.train()
        return float(np.concatenate(errs).mean()), float(np.concatenate(pres).mean()) if pres else float("nan")

    # per-output loss weights: the gaze network reads the iris and lid landmarks
    from dms.gaze_inputs import LEFT_EYE, RIGHT_EYE

    lw = np.ones(478, dtype=np.float32)
    lw[468:478] = args.iris_weight
    lw[RIGHT_EYE + LEFT_EYE] = args.eye_weight
    out_w = torch.from_numpy(np.repeat(lw, 3)).to(dev)

    e0, p0 = evaluate(student)
    print(f"before QAT: held-out crop-px error {e0:.3f}, presence agreement {p0:.3f}")
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    best = (e0, {k: v.detach().clone() for k, v in student.state_dict().items()})
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, len(train), args.batch)
        x = torch.from_numpy(augment(train[idx], rng, (lo, hi)).astype(np.float32)).to(dev)
        with torch.no_grad():
            tgt = teacher(x)
        out = student(x)
        j = landmark_index(out)
        loss = torch.mean(((out[j] - tgt[j]) ** 2) * out_w[None, :])
        for jj, o in enumerate(out):
            if jj != j:
                loss = loss + 0.1 * F.mse_loss(o, tgt[jj])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == args.steps:
            e, pr = evaluate(student)
            print(f"step {step:5d} loss {loss.item():.4f} held-out crop-px {e:.3f} presence {pr:.3f} ({time.time() - t0:.0f} s)")
            if e < best[0]:
                best = (e, {k: v.detach().clone() for k, v in student.state_dict().items()})
    student.load_state_dict(best[1])
    e1, p1 = evaluate(student)
    print(f"best fake-quant held-out crop-px error {e1:.3f} (from {e0:.3f}), presence {p1:.3f}")
    student.export(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
