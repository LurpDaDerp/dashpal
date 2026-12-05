"""Float PyTorch graph of a FaceLandmarker-family TFLite float graph (landmark students R192 / P192 and their teacher).

Built generically from the flatbuffer (tools/models/common.py), so the student is exactly the graph that
tools/we2/l2_candidates.py exports: same ops, same tensor names, same weight shapes. Ops: CONV_2D, DEPTHWISE_CONV_2D (with
the fused RELU of R192), PRELU, RELU, ADD, MAX_POOL_2D, PAD, RESHAPE, LOGISTIC, MAXIMUM, MINIMUM. SAME padding follows TFLite
(the extra row / column at the bottom / right). Activations are NCHW inside; graph outputs come back flattened in TFLite (NHWC)
order. Runs in .venv (torch + ai_edge_litert schema); nothing here touches hardware.

Parameters are keyed by the TFLite weight tensor name ("/" and "." replaced, see `pkey`): a conv's weight and bias, a PReLU's
slope. `weight_copy` maps teacher -> student by name and shape (deliverable 1 of the L2 student preparation).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "models"))
sys.path.insert(0, str(ROOT / "tools" / "we2"))
import common as C  # noqa: E402

OP = C.OP
SUPPORTED = {"CONV_2D", "DEPTHWISE_CONV_2D", "PRELU", "RELU", "LEAKY_RELU", "ADD", "MAX_POOL_2D", "PAD", "RESHAPE", "LOGISTIC", "MAXIMUM",
             "MINIMUM"}
FUSED = {0: None, 1: "relu"}


def pkey(name: str) -> str:
    """ParameterDict key for a TFLite tensor name (keys may not contain '.')."""
    return name.replace(".", "__dot__").replace("/", "__")


def graph_spec(path: Path) -> dict:
    """Ops, tensor names / shapes and constants of a float TFLite graph."""
    m = C.load(path)
    g = m.subgraphs[0]
    names = [C.tname(t) for t in g.tensors]
    ops, consts = [], {}
    for op in g.operators:
        ty = C.opname(m, op)
        if ty not in SUPPORTED:
            raise NotImplementedError(f"{path.name}: op {ty}")
        o = op.builtinOptions
        opt = {}
        if ty in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            opt = {"padding": "SAME" if o.padding == 0 else "VALID", "stride": (int(o.strideH), int(o.strideW)),
                   "dilation": (int(o.dilationHFactor), int(o.dilationWFactor)), "fused": int(o.fusedActivationFunction)}
        elif ty == "MAX_POOL_2D":
            opt = {"padding": "SAME" if o.padding == 0 else "VALID", "stride": (int(o.strideH), int(o.strideW)),
                   "filter": (int(o.filterHeight), int(o.filterWidth))}
        elif ty == "ADD":
            opt = {"fused": int(o.fusedActivationFunction)}
        elif ty == "PAD":
            opt = {"paddings": C.arr(m, g.tensors[op.inputs[1]]).astype(int).tolist()}
        elif ty == "RESHAPE":
            opt = {"shape": [int(v) for v in g.tensors[op.outputs[0]].shape]}
        elif ty == "LEAKY_RELU":
            opt = {"alpha": float(o.alpha)}
        if ty in ("CONV_2D", "DEPTHWISE_CONV_2D", "PRELU", "MAXIMUM", "MINIMUM"):
            for t in op.inputs[1:]:
                if t >= 0 and C.is_const(m, g.tensors[t]):
                    consts[names[t]] = C.arr(m, g.tensors[t]).astype(np.float32)
        ops.append({"type": ty, "inputs": [names[t] if t >= 0 else None for t in op.inputs],
                    "outputs": [names[t] for t in op.outputs], "opt": opt})
    return {"file": str(path), "input": names[g.inputs[0]], "input_shape": [int(v) for v in g.tensors[g.inputs[0]].shape],
            "outputs": [names[t] for t in g.outputs], "ops": ops, "consts": consts,
            "shapes": {names[i]: [int(v) for v in t.shape] for i, t in enumerate(g.tensors)}}


def _same_pad(n, k, s, d=1):
    out = -(-n // s)
    total = max((out - 1) * s + (k - 1) * d + 1 - n, 0)
    return total // 2, total - total // 2


def _conv_to_torch(w: np.ndarray, depthwise: bool) -> np.ndarray:
    return np.transpose(w, (3, 0, 1, 2)) if depthwise else np.transpose(w, (0, 3, 1, 2))   # 1,kh,kw,C / O,kh,kw,I


def _conv_to_tflite(w: np.ndarray, depthwise: bool) -> np.ndarray:
    return np.transpose(w, (1, 2, 3, 0)) if depthwise else np.transpose(w, (0, 2, 3, 1))


class GraphNet(nn.Module):
    """init='graph': the graph's own weights; init='random': fresh weights (He-normal convs, zero biases, PReLU slope 0.25),
    the starting point that `weight_copy` then fills from the teacher."""

    def __init__(self, spec: dict, init: str = "graph", seed: int = 0):
        super().__init__()
        self.spec = spec
        self.ops = spec["ops"]
        self.p = nn.ParameterDict()
        self.kind = {}            # pkey -> ("conv_w" | "conv_b" | "prelu", tflite name, depthwise)
        gen = torch.Generator().manual_seed(seed)
        for o in self.ops:
            ty = o["type"]
            if ty in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                dw = ty == "DEPTHWISE_CONV_2D"
                wn = o["inputs"][1]
                w = _conv_to_torch(spec["consts"][wn], dw)
                if init == "random":
                    fan_in = w.shape[1] * w.shape[2] * w.shape[3]
                    w = (torch.randn(w.shape, generator=gen) * math.sqrt(2.0 / fan_in)).numpy()
                self.p[pkey(wn)] = nn.Parameter(torch.tensor(np.ascontiguousarray(w), dtype=torch.float32))
                self.kind[pkey(wn)] = ("conv_w", wn, dw)
                bn = o["inputs"][2] if len(o["inputs"]) > 2 else None
                if bn is not None:
                    b = spec["consts"][bn] if init == "graph" else np.zeros_like(spec["consts"][bn])
                    self.p[pkey(bn)] = nn.Parameter(torch.tensor(b, dtype=torch.float32))
                    self.kind[pkey(bn)] = ("conv_b", bn, dw)
            elif ty == "PRELU":
                an = o["inputs"][1]
                a = spec["consts"][an] if init == "graph" else np.full_like(spec["consts"][an], 0.25)
                self.p[pkey(an)] = nn.Parameter(torch.tensor(a, dtype=torch.float32))
                self.kind[pkey(an)] = ("prelu", an, False)
        self.consts = {k: torch.tensor(v) for k, v in spec["consts"].items() if pkey(k) not in self.p}
        self.hooks = {}           # optional per-op hooks (quantisation-aware fine-tuning): name -> fn(tensor, op) -> tensor
        self.weight_hook = None   # optional fn(pkey, tensor, kind) -> tensor (fake-quantised weights)

    # ---------------------------------------------------------------- parameters
    def param(self, name: str) -> torch.Tensor:
        t = self.p[pkey(name)]
        return self.weight_hook(pkey(name), t, self.kind[pkey(name)]) if self.weight_hook else t

    def tflite_state(self) -> dict:
        """{tflite tensor name: array in TFLite layout} for the exporter."""
        out = {}
        for k, (kind, name, dw) in self.kind.items():
            v = self.p[k].detach().cpu().numpy().astype(np.float32)
            out[name] = _conv_to_tflite(v, dw) if kind == "conv_w" else v
        return out

    # ---------------------------------------------------------------- forward
    def run_op(self, o: dict, T: dict) -> torch.Tensor:
        ty, opt = o["type"], o["opt"]
        x = T[o["inputs"][0]]
        if ty in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            W = self.param(o["inputs"][1])
            b = self.param(o["inputs"][2]) if len(o["inputs"]) > 2 and o["inputs"][2] else None
            kh, kw = W.shape[2], W.shape[3]
            (sh, sw), (dh, dwl) = opt["stride"], opt["dilation"]
            if opt["padding"] == "SAME":
                ph, pw = _same_pad(x.shape[2], kh, sh, dh), _same_pad(x.shape[3], kw, sw, dwl)
                if any(ph) or any(pw):
                    x = Fn.pad(x, (pw[0], pw[1], ph[0], ph[1]))
            y = Fn.conv2d(x, W, b, stride=(sh, sw), dilation=(dh, dwl), groups=x.shape[1] if ty == "DEPTHWISE_CONV_2D" else 1)
            if opt["fused"] == 1:
                y = torch.relu(y)
            elif opt["fused"] != 0:
                raise NotImplementedError(opt["fused"])
        elif ty == "PRELU":
            a = self.param(o["inputs"][1]).reshape(1, -1, 1, 1)
            y = torch.relu(x) - a * torch.relu(-x)
        elif ty == "LEAKY_RELU":
            y = Fn.leaky_relu(x, opt["alpha"])
        elif ty == "RELU":
            y = torch.relu(x)
        elif ty == "ADD":
            y = x + T[o["inputs"][1]]
            if opt["fused"] == 1:
                y = torch.relu(y)
        elif ty in ("MAXIMUM", "MINIMUM"):
            other = T[o["inputs"][1]] if o["inputs"][1] in T else self.consts[o["inputs"][1]].to(x)
            if other.dim() == 4 and other.shape[-1] == x.shape[1] and other.shape[1] != x.shape[1]:
                other = other.permute(0, 3, 1, 2)
            y = torch.maximum(x, other) if ty == "MAXIMUM" else torch.minimum(x, other)
        elif ty == "MAX_POOL_2D":
            (fh, fw), (sh, sw) = opt["filter"], opt["stride"]
            if opt["padding"] == "SAME":
                ph, pw = _same_pad(x.shape[2], fh, sh), _same_pad(x.shape[3], fw, sw)
                if any(ph) or any(pw):
                    x = Fn.pad(x, (pw[0], pw[1], ph[0], ph[1]), value=-math.inf)
            y = Fn.max_pool2d(x, (fh, fw), (sh, sw))
        elif ty == "PAD":
            p = opt["paddings"]
            assert p[0] == [0, 0]
            y = Fn.pad(x, (p[2][0], p[2][1], p[1][0], p[1][1], p[3][0], p[3][1]))
        elif ty == "LOGISTIC":
            y = torch.sigmoid(x)
        elif ty == "RESHAPE":
            flat = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1) if x.dim() == 4 else x.reshape(x.shape[0], -1)
            shp = opt["shape"]
            y = flat.reshape([x.shape[0]] + shp[1:])
            if y.dim() == 4:
                y = y.permute(0, 3, 1, 2)
        else:
            raise NotImplementedError(ty)
        h = self.hooks.get(o["outputs"][0])
        return h(y, o) if h else y

    def forward(self, x_nhwc01: torch.Tensor, return_all: bool = False) -> dict:
        """x: B x H x W x 3, u8 / 255. Returns {graph output name: B x n} (TFLite order); return_all: every tensor (NCHW)."""
        T = {self.spec["input"]: x_nhwc01.permute(0, 3, 1, 2).contiguous()}
        h = self.hooks.get(self.spec["input"])
        if h:
            T[self.spec["input"]] = h(T[self.spec["input"]], None)
        for o in self.ops:
            T[o["outputs"][0]] = self.run_op(o, T)
        if return_all:
            return T
        out = {}
        for n in self.spec["outputs"]:
            y = T[n]
            out[n] = (y.permute(0, 2, 3, 1) if y.dim() == 4 else y).reshape(y.shape[0], -1)
        return out


def weight_copy(student: GraphNet, teacher: GraphNet) -> dict:
    """Copy every teacher parameter whose TFLite name and shape match a student parameter. Returns the copy report:
    copied (student params filled from the teacher), fresh (student params with no teacher match: keep their fresh init),
    dropped (teacher params with no student counterpart)."""
    copied, fresh = [], []
    with torch.no_grad():
        for k, (kind, name, _) in student.kind.items():
            if k in teacher.p and teacher.p[k].shape == student.p[k].shape:
                student.p[k].copy_(teacher.p[k])
                copied.append({"name": name, "kind": kind, "shape": list(student.p[k].shape)})
            else:
                fresh.append({"name": name, "kind": kind, "shape": list(student.p[k].shape),
                              "why": "no teacher tensor of this name" if k not in teacher.p else
                              f"shape {list(teacher.p[k].shape)} in the teacher"})
    dropped = [{"name": name, "kind": kind, "shape": list(teacher.p[k].shape)}
               for k, (kind, name, _) in teacher.kind.items() if k not in student.kind]
    return {"copied": copied, "fresh": fresh, "dropped": dropped}


# ---------------------------------------------------------------------------- the two students and the teacher
def teacher_f32(work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    f = work / "teacher_f32.tflite"
    if not f.exists():
        C.to_float32(C.LANDMARK_SRC, f)
    return f


def student_raw(name: str, work: Path) -> tuple[Path, dict]:
    """The float student graph of l2_candidates (before the P192 PReLU NPU rewrite, which only the exporter applies)."""
    import l2_candidates as L
    teacher_f32(work)
    raw = work / f"{name}_f32_raw.tflite"
    info = {}
    if not raw.exists():
        if name in M_STUDENTS:
            import l192
            p192, _ = student_raw("P192", work)
            info = l192.m192_graph(p192, raw, *M_STUDENTS[name])
        else:
            _, info = L.float_student(name, work)
    return raw, info


# M192: the teacher's per-channel PReLU kept on maps <= thr x thr, a fixed leaky slope on the larger maps (192 px, P192 tail);
# K192: every activation a fixed leaky slope (thr 0)
M_STUDENTS = {"M192": (24, 0.25), "M192t12": (12, 0.25), "K192": (0, 0.25)}


def build_student(name: str, work: Path, seed: int = 0) -> tuple[GraphNet, GraphNet, dict]:
    """(student initialised from the teacher, teacher, copy report)."""
    teacher = GraphNet(graph_spec(teacher_f32(work)), init="graph")
    raw, _ = student_raw(name, work)
    student = GraphNet(graph_spec(raw), init="random", seed=seed)
    rep = weight_copy(student, teacher)
    return student, teacher, rep


def copy_summary(rep: dict) -> dict:
    """Counts by kind (the full lists stay in the report)."""
    cnt = lambda rows: {k: sum(r["kind"] == k for r in rows) for k in ("conv_w", "conv_b", "prelu")}  # noqa: E731
    return {"copied": cnt(rep["copied"]), "fresh": cnt(rep["fresh"]), "dropped": cnt(rep["dropped"])}


def main() -> int:
    """Write build_models/student/copy_report.json: per student, every parameter copied / fresh / dropped."""
    import argparse
    import json
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(ROOT / "build_models" / "student" / "work"))
    ap.add_argument("--out", default=str(ROOT / "build_models" / "student" / "copy_report.json"))
    a = ap.parse_args()
    out = {"teacher": str(C.LANDMARK_SRC.relative_to(ROOT))}
    for name in ("R192", "P192"):
        _, _, rep = build_student(name, Path(a.work))
        out[name] = dict(summary=copy_summary(rep), **rep)
        print(name, out[name]["summary"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
