"""Shared helpers for the WE2 model tools: TFLite flatbuffer editing, interpreter runs, paths.

Every script in tools/models/ imports this module. Nothing here writes outside the dashpal tree.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import flatbuffers
from ai_edge_litert import schema_py_generated as schema

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
WORK = ROOT / "build_models_probe" / "t1"          # intermediates of track T1
OUT = ROOT / "firmware" / "we2" / "models"          # final artefacts
VELA = ROOT / ".venv-models" / "bin" / "vela"
VELA_INI = ROOT / "build_models_probe" / "himax_vela.ini"
LANDMARK_SRC = MODELS / "face_landmarks_detector.tflite"
TASK = MODELS / "face_landmarker.task"
SHIPPED_QATB = ROOT / "firmware" / "xiao_esp32s3_sense" / "models" / "face_landmarks_detector_int8.tflite"

T = schema.TensorType
OP = schema.BuiltinOperator
OP_NAME = {v: k for k, v in OP.__dict__.items() if not k.startswith("_")}
NP_OF = {T.FLOAT32: np.float32, T.FLOAT16: np.float16, T.INT32: np.int32, T.INT8: np.int8, T.UINT8: np.uint8,
         T.INT64: np.int64, T.INT16: np.int16}

# MediaPipe 478-mesh index sets used by the fidelity metrics
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
IRIS = list(range(468, 478))
EYE_IRIS = EYE_R + EYE_L + IRIS


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- flatbuffer I/O
def load(path: Path):
    m = schema.ModelT.InitFromPackedBuf(Path(path).read_bytes(), 0)
    for g in m.subgraphs:
        for op in g.operators:
            op.inputs = [int(v) for v in op.inputs]
            op.outputs = [int(v) for v in op.outputs]
        g.inputs = [int(v) for v in g.inputs]
        g.outputs = [int(v) for v in g.outputs]
    return m


def gc(model) -> None:
    """Drop tensors no operator or graph I/O uses, then buffers no tensor uses."""
    for g in model.subgraphs:
        used = set(g.inputs) | set(g.outputs)
        for op in g.operators:
            used |= {i for i in op.inputs if i >= 0} | set(op.outputs)
        keep = sorted(used)
        remap = {o: n for n, o in enumerate(keep)}
        g.tensors = [g.tensors[i] for i in keep]
        for op in g.operators:
            op.inputs = [remap[i] if i >= 0 else i for i in op.inputs]
            op.outputs = [remap[i] for i in op.outputs]
        g.inputs = [remap[i] for i in g.inputs]
        g.outputs = [remap[i] for i in g.outputs]
    used_b = {0}
    for g in model.subgraphs:
        used_b |= {int(t.buffer) for t in g.tensors}
    keep_b = sorted(used_b)
    rb = {o: n for n, o in enumerate(keep_b)}
    model.buffers = [model.buffers[i] for i in keep_b]
    for g in model.subgraphs:
        for t in g.tensors:
            t.buffer = rb[int(t.buffer)]
    model.metadata = []
    model.metadataBuffer = []
    model.signatureDefs = []


def save(model, path: Path) -> bytes:
    gc(model)
    b = flatbuffers.Builder(1 << 25)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    data = bytes(b.Output())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return data


def code_of(model, op) -> int:
    oc = model.operatorCodes[op.opcodeIndex]
    return max(int(oc.builtinCode), int(oc.deprecatedBuiltinCode))


def opname(model, op) -> str:
    oc = model.operatorCodes[op.opcodeIndex]
    c = code_of(model, op)
    if c == OP.CUSTOM:
        return "CUSTOM:" + (oc.customCode.decode() if isinstance(oc.customCode, bytes) else str(oc.customCode))
    return OP_NAME.get(c, str(c))


def opcode_index(model, code: int, version: int = 1, custom: str | None = None) -> int:
    for i, oc in enumerate(model.operatorCodes):
        if max(int(oc.builtinCode), int(oc.deprecatedBuiltinCode)) == code:
            cc = oc.customCode.decode() if isinstance(oc.customCode, bytes) else oc.customCode
            if custom is None or cc == custom:
                oc.version = max(int(oc.version), version)
                return i
    oc = schema.OperatorCodeT()
    oc.builtinCode = code
    oc.deprecatedBuiltinCode = min(code, 127)
    oc.version = version
    if custom is not None:
        oc.customCode = custom
    model.operatorCodes.append(oc)
    return len(model.operatorCodes) - 1


def is_const(model, t) -> bool:
    d = model.buffers[t.buffer].data
    return d is not None and len(d) > 0


def arr(model, t) -> np.ndarray:
    d = model.buffers[t.buffer].data
    if d is None or len(d) == 0:
        return np.zeros(0, NP_OF[t.type])
    return np.frombuffer(bytes(np.asarray(d, np.uint8)), NP_OF[t.type]).reshape([int(v) for v in t.shape]).copy()


def set_arr(model, t, a: np.ndarray, ttype=None) -> None:
    buf = schema.BufferT()
    buf.data = np.frombuffer(np.ascontiguousarray(a).tobytes(), np.uint8)
    model.buffers.append(buf)
    t.buffer = len(model.buffers) - 1
    if ttype is not None:
        t.type = ttype


def new_tensor(g, shape, ttype, name: str, model=None, data: np.ndarray | None = None) -> int:
    t = schema.TensorT()
    t.shape = [int(v) for v in shape]
    t.type = ttype
    t.name = name.encode() if isinstance(name, str) else name
    t.buffer = 0
    g.tensors.append(t)
    if data is not None:
        set_arr(model, t, data)
    return len(g.tensors) - 1


def new_op(model, code, inputs, outputs, options=None, options_type=0, version=1, custom=None, custom_options=None):
    op = schema.OperatorT()
    op.opcodeIndex = opcode_index(model, code, version, custom)
    op.inputs = list(inputs)
    op.outputs = list(outputs)
    op.builtinOptionsType = options_type
    op.builtinOptions = options
    if custom_options is not None:
        op.customOptions = np.frombuffer(bytes(custom_options), np.uint8)
        op.customOptionsFormat = 0
    return op


def tname(t) -> str:
    return t.name.decode() if isinstance(t.name, bytes) else str(t.name)


def prod_cons(g):
    prod, cons = {}, collections.defaultdict(list)
    for i, op in enumerate(g.operators):
        for t in op.outputs:
            prod[t] = i
        for t in op.inputs:
            if t >= 0:
                cons[t].append(i)
    return prod, cons


def to_float32(src: Path, dst: Path) -> dict:
    """Widen the fp16 constants of a stock MediaPipe model to fp32 (exact) and remove the DEQUANTIZE
    ops that fed them; every constant used by several ops gets its own copy; tensor names made unique;
    dynamic batch signatures set to 1. Graph maths unchanged."""
    m = load(src)
    g = m.subgraphs[0]
    prod, cons = prod_cons(g)
    drop = set()
    replace = {}
    for i, op in enumerate(g.operators):
        if code_of(m, op) == OP.DEQUANTIZE:
            src_t = g.tensors[op.inputs[0]]
            if is_const(m, src_t):
                out = g.tensors[op.outputs[0]]
                set_arr(m, out, arr(m, src_t).astype(np.float32), T.FLOAT32)
                out.quantization = None
                drop.add(i)
    g.operators = [op for i, op in enumerate(g.operators) if i not in drop]
    seen = set()
    cloned = 0
    for op in g.operators:
        for j, ti in enumerate(op.inputs):
            if ti < 0 or not is_const(m, g.tensors[ti]):
                continue
            if ti in seen:
                nt = copy.deepcopy(g.tensors[ti])
                g.tensors.append(nt)
                set_arr(m, nt, arr(m, g.tensors[ti]))
                op.inputs[j] = len(g.tensors) - 1
                cloned += 1
            else:
                seen.add(ti)
    names = set()
    for i, t in enumerate(g.tensors):
        n = tname(t)
        if n in names:
            t.name = (n + "_u%d" % i).encode()
        names.add(tname(t))
        if t.shapeSignature is not None:
            t.shapeSignature = [1 if int(d) == -1 else int(d) for d in t.shapeSignature]
    save(m, dst)
    return {"dequantize_removed": len(drop), "constants_cloned": cloned}


# ----------------------------------------------------------------------------- interpreter
def interpreter(path_or_bytes, preserve: bool = False, ref: bool = False):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    kw = dict(experimental_op_resolver_type=OpResolverType.BUILTIN_REF if ref else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
              experimental_preserve_all_tensors=preserve)
    if isinstance(path_or_bytes, (bytes, bytearray)):
        it = Interpreter(model_content=bytes(path_or_bytes), **kw)
    else:
        it = Interpreter(model_path=str(path_or_bytes), **kw)
    it.allocate_tensors()
    return it


def quantize_input(x: np.ndarray, d) -> np.ndarray:
    if d["dtype"] == np.float32:
        return x.astype(np.float32)
    s, z = d["quantization"]
    info = np.iinfo(d["dtype"])
    return np.clip(np.round(x / s + z), info.min, info.max).astype(d["dtype"])


def dequant(y: np.ndarray, d) -> np.ndarray:
    if d["dtype"] == np.float32:
        return y.astype(np.float32)
    s, z = d["quantization"]
    return (y.astype(np.float32) - z) * s


def run_mesh(path_or_it, crops_u8: np.ndarray) -> dict:
    """Run a 478-mesh model (float or integer input) on uint8 256x256 crops (input = u8/255).
    Returns {'lm': N x 478 x 3 (crop pixels), 'presence': N logits}."""
    it = path_or_it if not isinstance(path_or_it, (str, Path, bytes)) else interpreter(path_or_it)
    di = it.get_input_details()[0]
    outs = it.get_output_details()
    o_lm = [d for d in outs if int(np.prod(d["shape"])) == 1434][0]
    o_pr = [d for d in outs if int(np.prod(d["shape"])) == 1]
    lm, pr = [], []
    for x in crops_u8:
        it.set_tensor(di["index"], quantize_input(x.astype(np.float32)[None] / 255.0, di))
        it.invoke()
        lm.append(dequant(it.get_tensor(o_lm["index"]), o_lm).reshape(478, 3))
        pr.append(float(dequant(it.get_tensor(o_pr[0]["index"]), o_pr[0]).ravel()[0]) if o_pr else np.nan)
    return {"lm": np.array(lm), "presence": np.array(pr)}


def rel_iris(L: np.ndarray) -> np.ndarray:
    """Iris centre minus eye-corner midpoint over eye width, per eye: N x 2 x 2."""
    res = []
    for iris, a, b in ((range(468, 473), 33, 133), (range(473, 478), 263, 362)):
        c = L[:, list(iris), :2].mean(1)
        mid = (L[:, a, :2] + L[:, b, :2]) / 2
        w = np.linalg.norm(L[:, a, :2] - L[:, b, :2], axis=1)[:, None]
        res.append((c - mid) / w)
    return np.stack(res, 1)


# eye aspect ratio points, gaze-deploy dms/eyes.py (RIGHT_EAR, LEFT_EAR): input of drowsy_no_blend
EAR_PTS = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))


def ear(L: np.ndarray) -> np.ndarray:
    """EAR per eye, N x 2 [right, left], from N x 478 x (2|3) landmarks in an isotropic pixel frame (x, y only)."""
    out = []
    for p1, p2, p3, p4, p5, p6 in EAR_PTS:
        d = lambda a, b: np.linalg.norm(L[:, a, :2] - L[:, b, :2], axis=-1)
        out.append((d(p2, p6) + d(p3, p5)) / (2.0 * d(p1, p4)))
    return np.stack(out, 1)


def fidelity(q: np.ndarray, ref: np.ndarray) -> dict:
    """Landmark fidelity of q against ref (both N x 478 x 3 in 256-px crop pixels)."""
    d = np.linalg.norm(q[..., :2] - ref[..., :2], axis=-1)
    eq, er = ear(q), ear(ref)
    ea = np.abs(eq - er)
    erel = ea / np.maximum(er, 1e-6) * 100
    ri = np.abs(rel_iris(q) - rel_iris(ref)) * 100
    ri_eye = np.linalg.norm(rel_iris(q) - rel_iris(ref), axis=-1) * 100   # 2-D distance per eye
    return {
        "n": int(len(q)),
        "all478_mean_px": float(d.mean()),
        "eye_iris_mean_px": float(d[:, EYE_IRIS].mean()),
        "eye_contour_mean_px": float(d[:, EYE_R + EYE_L].mean()),
        "iris_mean_px": float(d[:, IRIS].mean()),
        "iris_p95_px": float(np.percentile(d[:, IRIS], 95)),
        "iris_rel_eye_mean_pct": float(ri.mean()),
        "iris_rel_eye_p95_pct": float(np.percentile(ri, 95)),
        "iris_rel_eye_2d_p95_pct": float(np.percentile(ri_eye, 95)),
        "ear_abs_mean": float(ea.mean()),
        "ear_abs_p95": float(np.percentile(ea, 95)),
        "ear_rel_p95_pct": float(np.percentile(erel, 95)),
        "ear_rel_max_pct": float(erel.max()),
    }


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
