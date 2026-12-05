#!/usr/bin/env python3
"""Landmark student candidates for board timing (track L, L2) and the exact head prune of the shipped landmark (L1, 4a).

Graph surgery on MediaPipe's float landmark graph (models/face_landmarks_detector.tflite, fp16 widened to fp32):
  prune   the graph outputs the firmware reads are kept: Identity (1434 landmark values) and Identity_1 (presence logit,
          dpv_pipe.c); Identity_2 (a LOGISTIC of a third 1-channel 2x2 conv) is read by nobody and is removed with its
          conv. Kept outputs are bit-identical (the removed ops do not feed them); `prune-check` proves it with LiteRT.
  relu    every PRELU becomes RELU (= PReLU with slopes 0): fused into its producer (CONV_2D / DEPTHWISE_CONV_2D / ADD
          without activation whose output has no other reader), otherwise a RELU op.
  size    input 192 x 192: shapes re-derived (96, 48, 24, 12, 6, 3); the last stride-2 2x2 VALID downsample (conv and
          max pool) would turn 3 x 3 into 1 x 1, so a zero PAD 3x3 -> 4x4 (bottom/right) goes in front of it ("changed
          tail": no new weights, every conv keeps the teacher's shape).
  prelu   kept PReLUs get the shipped rewrite for the NPU (prelu_rewrite.py inner=dwmax stream=minmax).

Weights: the teacher's (a trained-weight stand-in, so Vela's weight compression is realistic; the timing does not depend
on the values otherwise). Quantised with tools/models/quant.py on 16 seeded random images (min/max): "a16w8" = every op
16x8 like the shipped landmark model, "int8" = int8 with int16 heads like the QAT track's model.

    .venv-models/bin/python -B tools/we2/l2_candidates.py build      # build_l2/<cand>_<prec>.tflite + Vela runs
    .venv-models/bin/python -B tools/we2/l2_candidates.py prune-check
    .venv-models/bin/python -B tools/we2/l2_candidates.py copymap    # build_l2/copy_map.json (teacher -> student)

Nothing here ran on the WE2: every time is a Vela estimate until the board measures it.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "models"))
import common as C  # noqa: E402
import prelu_rewrite as PR  # noqa: E402
import quant as Q  # noqa: E402
from ai_edge_litert import schema_py_generated as schema  # noqa: E402

OP, T = C.OP, C.T
TEACHER = ROOT / "models" / "face_landmarks_detector.tflite"
OUT = ROOT / "build_l2"
VELA_SH = ROOT / "tools" / "models" / "gaze" / "vela" / "run_vela.sh"
KEEP_OUTPUTS = ("Identity", "Identity_1")
SAME_PAD, VALID_PAD = 0, 1          # tflite Padding enum
ACT_NONE, ACT_RELU = 0, 1

# name: (input px, relu, keep prelu rewrite)
CANDIDATES = {
    "R192": (192, True),
    "R256": (256, True),
    "P192": (192, False),
}
PRECISIONS = ("a16w8", "int8")


# ----------------------------------------------------------------------------- graph helpers
def _name(g, t):
    return C.tname(g.tensors[t])


def prune_outputs(m, keep=KEEP_OUTPUTS) -> list[str]:
    """Keep only the named graph outputs and drop every op that no longer reaches one. Returns the dropped op names."""
    g = m.subgraphs[0]
    g.outputs = [t for t in g.outputs if _name(g, t) in keep]
    if sorted(_name(g, t) for t in g.outputs) != sorted(keep):
        raise SystemExit(f"outputs {keep} not all found")
    prod, _ = C.prod_cons(g)
    live, stack = set(), list(g.outputs)
    while stack:
        p = prod.get(stack.pop())
        if p is None or p in live:
            continue
        live.add(p)
        stack += [t for t in g.operators[p].inputs if t >= 0]
    dropped = [f"{C.opname(m, op)}:{_name(g, op.outputs[0])}" for i, op in enumerate(g.operators) if i not in live]
    g.operators = [op for i, op in enumerate(g.operators) if i in live]
    return dropped


def prelu_to_relu(m) -> dict:
    g = m.subgraphs[0]
    prod, cons = C.prod_cons(g)
    keep_ops, fused, standalone = [], 0, 0
    remove = set()
    for i, op in enumerate(g.operators):
        if C.code_of(m, op) != OP.PRELU:
            continue
        x, y = op.inputs[0], op.outputs[0]
        p = prod.get(x)
        pop = g.operators[p] if p is not None else None
        can_fuse = (pop is not None and C.code_of(m, pop) in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D, OP.ADD)
                    and getattr(pop.builtinOptions, "fusedActivationFunction", 1) == ACT_NONE
                    and len(cons[x]) == 1 and x not in g.outputs)
        if can_fuse:
            pop.builtinOptions.fusedActivationFunction = ACT_RELU
            pop.outputs[0] = y
            remove.add(i)
            fused += 1
        else:
            g.operators[i] = C.new_op(m, OP.RELU, [x], [y])
            standalone += 1
    g.operators = [op for i, op in enumerate(g.operators) if i not in remove]
    del keep_ops
    return {"relu_fused": fused, "relu_ops": standalone}


def _out_hw(n, k, s, pad):
    return math.ceil(n / s) if pad == SAME_PAD else (n - k) // s + 1


def propagate(m, in_px: int) -> None:
    """Re-derive every activation shape for a square input of in_px (ops of this graph only)."""
    g = m.subgraphs[0]
    shp = {}
    for t in g.inputs:
        g.tensors[t].shape = [1, in_px, in_px, 3]
        shp[t] = [1, in_px, in_px, 3]

    def s(t):
        if t in shp:
            return shp[t]
        return [int(v) for v in g.tensors[t].shape]

    for op in g.operators:
        c = C.code_of(m, op)
        x = s(op.inputs[0])
        o = op.builtinOptions
        if c in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            w = [int(v) for v in g.tensors[op.inputs[1]].shape]
            kh, kw = w[1], w[2]
            ch = w[0] if c == OP.CONV_2D else w[3]
            out = [1, _out_hw(x[1], kh, o.strideH, o.padding), _out_hw(x[2], kw, o.strideW, o.padding), ch]
        elif c == OP.MAX_POOL_2D:
            out = [1, _out_hw(x[1], o.filterHeight, o.strideH, o.padding), _out_hw(x[2], o.filterWidth, o.strideW, o.padding), x[3]]
        elif c == OP.PAD:
            p = C.arr(m, g.tensors[op.inputs[1]]).reshape(4, 2)
            out = [int(x[d] + p[d, 0] + p[d, 1]) for d in range(4)]
        elif c == OP.RESHAPE:
            out = [int(v) for v in g.tensors[op.outputs[0]].shape]
        else:   # elementwise: ADD, PRELU, RELU, MAXIMUM, MINIMUM, LOGISTIC
            out = list(x)
        if min(out) <= 0:
            raise ValueError(f"{C.opname(m, op)} {_name(g, op.outputs[0])}: shape {out} from {x}")
        shp[op.outputs[0]] = out
        g.tensors[op.outputs[0]].shape = out
    for t in g.tensors:
        if t.shapeSignature is not None:
            t.shapeSignature = [int(v) for v in t.shape]


def insert_tail_pad(m, in_px: int) -> list[str]:
    """Zero PAD (bottom/right by 1) in front of every stride-2 VALID 2x2 conv / max pool whose input side is odd."""
    g = m.subgraphs[0]
    propagate_safe(m, in_px)
    _, cons = C.prod_cons(g)
    added, done = [], {}
    new_ops = []
    for op in g.operators:
        c = C.code_of(m, op)
        o = op.builtinOptions
        if c in (OP.CONV_2D, OP.MAX_POOL_2D) and o.padding == VALID_PAD and o.strideH == 2:
            x = op.inputs[0]
            h = int(g.tensors[x].shape[1])
            if h % 2:
                if x not in done:
                    t = g.tensors[x]
                    pt = C.new_tensor(g, [1, h + 1, int(t.shape[2]) + 1, int(t.shape[3])], T.FLOAT32, _name(g, x) + "/tail_pad")
                    pv = C.new_tensor(g, [4, 2], T.INT32, _name(g, x) + "/tail_pad_paddings", m,
                                      np.array([[0, 0], [0, 1], [0, 1], [0, 0]], np.int32))
                    new_ops.append(C.new_op(m, OP.PAD, [x, pv], [pt]))
                    done[x] = pt
                    added.append(f"PAD {h}x{h} -> {h + 1}x{h + 1} before {_name(g, op.outputs[0])}")
                op.inputs[0] = done[x]
        new_ops.append(op)
    g.operators = new_ops
    return added


def propagate_safe(m, in_px):
    """Shapes up to the first op that cannot take its input (used before the tail pad exists)."""
    try:
        propagate(m, in_px)
    except ValueError:
        pass


def fix_reshape_and_check(m) -> None:
    g = m.subgraphs[0]
    for t in g.outputs:
        if _name(g, t) == "Identity" and [int(v) for v in g.tensors[t].shape] != [1, 1, 1, 1434]:
            raise SystemExit(f"landmark output shape {g.tensors[t].shape}")


def float_student(name: str, work: Path) -> tuple[Path, dict]:
    px, relu = CANDIDATES[name]
    f32 = work / "teacher_f32.tflite"
    if not f32.exists():
        C.to_float32(TEACHER, f32)
    m = C.load(f32)
    info = {"name": name, "input_px": px, "act": "relu" if relu else "prelu"}
    info["pruned_ops"] = prune_outputs(m)
    if relu:
        info.update(prelu_to_relu(m))
    info["tail"] = insert_tail_pad(m, px) if px != 256 else []
    propagate(m, px)
    fix_reshape_and_check(m)
    out = work / f"{name}_f32_raw.tflite"
    C.save(m, out)
    if not relu:
        rw = work / f"{name}_f32.tflite"
        info["prelu_rewrite"] = PR.rewrite(out, rw, inner="dwmax", stream="minmax")
        out = rw
    return out, info


def run_float(path: Path, x: np.ndarray) -> dict:
    it = C.interpreter(path)
    di = it.get_input_details()[0]
    it.set_tensor(di["index"], x)
    it.invoke()
    return {d["name"]: it.get_tensor(d["index"]).copy() for d in it.get_output_details()}


def quantise(fp: Path, px: int, prec: str, out: Path) -> None:
    rng = np.random.default_rng(1234)
    imgs = rng.random((16, px, px, 3), dtype=np.float32)
    st = Q.calibrate(fp, imgs)
    n_ops = len(C.load(fp).subgraphs[0].operators)
    int16 = set(range(n_ops)) if prec == "a16w8" else set()
    Q.quantize(fp, out, st, mode="minmax", int16_ops=int16, head_ops=Q.head_ops_of(fp))


def vela(model: Path, mode: str) -> Path:
    od = model.parent / "vela" / f"{model.stem}_{mode}"
    subprocess.run(["bash", str(VELA_SH), str(model), str(od), mode], check=False)
    return od


def vela_summary(od: Path) -> dict:
    import csv
    s = next(od.glob("*_summary_*.csv"), None)
    if s is None:
        return {"error": (od / "vela_stdout.txt").read_text()[-400:] if (od / "vela_stdout.txt").exists() else "no output"}
    r = list(csv.DictReader(open(s)))[0]
    g = lambda k: float(r.get(k, 0) or 0)  # noqa: E731
    vt = next(od.glob("*_vela.tflite"))
    return {"time_ms": round(g("inference_time") * 1e3, 2), "arena_bytes": int(g("sram_memory_used") * 1024),
            "flash_read_bytes": int(g("off_chip_flash_total_bytes")), "flash_weight_read_bytes": int(g("off_chip_flash_weight_read_bytes")),
            "encoded_weights": int(g("total_npu_encoded_weights")), "vela_file": str(vt.relative_to(ROOT)),
            "vela_bytes": vt.stat().st_size, "cpu_ops": (od / "vela_stdout.txt").read_text().count("CPU operator")}


def cmd_build(a) -> int:
    OUT.mkdir(exist_ok=True)
    work = OUT / "work"
    work.mkdir(exist_ok=True)
    report = {}
    for name in a.only or CANDIDATES:
        fp, info = float_student(name, work)
        px = CANDIDATES[name][0]
        y = run_float(fp, np.full((1, px, px, 3), 0.5, np.float32))
        info["float_outputs"] = {k: list(v.shape) for k, v in y.items()}
        for prec in PRECISIONS:
            q = OUT / f"{name}_{prec}.tflite"
            quantise(fp, px, prec, q)
            e = dict(info, precision=prec, file=str(q.relative_to(ROOT)))
            for mode in ("My_Mem_Mode_Parent", "WE2_Sram_Only"):
                e[mode] = vela_summary(vela(q, mode))
            report[f"{name}_{prec}"] = e
            print(name, prec, e["My_Mem_Mode_Parent"].get("time_ms"), e["WE2_Sram_Only"].get("time_ms"), flush=True)
    old = json.loads((OUT / "candidates.json").read_text()) if (OUT / "candidates.json").exists() else {}
    old.update(report)
    C.write_json(OUT / "candidates.json", old)
    return 0


def cmd_prune_check(a) -> int:
    """Shipped float graph and its pruned copy, and the shipped a16w8 model and its pruned copy: kept outputs equal."""
    work = OUT / "work"
    work.mkdir(parents=True, exist_ok=True)
    res = {}
    pairs = [("float", work / "teacher_f32.tflite")]
    shipped = ROOT / "firmware" / "we2" / "models" / "face_landmarks_v2_dp_a16w8.tflite"
    if shipped.exists():
        pairs.append(("a16w8", shipped))
    if not pairs[0][1].exists():
        C.to_float32(TEACHER, pairs[0][1])
    rng = np.random.default_rng(7)
    for tag, src in pairs:
        m = C.load(src)
        dropped = prune_outputs(m)
        dst = OUT / f"lmk_{tag}_pruned.tflite"
        C.save(m, dst)
        it_a, it_b = C.interpreter(src), C.interpreter(dst)
        da, db = it_a.get_input_details()[0], it_b.get_input_details()[0]
        n, worst = 0, 0
        for k in range(a.n):
            u8 = rng.integers(0, 256, (1, 256, 256, 3), dtype=np.uint8)
            x = u8.astype(np.float32) / 255.0 if da["dtype"] == np.float32 else C.quantize_input(u8.astype(np.float32) / 255.0, da)
            ya = {}
            for it, d in ((it_a, da), (it_b, db)):
                it.set_tensor(d["index"], x)
                it.invoke()
                ya[id(it)] = {o["name"]: it.get_tensor(o["index"]).copy() for o in it.get_output_details()}
            A, B = ya[id(it_a)], ya[id(it_b)]
            for nm in KEEP_OUTPUTS:
                worst = max(worst, int(np.count_nonzero(A[nm] != B[nm])))
            n += 1
        res[tag] = {"source": str(src.relative_to(ROOT)), "pruned": str(dst.relative_to(ROOT)), "dropped_ops": dropped,
                    "inputs": n, "differing_values_max": worst, "identical": worst == 0}
        print(tag, res[tag]["identical"], dropped)
    if a.vela and (OUT / "lmk_a16w8_pruned.tflite").exists():
        res["a16w8"]["vela"] = vela_summary(vela(OUT / "lmk_a16w8_pruned.tflite", "My_Mem_Mode_Parent"))
    C.write_json(OUT / "prune_check.json", res)
    return 0 if all(v["identical"] for v in res.values()) else 1


def cmd_copymap(a) -> int:
    """Teacher -> student weight map: every CONV_2D / DEPTHWISE_CONV_2D of each student by output-tensor name."""
    work = OUT / "work"
    f32 = work / "teacher_f32.tflite"
    if not f32.exists():
        C.to_float32(TEACHER, f32)
    tm = C.load(f32)
    tg = tm.subgraphs[0]
    teacher = {}
    for op in tg.operators:
        if C.code_of(tm, op) in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            teacher[C.tname(tg.tensors[op.inputs[1]])] = [int(v) for v in tg.tensors[op.inputs[1]].shape]
    prelus = [C.tname(tg.tensors[op.outputs[0]]) for op in tg.operators if C.code_of(tm, op) == OP.PRELU]
    out = {"teacher": str(TEACHER.relative_to(ROOT)), "teacher_convs": len(teacher), "teacher_prelus": len(prelus)}
    for name in CANDIDATES:
        raw = work / f"{name}_f32_raw.tflite"
        if not raw.exists():
            float_student(name, work)
        sm = C.load(raw)
        sg = sm.subgraphs[0]
        rows, fresh = [], []
        for op in sg.operators:
            c = C.code_of(sm, op)
            if c in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
                wn = C.tname(sg.tensors[op.inputs[1]])
                ws = [int(v) for v in sg.tensors[op.inputs[1]].shape]
                rows.append({"weight": wn, "shape": ws, "action": "copy" if teacher.get(wn) == ws else "fresh"})
                if teacher.get(wn) != ws:
                    fresh.append(wn)
            elif c == OP.PAD and "tail_pad" in C.tname(sg.tensors[op.outputs[0]]):
                rows.append({"op": "PAD", "output": C.tname(sg.tensors[op.outputs[0]]), "action": "new, no weights"})
        px, relu = CANDIDATES[name]
        out[name] = {"input_px": px, "convs_copied": sum(r.get("action") == "copy" for r in rows), "fresh_layers": fresh,
                     "dropped": "Identity_2 head (1-channel 2x2 conv + LOGISTIC): output not read by the firmware",
                     "activations": ("all 69 PReLU -> ReLU: initialise as PReLU slope 0 (relu = max(x, 0)), "
                                     "the teacher's slopes are dropped" if relu else
                                     "all 69 PReLU kept: slopes copy (exported with the dwmax/minmax NPU rewrite)"),
                     "rows": rows}
    C.write_json(OUT / "copy_map.json", out)
    print({k: (v["convs_copied"], v["fresh_layers"]) for k, v in out.items() if isinstance(v, dict) and "rows" in v})
    return 0


# ----------------------------------------------------------------------------- split and flash plan
def subgraph(src: Path, dst: Path, inputs: list[str] | None, outputs: list[str]) -> None:
    """Copy of src cut to the named inputs/outputs (ops between them only, original order)."""
    m = C.load(src)
    g = m.subgraphs[0]
    byname = {C.tname(t): i for i, t in enumerate(g.tensors)}
    ins = [byname[n] for n in inputs] if inputs else list(g.inputs)
    outs = [byname[n] for n in outputs]
    prod, _ = C.prod_cons(g)
    live, stack = set(), list(outs)
    while stack:
        t = stack.pop()
        if t in ins:
            continue
        p = prod.get(t)
        if p is None or p in live:
            continue
        live.add(p)
        stack += [x for x in g.operators[p].inputs if x >= 0]
    for i in live:
        for x in g.operators[i].inputs:
            if x >= 0 and x not in ins and not C.is_const(m, g.tensors[x]) and prod.get(x) not in live:
                raise SystemExit(f"cut leaves {C.tname(g.tensors[x])} without a producer")
    g.operators = [op for i, op in enumerate(g.operators) if i in live]
    g.inputs, g.outputs = ins, outs
    C.save(m, dst)


def head_cut(q: Path) -> str:
    m = C.load(q)
    g = m.subgraphs[0]
    cut = {g.operators[h].inputs[0] for h in Q.head_ops_of(q)}
    if len(cut) != 1:
        raise SystemExit(f"{q.name}: head convs read {len(cut)} tensors")
    return C.tname(g.tensors[cut.pop()])


SRAM2_BYTES = 0x60000            # WE2 SRAM2 (384 KiB), where the probe copies the backbone tail
SRAM2_MARGIN = 4096
CAND_BASE, FLASH_END, PART_ALIGN = 0x600000, 0x1000000, 0x10000   # free flash above gaze B's slot; 16 MiB QSPI


def block_cuts(q: Path) -> list[tuple[int, str, int]]:
    """(op index, tensor, constant bytes after it) for every point where exactly one activation crosses."""
    m = C.load(q)
    g = m.subgraphs[0]
    n = len(g.operators)
    last_use = {}
    for i, op in enumerate(g.operators):
        for x in op.inputs:
            if x >= 0 and not C.is_const(m, g.tensors[x]):
                last_use[x] = i
    for t in g.outputs:
        last_use[t] = n
    cbytes = [sum(len(m.buffers[g.tensors[x].buffer].data) for x in op.inputs if x >= 0 and C.is_const(m, g.tensors[x]))
              for op in g.operators]
    born = {t: -1 for t in g.inputs}
    for i, op in enumerate(g.operators):
        for t in op.outputs:
            born[t] = i
    out = []
    for k in range(n - 1):
        cross = [t for t, b in born.items() if b <= k and last_use.get(t, -1) > k]
        if len(cross) == 1:
            out.append((k, C.tname(g.tensors[cross[0]]), sum(cbytes[k + 1:])))
    return out


def cmd_parts(a) -> int:
    """Three parts per candidate: a = input -> backbone cut (flash), b = cut -> head input (sized for SRAM2),
    h = the two head convs (main SRAM). Vela: a for flash (My_Mem_Mode_Parent), b and h for SRAM (WE2_Sram_Only)."""
    rep = json.loads((OUT / "candidates.json").read_text())
    pd = OUT / "parts"
    pd.mkdir(exist_ok=True)
    for key, e in rep.items():
        if a.only and key not in a.only:
            continue
        q = ROOT / e["file"]
        cut_h = head_cut(q)
        bb = pd / f"{key}_bb.tflite"
        subgraph(q, bb, None, [cut_h])
        cuts = [c for c in block_cuts(bb) if c[2] <= SRAM2_BYTES - 40000]
        parts = None
        fa, fb, fh = pd / f"{key}_a.tflite", pd / f"{key}_b.tflite", pd / f"{key}_h.tflite"
        for _k, cut_b, cb in cuts:                       # earliest cut whose tail fits SRAM2 after Vela
            subgraph(q, fb, [cut_b], [cut_h])
            vb = vela_summary(vela(fb, "WE2_Sram_Only"))
            if vb.get("vela_bytes", 1 << 30) > SRAM2_BYTES - SRAM2_MARGIN:
                continue
            subgraph(q, fa, None, [cut_b])
            subgraph(q, fh, [cut_h], list(KEEP_OUTPUTS))
            parts = {"a": {"file": str(fa.relative_to(ROOT)), "cut_after": cut_b, "compiled": "My_Mem_Mode_Parent",
                           "vela": vela_summary(vela(fa, "My_Mem_Mode_Parent")),
                           "vela_sram": vela_summary(vela(fa, "WE2_Sram_Only"))},
                     "b": {"file": str(fb.relative_to(ROOT)), "cut_after": cut_h, "compiled": "WE2_Sram_Only", "vela": vb,
                           "vela_flash": vela_summary(vela(fb, "My_Mem_Mode_Parent")), "const_bytes": cb},
                     "h": {"file": str(fh.relative_to(ROOT)), "compiled": "WE2_Sram_Only",
                           "vela": vela_summary(vela(fh, "WE2_Sram_Only")),
                           "vela_flash": vela_summary(vela(fh, "My_Mem_Mode_Parent"))}}
            break
        if parts is None:
            raise SystemExit(f"{key}: no cut fits SRAM2")
        e["parts"] = parts
        print(key, {p: (v["vela"].get("time_ms"), v["vela"].get("vela_bytes"), v["vela"].get("arena_bytes"))
                    for p, v in parts.items()}, flush=True)
        C.write_json(OUT / "candidates.json", rep)
    return 0


def cmd_plan(a) -> int:
    """Flash offsets for every part (64 KiB aligned from 0x600000), build_l2/flash_plan_l2.json for grove_flash.py
    --plan, and the probe's table firmware/we2/app/dashpal_vision/dpv_l0_cand.h."""
    rep = json.loads((OUT / "candidates.json").read_text())
    off, plan, rows, cands = CAND_BASE, {}, [], []
    (OUT / "flash").mkdir(exist_ok=True)
    for key in sorted(rep):
        e = rep[key]
        idx = {}
        for p in ("a", "b", "h"):
            v = e["parts"][p]["vela"]
            # the flashed copy lives outside vela/ so a re-run of Vela cannot change it under the plan
            dst = OUT / "flash" / f"{key}_{p}_vela.tflite"
            dst.write_bytes((ROOT / v["vela_file"]).read_bytes())
            n = dst.stat().st_size
            slot = (n + PART_ALIGN - 1) // PART_ALIGN * PART_ALIGN
            role = f"{key}_{p}"
            sha = C.sha256(dst)
            plan[role] = {"file": str(dst.relative_to(ROOT)), "bytes": n, "sha256": sha, "flash_off": off,
                          "flash_slot": slot, "vela_time_ms": v["time_ms"], "arena_estimate_bytes": v["arena_bytes"]}
            idx[p] = len(rows)
            rows.append((role, off, n, sha))
            off += slot
        cands.append((key, idx, max(e["parts"][p]["vela"]["arena_bytes"] for p in ("a", "b", "h"))))
    if off > FLASH_END:
        raise SystemExit(f"plan ends at 0x{off:X}, past the 16 MiB flash")
    plan["_meta"] = {"base": CAND_BASE, "end": off, "flash_end": FLASH_END,
                     "note": "L2 timing candidates (track L); the shipped models' offsets are untouched"}
    C.write_json(OUT / "flash_plan_l2.json", plan)
    h = ["/* Generated by tools/we2/l2_candidates.py plan from build_l2/flash_plan_l2.json. Do not edit.",
         " * L0 probe build with DPV_L0_CAND=1 only: landmark student candidates (track L, L2), each in three parts. */",
         "#ifndef DPV_L0_CAND_H", "#define DPV_L0_CAND_H", "", "#include <stdint.h>", "",
         "typedef struct {", "    const char *name;", "    uint32_t flash_off;", "    uint32_t bytes;", "    uint8_t sha256[32];",
         "} dpv_l0_part_t;", "", "typedef struct {", "    const char *name;",
         "    uint8_t a, b, h;      /* indices into DPV_L0_PARTS: backbone head end, backbone tail, landmark heads */",
         "    uint32_t arena_est;   /* largest Vela arena estimate of the three parts */", "} dpv_l0_cand_t;", "",
         f"#define DPV_L0_N_PARTS {len(rows)}u", f"#define DPV_L0_N_CANDS {len(cands)}u", "",
         "static const dpv_l0_part_t DPV_L0_PARTS[DPV_L0_N_PARTS] = {"]
    for role, o, n, sha in rows:
        hb = ", ".join(f"0x{sha[i:i + 2]}" for i in range(0, 64, 2))
        h.append(f'    {{"{role}", 0x{o:06X}u, {n}u, {{{hb}}}}},')
    h += ["};", "", "static const dpv_l0_cand_t DPV_L0_CANDS[DPV_L0_N_CANDS] = {"]
    for key, idx, arena in cands:
        h.append(f'    {{"{key}", {idx["a"]}u, {idx["b"]}u, {idx["h"]}u, {arena}u}},')
    h += ["};", "", "#endif /* DPV_L0_CAND_H */", ""]
    hdr = ROOT / "firmware/we2/app/dashpal_vision/dpv_l0_cand.h"
    hdr.write_text("\n".join(h))
    print(f"plan 0x{CAND_BASE:X}..0x{off:X} ({(off - CAND_BASE) / 1048576:.2f} MiB), {len(rows)} parts; wrote {hdr.relative_to(ROOT)}")
    return 0
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--only", nargs="*", choices=list(CANDIDATES))
    p = sp.add_parser("prune-check")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--vela", action="store_true")
    sp.add_parser("copymap")
    pp = sp.add_parser("parts")
    pp.add_argument("--only", nargs="*")
    sp.add_parser("plan")
    a = ap.parse_args()
    return {"build": cmd_build, "prune-check": cmd_prune_check, "copymap": cmd_copymap, "parts": cmd_parts,
            "plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

