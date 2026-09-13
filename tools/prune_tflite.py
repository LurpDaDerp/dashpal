#!/usr/bin/env python3
"""Remove dangling tensors from a .tflite flatbuffer.

The quantizer rewrites weights and activations in place and `gc_buffers` empties the buffers
nobody references, but the TENSOR entries of the old float activations / weights stay in the
subgraph.  TensorFlow Lite Micro's memory planner gives a tensor that no operator ever uses a
whole-graph lifetime, so those entries inflate the arena 4-5x (measured: detector 2,474,816 ->
475,696 B, mesh 2,509,232 -> 890,976 B) while the outputs are bit-identical.  This tool keeps only
the tensors referenced by an operator or by the subgraph inputs / outputs, remaps every index,
drops the buffers that became unreferenced, and verifies the pruned model against the original
in the LiteRT interpreter on a set of inputs (bit-identical outputs required).

    python tools/prune_tflite.py model.tflite [--inputs crops.npz:key] [--out pruned.tflite] [--in-place]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from quantize_tflite import gc_buffers, load_model, save_model  # noqa: E402


def prune_dangling_tensors(model) -> tuple[int, int]:
    """Drop every tensor no operator / subgraph I/O references; returns (tensors removed, buffers removed)."""

    def as_list(v):
        return [] if v is None else [int(i) for i in v]

    removed_t = 0
    for graph in model.subgraphs:
        used = set(as_list(graph.inputs)) | set(as_list(graph.outputs))
        for op in graph.operators:
            used |= {i for i in as_list(op.inputs) if i >= 0}
            used |= {i for i in as_list(op.outputs) if i >= 0}
            used |= {i for i in as_list(getattr(op, "intermediates", None)) if i >= 0}
        keep = sorted(used)
        remap = {old: new for new, old in enumerate(keep)}
        removed_t += len(graph.tensors) - len(keep)
        graph.tensors = [graph.tensors[i] for i in keep]
        graph.inputs = [remap[i] for i in as_list(graph.inputs)]
        graph.outputs = [remap[i] for i in as_list(graph.outputs)]
        for op in graph.operators:
            op.inputs = [remap[i] if i >= 0 else i for i in as_list(op.inputs)]
            op.outputs = [remap[i] if i >= 0 else i for i in as_list(op.outputs)]
            inter = as_list(getattr(op, "intermediates", None))
            if inter:
                op.intermediates = [remap[i] for i in inter]
    removed_b = gc_buffers(model)
    return removed_t, removed_b


def run_all(model_bytes: bytes, inputs: np.ndarray) -> list[np.ndarray]:
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_content=model_bytes)
    it.allocate_tensors()
    d_in = it.get_input_details()[0]
    outs = []
    for x in inputs:
        if x.dtype == np.uint8 and d_in["dtype"] == np.int8:
            x = (x.astype(np.int16) - 128).astype(np.int8)   # the firmware's pixel - 128
        it.set_tensor(d_in["index"], np.ascontiguousarray(x[None].astype(d_in["dtype"])))
        it.invoke()
        outs.append(np.concatenate([it.get_tensor(o["index"]).astype(np.float32).ravel() for o in it.get_output_details()]))
    return outs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--inputs", help="npz:key of int8/uint8 inputs (N,H,W,3) to verify on; default: 8 random int8 tensors")
    parser.add_argument("--max-inputs", type=int, default=0)
    parser.add_argument("--backup-dir", type=Path, help="copy the original here before overwriting")
    args = parser.parse_args()
    original = args.model.read_bytes()
    model = load_model(args.model)
    n_t = sum(len(g.tensors) for g in model.subgraphs)
    removed_t, removed_b = prune_dangling_tensors(model)
    import flatbuffers  # noqa: E402  (save_model writes to a path; build the bytes here)

    builder = flatbuffers.Builder(1 << 24)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    pruned = bytes(builder.Output())
    # verification
    from ai_edge_litert.interpreter import Interpreter

    probe = Interpreter(model_content=original); probe.allocate_tensors()
    d_in = probe.get_input_details()[0]
    if args.inputs:
        path, key = args.inputs.split(":")
        inputs = np.load(path)[key]
        if args.max_inputs:
            inputs = inputs[: args.max_inputs]
    else:
        rng = np.random.default_rng(0)
        inputs = rng.integers(-128, 128, size=(8, *d_in["shape"][1:]), dtype=np.int8)
    a = run_all(original, inputs); b = run_all(pruned, inputs)
    worst = max(float(np.abs(x - y).max()) for x, y in zip(a, b))
    print(f"{args.model.name}: tensors {n_t} -> {n_t - removed_t} (removed {removed_t}), buffers removed {removed_b}, "
          f"bytes {len(original):,} -> {len(pruned):,}, max |diff| over {len(inputs)} inputs = {worst:.3e}")
    if worst != 0.0:
        print("NOT bit-identical; nothing written")
        return 1
    if args.in_place or args.out:
        if args.backup_dir:
            args.backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.model, args.backup_dir / args.model.name)
        target = args.model if args.in_place else args.out
        target.write_bytes(pruned)
        print(f"wrote {target} sha256 {hashlib.sha256(pruned).hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
