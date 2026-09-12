#!/usr/bin/env python3
"""Extract the MediaPipe detector and mesh models from ``models/face_landmarker.task`` for the
firmware, optionally rewriting float16 weights to float32 (TensorFlow Lite Micro has no
float16 DEQUANTIZE kernel) and verifying the rewritten graph against the original.

The .task bundle is a zip: face_detector.tflite (BlazeFace short range, 128x128 input in
[-1, 1], 896 anchors x 16 regressors + scores), face_landmarks_detector.tflite (the attention
mesh, 256x256 input in [0, 1], outputs 1434 = 478 x 3 landmark coordinates in crop pixels, a
face-presence logit and a tongue-out score), face_blendshapes.tflite (unused here).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "models/face_landmarker.task"
OUT = ROOT / "firmware/xiao_esp32s3_sense/models"
WANTED = ("face_detector.tflite", "face_landmarks_detector.tflite")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dequantize_fp16(model_bytes: bytes) -> bytes:
    """Rewrite every float16 constant + DEQUANTIZE(float16 -> float32) into a float32 constant.

    Uses the flatbuffer schema shipped with ai_edge_litert (object API), so no TensorFlow is
    needed.  Ops that read the dequantized tensor are re-pointed at the new float32 tensor
    and the DEQUANTIZE operators are dropped."""

    from ai_edge_litert import schema_py_generated as schema
    import flatbuffers

    model = schema.ModelT.InitFromPackedBuf(model_bytes, 0)
    deq_code_indices = {i for i, oc in enumerate(model.operatorCodes)
                        if (oc.builtinCode == schema.BuiltinOperator.DEQUANTIZE or oc.deprecatedBuiltinCode == schema.BuiltinOperator.DEQUANTIZE)}
    total = 0
    for graph in model.subgraphs:
        keep = []
        for op in graph.operators:
            if op.opcodeIndex in deq_code_indices:
                src, dst = int(op.inputs[0]), int(op.outputs[0])
                t_src, t_dst = graph.tensors[src], graph.tensors[dst]
                if t_src.type == schema.TensorType.FLOAT16 and t_dst.type == schema.TensorType.FLOAT32:
                    buf = model.buffers[t_src.buffer]
                    raw = np.frombuffer(bytes(buf.data), dtype=np.float16).astype(np.float32)
                    new_buf = schema.BufferT(); new_buf.data = list(raw.tobytes())
                    model.buffers.append(new_buf)
                    t_dst.buffer = len(model.buffers) - 1
                    t_src.buffer = 0  # the float16 constant becomes empty
                    total += raw.size
                    continue
            keep.append(op)
        graph.operators = keep
    builder = flatbuffers.Builder(1 << 24)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    out = bytes(builder.Output())
    print(f"  rewrote {total:,} float16 weights to float32")
    return out


def verify(original: bytes, rewritten: bytes, trials: int = 3) -> float:
    from ai_edge_litert.interpreter import Interpreter

    a = Interpreter(model_content=original); b = Interpreter(model_content=rewritten)
    a.allocate_tensors(); b.allocate_tensors()
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(trials):
        for it in (a, b):
            for d in it.get_input_details():
                it.set_tensor(d["index"], rng.uniform(0.0, 1.0, size=d["shape"]).astype(np.float32) if _ == 0 else it.get_tensor(d["index"]))
        x = {d["index"]: rng.uniform(0.0, 1.0, size=d["shape"]).astype(np.float32) for d in a.get_input_details()}
        for it in (a, b):
            for idx, v in x.items():
                it.set_tensor(idx, v)
            it.invoke()
        for da, db in zip(a.get_output_details(), b.get_output_details()):
            worst = max(worst, float(np.abs(a.get_tensor(da["index"]) - b.get_tensor(db["index"])).max()))
    return worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, default=TASK)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dequantize", action="store_true", help="also write *_f32.tflite with float16 weights expanded")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"task_sha256": sha256(args.task.read_bytes()), "models": {}}
    with zipfile.ZipFile(args.task) as bundle:
        names = bundle.namelist()
        for name in WANTED:
            member = next(n for n in names if n.endswith(name))
            data = bundle.read(member)
            (args.out / name).write_bytes(data)
            entry = {"bytes": len(data), "sha256": sha256(data)}
            print(f"{name}: {len(data):,} bytes")
            if args.dequantize:
                f32 = dequantize_fp16(data)
                f32_name = name.replace(".tflite", "_f32.tflite")
                (args.out / f32_name).write_bytes(f32)
                worst = verify(data, f32)
                print(f"  {f32_name}: {len(f32):,} bytes, max |diff| vs original {worst:.3e}")
                entry["f32"] = {"file": f32_name, "bytes": len(f32), "sha256": sha256(f32), "max_abs_diff": worst}
            manifest["models"][name] = entry
    (args.out / "tflite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
