#!/usr/bin/env python3
"""Join an on-device per-operator profile (the firmware's "bench" JSON lines) with the
operator shapes of the .tflite file: cycles per MAC / per output element for every op.

    python tools/op_profile_table.py bench.jsonl --net mesh --model firmware/xiao_esp32s3_sense/models/face_landmarks_detector_int8.tflite
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from quantize_tflite import builtin_code, load_model  # noqa: E402
from ai_edge_litert import schema_py_generated as schema  # noqa: E402

NAMES = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith("_")}


def op_table(path: Path) -> list[dict]:
    model = load_model(path)
    g = model.subgraphs[0]
    rows = []
    for i, op in enumerate(g.operators):
        code = builtin_code(model.operatorCodes[op.opcodeIndex])
        name = NAMES.get(code, str(code))
        ins = [g.tensors[t] for t in op.inputs if t >= 0]
        outs = [g.tensors[t] for t in op.outputs]
        oshape = list(outs[0].shape)
        ishape = list(ins[0].shape)
        elems = int(np.prod(oshape))
        macs = 0
        if name == "CONV_2D":
            w = list(ins[1].shape)          # O, kh, kw, I
            macs = elems * w[1] * w[2] * w[3]
        elif name == "DEPTHWISE_CONV_2D":
            w = list(ins[1].shape)          # 1, kh, kw, C
            macs = elems * w[1] * w[2]
        rows.append({"op": i, "name": name, "in": ishape, "out": oshape, "elems": elems, "macs": macs,
                     "kernel": list(ins[1].shape) if name in ("CONV_2D", "DEPTHWISE_CONV_2D") else None})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("--net", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()
    prof = [json.loads(l) for l in args.bench.read_text().splitlines() if l.startswith('{"prof"')]
    prof = [p for p in prof if p["prof"] == args.net]
    rows = op_table(args.model)
    if len(prof) != len(rows):
        print(f"warning: {len(prof)} profiled ops vs {len(rows)} in the model")
    for p, r in zip(prof, rows):
        assert p["name"] == r["name"], (p, r)
        r["cyc"] = p["cyc"]
    total = sum(r["cyc"] for r in rows)
    print(f"{args.net}: {total / 240e3:.1f} ms, {sum(r['macs'] for r in rows) / 1e6:.1f} M MACs")
    # per type
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        a = agg[r["name"]]
        a[0] += r["cyc"]; a[1] += r["macs"]; a[2] += r["elems"]; a[3] += 1
    for name, (c, m, e, n) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        per = f"{c / m:.2f} cyc/MAC" if m else f"{c / e:.1f} cyc/elem"
        print(f"  {name:18s} {n:3d} ops {c / 240e3:8.1f} ms  {per}")
    # per resolution bucket
    print("by output resolution (H x W):")
    res = defaultdict(lambda: [0, 0])
    for r in rows:
        if len(r["out"]) == 4:
            k = f"{r['out'][1]}x{r['out'][2]}"
            res[k][0] += r["cyc"]; res[k][1] += r["macs"]
    for k, (c, m) in sorted(res.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:9s} {c / 240e3:8.1f} ms  {m / 1e6:7.2f} M MACs")
    print(f"top {args.top} ops:")
    for r in sorted(rows, key=lambda r: -r["cyc"])[: args.top]:
        per = f"{r['cyc'] / r['macs']:.2f} c/MAC" if r["macs"] else f"{r['cyc'] / max(r['elems'], 1):.1f} c/el"
        print(f"  #{r['op']:3d} {r['name']:18s} in {str(r['in']):18s} out {str(r['out']):18s} k {str(r['kernel']):16s} "
              f"{r['cyc'] / 240e3:7.1f} ms  {per}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
