#!/usr/bin/env python3
"""Export the promoted gaze-direct checkpoint to the firmware weight blob.

Writes ``firmware/xiao_esp32s3_sense/models/gazenet_weights_{f32,f16}.bin`` (a
self-describing little-endian blob, see ``firmware/components/dms_core/README.md``), the
generated ``firmware/components/dms_core/include/gazenet_layout.h`` (the fixed tensor
order the C forward pass indexes by) and a JSON manifest beside the blobs.

Blob layout (all little-endian, offsets in bytes from the start of the blob):
  header  : struct gazenet_blob_header (256 bytes, see the generated C header)
  table   : n_tensors x gazenet_tensor_entry (32 bytes each)
  data    : tensors in table order, each 16-byte aligned, in the blob dtype

Usage: gen_firmware_weights.py [--checkpoint PATH] [--out-dir DIR] [--header PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# the research repo stays in WSL; this repo lives on the Windows drive (C:\Users\lurpd\Documents\dev)
DEFAULT_CHECKPOINT = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/checkpoints/gaze_direct_promoted.pt")
DEFAULT_OUT_DIR = ROOT / "firmware/xiao_esp32s3_sense/models"
DEFAULT_HEADER = ROOT / "firmware/components/dms_core/include/gazenet_layout.h"

MAGIC = b"GZNT"
VERSION = 1
DTYPE_F32, DTYPE_F16 = 0, 1
HEADER_BYTES = 256
ENTRY_BYTES = 32
EXPECTED_PARAMETERS = 867_069

# The promoted architecture (gaze-direct configs/promoted.json, log section 38).
EXPECTED_CONFIG = {
    "arch": "twostream", "token_subset": "all478", "d_model": 64, "depth": 3, "heads": 4, "mlp_ratio": 4,
    "eye_d_model": 112, "eye_depth": 4, "eye_heads": 8, "local_channels": True, "eye_z_masked": True,
    "use_camera_context": True, "pose_head": True, "geometric_dim": 64, "subject_stats": True,
    "subject_stats_mode": "linear", "output_mode": "vector", "canonical_channels": False,
    "eye_confidence_channels": False, "subject_conditioning": False, "eye_gaze_head": False,
    "head_frame_gaze": False, "confidence_head": False, "ray_frame_output": False, "z_masked": False,
}

BLOCK_FIELDS = [
    ("NORM1_W", "norm1.weight"), ("NORM1_B", "norm1.bias"),
    ("QKV_W", "qkv.weight"), ("QKV_B", "qkv.bias"),
    ("PROJ_W", "projection.weight"), ("PROJ_B", "projection.bias"),
    ("NORM2_W", "norm2.weight"), ("NORM2_B", "norm2.bias"),
    ("MLP1_W", "mlp.0.weight"), ("MLP1_B", "mlp.0.bias"),
    ("MLP2_W", "mlp.2.weight"), ("MLP2_B", "mlp.2.bias"),
]


def block_shapes(width: int, mlp_ratio: int) -> list[tuple[int, ...]]:
    return [(width,), (width,), (3 * width, width), (3 * width,), (width, width), (width,), (width,), (width,),
            (mlp_ratio * width, width), (mlp_ratio * width,), (width, mlp_ratio * width), (width,)]


def tensor_order(cfg: dict) -> list[tuple[str, str, tuple[int, ...]]]:
    """``(enum name, state-dict key, shape)`` in blob order."""

    d, e = cfg["d_model"], cfg["eye_d_model"]
    n_eye, feat, ctx, geo = 98, 7, 3, cfg["geometric_dim"]
    order = [
        ("TOKEN_EMBEDDING", "token_embedding", (478, d)),
        ("CLS", "cls", (d,)),
        ("CONTEXT_EMBEDDING", "context_embedding", (d,)),
        ("INPUT_PROJ_W", "input_projection.weight", (d, feat)),
        ("INPUT_PROJ_B", "input_projection.bias", (d,)),
        ("CONTEXT_PROJ_W", "context_projection.weight", (d, ctx)),
        ("CONTEXT_PROJ_B", "context_projection.bias", (d,)),
    ]
    for i in range(cfg["depth"]):
        for (name, key), shape in zip(BLOCK_FIELDS, block_shapes(d, cfg["mlp_ratio"])):
            order.append((f"BLOCK{i}_{name}", f"blocks.{i}.{key}", shape))
    order += [
        ("NORM_W", "norm.weight", (d,)),
        ("NORM_B", "norm.bias", (d,)),
        ("EYE_EMBEDDING", "eye_embedding", (n_eye, e)),
        ("EYE_CLS", "eye_cls", (e,)),
        ("EYE_CONTEXT_EMBEDDING", "eye_context_embedding", (e,)),
        ("EYE_PROJ_W", "eye_projection.weight", (e, feat)),
        ("EYE_PROJ_B", "eye_projection.bias", (e,)),
        ("EYE_CONTEXT_PROJ_W", "eye_context_projection.weight", (e, ctx)),
        ("EYE_CONTEXT_PROJ_B", "eye_context_projection.bias", (e,)),
        ("FUSION_W", "fusion_projection.weight", (e, d)),
        ("FUSION_B", "fusion_projection.bias", (e,)),
    ]
    for i in range(cfg["eye_depth"]):
        for (name, key), shape in zip(BLOCK_FIELDS, block_shapes(e, cfg["mlp_ratio"])):
            order.append((f"EYE_BLOCK{i}_{name}", f"eye_blocks.{i}.{key}", shape))
    order += [
        ("EYE_NORM_W", "eye_norm.weight", (e,)),
        ("EYE_NORM_B", "eye_norm.bias", (e,)),
        ("GAZE_HEAD1_W", "gaze_head.0.weight", (d, e)),
        ("GAZE_HEAD1_B", "gaze_head.0.bias", (d,)),
        ("GAZE_HEAD2_W", "gaze_head.2.weight", (3, d)),
        ("GAZE_HEAD2_B", "gaze_head.2.bias", (3,)),
        ("GEO_NORM_W", "geometric_head.0.weight", (n_eye * feat,)),
        ("GEO_NORM_B", "geometric_head.0.bias", (n_eye * feat,)),
        ("GEO1_W", "geometric_head.1.weight", (geo, n_eye * feat)),
        ("GEO1_B", "geometric_head.1.bias", (geo,)),
        ("GEO2_W", "geometric_head.4.weight", (3, geo)),
        ("GEO2_B", "geometric_head.4.bias", (3,)),
        ("POSE1_W", "pose_head.0.weight", (d, d)),
        ("POSE1_B", "pose_head.0.bias", (d,)),
        ("POSE2_W", "pose_head.2.weight", (6, d)),
        ("POSE2_B", "pose_head.2.bias", (6,)),
        ("STATS_MEAN", "stats_mean", (4,)),
        ("STATS_SCALE", "stats_scale", (4,)),
        ("STATS_OFFSET_W", "stats_pitch_offset.weight", (1, 4)),
        ("STATS_OFFSET_B", "stats_pitch_offset.bias", (1,)),
    ]
    return order


def load_checkpoint(path: Path):
    import torch  # local import: the firmware tools otherwise need only numpy

    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"])
    for key, expected in EXPECTED_CONFIG.items():
        if cfg.get(key) != expected:
            raise SystemExit(f"checkpoint model_config[{key!r}] = {cfg.get(key)!r}, the C forward pass implements {expected!r}")
    if tuple(cfg["subject_stats_mask"]) != (0, 1, 0, 0) or tuple(cfg["eye_gate"]) != (0.45, 0.65):
        raise SystemExit("unexpected subject_stats_mask / eye_gate")
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in ck["model"].items()}
    return ck, cfg, sd


def build_blob(order, sd, cfg, dtype: int, checkpoint_sha: bytes) -> tuple[bytes, list[dict]]:
    n = len(order)
    table_offset = HEADER_BYTES
    data_offset = (table_offset + n * ENTRY_BYTES + 15) // 16 * 16
    entries, chunks, offset, manifest = [], [], 0, []
    item = 4 if dtype == DTYPE_F32 else 2
    for index, (name, key, shape) in enumerate(order):
        arr = sd[key].reshape(-1) if sd[key].shape == () else sd[key]
        squeezed = tuple(int(s) for s in arr.shape if s != 1) or (int(arr.size),)
        if tuple(int(s) for s in shape) != squeezed and not (arr.size == int(np.prod(shape))):
            raise SystemExit(f"{key}: shape {arr.shape} does not match the expected {shape}")
        flat = np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)
        raw = flat.tobytes() if dtype == DTYPE_F32 else flat.astype(np.float16).tobytes()
        entries.append(struct.pack("<8I", index, len(shape), *(list(shape) + [1] * (3 - len(shape))), flat.size, offset, 0))
        manifest.append({"index": index, "name": name, "key": key, "shape": list(shape), "count": int(flat.size), "offset": offset})
        chunks.append(raw)
        offset += len(raw)
        pad = (-offset) % 16
        chunks.append(b"\0" * pad)
        offset += pad
    total = data_offset + offset
    stats_mask_bits = sum(int(m) << i for i, m in enumerate(cfg["subject_stats_mask"]))
    icfg = [cfg["d_model"], cfg["depth"], cfg["heads"], cfg["mlp_ratio"], cfg["eye_d_model"], cfg["eye_depth"],
            cfg["eye_heads"], 478, 98, 7, 3, 4, stats_mask_bits, cfg["geometric_dim"], 0, 0]
    fcfg = [float(cfg["eye_gate"][0]), float(cfg["eye_gate"][1]), 6.0, 1e-5, 0.0, 0.0, 0.0, 0.0]
    header = MAGIC + struct.pack("<6I", VERSION, dtype, n, table_offset, data_offset, total)
    header += struct.pack("<16I", *icfg) + struct.pack("<8f", *fcfg) + checkpoint_sha + struct.pack("<I", EXPECTED_PARAMETERS)
    header += b"\0" * (HEADER_BYTES - len(header))
    assert len(header) == HEADER_BYTES
    body = header + b"".join(entries)
    body += b"\0" * (data_offset - len(body))
    blob = body + b"".join(chunks)
    assert len(blob) == total
    return blob, manifest


def write_header(path: Path, order, cfg) -> None:
    lines = [
        "/* GENERATED by tools/gen_firmware_weights.py from the promoted gaze-direct checkpoint; do not edit. */",
        "#ifndef GAZENET_LAYOUT_H",
        "#define GAZENET_LAYOUT_H",
        "",
        "#include <stdint.h>",
        "",
        "#define GAZENET_BLOB_MAGIC \"GZNT\"",
        f"#define GAZENET_BLOB_VERSION {VERSION}",
        f"#define GAZENET_BLOB_HEADER_BYTES {HEADER_BYTES}",
        f"#define GAZENET_BLOB_ENTRY_BYTES {ENTRY_BYTES}",
        f"#define GAZENET_DTYPE_F32 {DTYPE_F32}",
        f"#define GAZENET_DTYPE_F16 {DTYPE_F16}",
        f"#define GAZENET_PARAMETERS {EXPECTED_PARAMETERS}",
        "",
        f"#define GAZENET_D_MODEL {cfg['d_model']}",
        f"#define GAZENET_DEPTH {cfg['depth']}",
        f"#define GAZENET_HEADS {cfg['heads']}",
        f"#define GAZENET_MLP_RATIO {cfg['mlp_ratio']}",
        f"#define GAZENET_EYE_D_MODEL {cfg['eye_d_model']}",
        f"#define GAZENET_EYE_DEPTH {cfg['eye_depth']}",
        f"#define GAZENET_EYE_HEADS {cfg['eye_heads']}",
        f"#define GAZENET_GEOMETRIC_DIM {cfg['geometric_dim']}",
        "#define GAZENET_N_LANDMARKS 478",
        "#define GAZENET_N_EYE_TOKENS 98",
        "#define GAZENET_FEAT_DIM 7",
        "#define GAZENET_CONTEXT_DIM 3",
        "#define GAZENET_N_STATS 4",
        f"#define GAZENET_EYE_GATE_LOW {float(cfg['eye_gate'][0])}f",
        f"#define GAZENET_EYE_GATE_HIGH {float(cfg['eye_gate'][1])}f",
        "#define GAZENET_FEATURE_CLIP 6.0f",
        "#define GAZENET_LAYERNORM_EPS 1e-5f",
        f"#define GAZENET_STATS_MASK_BITS {sum(int(m) << i for i, m in enumerate(cfg['subject_stats_mask']))}",
        "",
        "/* A block's tensors occupy GAZENET_BLOCK_STRIDE consecutive indices in BLOCK_FIELDS order. */",
        f"#define GAZENET_BLOCK_STRIDE {len(BLOCK_FIELDS)}",
        "",
        "typedef struct {",
        "    char magic[4];",
        "    uint32_t version;",
        "    uint32_t dtype;",
        "    uint32_t n_tensors;",
        "    uint32_t table_offset;",
        "    uint32_t data_offset;",
        "    uint32_t total_bytes;",
        "    uint32_t icfg[16];  /* d_model, depth, heads, mlp_ratio, eye_d_model, eye_depth, eye_heads, 478, 98, 7, 3, 4, stats_mask_bits, geometric_dim */",
        "    float fcfg[8];      /* eye_gate_low, eye_gate_high, feature_clip, layernorm_eps */",
        "    uint8_t checkpoint_sha256[32];",
        "    uint32_t parameters;",
        f"    uint8_t reserved[{HEADER_BYTES - 4 - 6 * 4 - 16 * 4 - 8 * 4 - 32 - 4}];",
        "} gazenet_blob_header_t;",
        "",
        "typedef struct {",
        "    uint32_t index;",
        "    uint32_t ndim;",
        "    uint32_t shape[3];",
        "    uint32_t count;",
        "    uint32_t offset;    /* bytes from data_offset */",
        "    uint32_t reserved;",
        "} gazenet_tensor_entry_t;",
        "",
        "typedef enum {",
    ]
    for index, (name, _key, _shape) in enumerate(order):
        lines.append(f"    GZ_{name} = {index},")
    lines += [
        f"    GAZENET_N_TENSORS = {len(order)}",
        "} gazenet_tensor_id_t;",
        "",
        "#define GZ_BLOCK(i, field) ((gazenet_tensor_id_t)(GZ_BLOCK0_NORM1_W + (i) * GAZENET_BLOCK_STRIDE + (field)))",
        "#define GZ_EYE_BLOCK(i, field) ((gazenet_tensor_id_t)(GZ_EYE_BLOCK0_NORM1_W + (i) * GAZENET_BLOCK_STRIDE + (field)))",
        "enum { GZF_NORM1_W = 0, GZF_NORM1_B, GZF_QKV_W, GZF_QKV_B, GZF_PROJ_W, GZF_PROJ_B, GZF_NORM2_W, GZF_NORM2_B, GZF_MLP1_W, GZF_MLP1_B, GZF_MLP2_W, GZF_MLP2_B };",
        "",
        "#endif /* GAZENET_LAYOUT_H */",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--header", type=Path, default=DEFAULT_HEADER)
    args = parser.parse_args()
    ck, cfg, sd = load_checkpoint(args.checkpoint)
    order = tensor_order(cfg)
    missing = [key for _, key, _ in order if key not in sd]
    extra = [key for key in sd if key not in {k for _, k, _ in order}]
    if missing or extra:
        raise SystemExit(f"state dict mismatch: missing {missing}, unexpected {extra}")
    parameters = sum(int(np.prod(shape)) for name, _, shape in order if not name.startswith("STATS_MEAN") and not name.startswith("STATS_SCALE"))
    if parameters != EXPECTED_PARAMETERS:
        raise SystemExit(f"parameter count {parameters} != {EXPECTED_PARAMETERS}")
    checkpoint_sha = hashlib.sha256(args.checkpoint.read_bytes()).digest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.header.parent.mkdir(parents=True, exist_ok=True)
    write_header(args.header, order, cfg)
    outputs = {}
    for dtype, suffix in ((DTYPE_F32, "f32"), (DTYPE_F16, "f16")):
        blob, manifest = build_blob(order, sd, cfg, dtype, checkpoint_sha)
        path = args.out_dir / f"gazenet_weights_{suffix}.bin"
        path.write_bytes(blob)
        outputs[suffix] = {"path": str(path.relative_to(ROOT)), "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
        print(f"wrote {path} ({len(blob):,} bytes)")
    manifest_doc = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha.hex(),
        "parameters": parameters,
        "model_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "blobs": outputs,
        "tensors": [{"index": i, "name": n, "key": k, "shape": list(s)} for i, (n, k, s) in enumerate(order)],
    }
    (args.out_dir / "gazenet_weights.manifest.json").write_text(json.dumps(manifest_doc, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.header} ({len(order)} tensors, {parameters:,} parameters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
