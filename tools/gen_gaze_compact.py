#!/usr/bin/env python3
"""Export a compact gaze-direct checkpoint (arch "twostream", any widths / depths, face stream on
"eye98" or "all478") to the firmware's GZC1 weight blob (firmware/components/dms_core/include/gazec.h).

    python tools/gen_gaze_compact.py CHECKPOINT.pt [--out firmware/xiao_esp32s3_sense/models/gazec_weights.bin]

The blob is float32 (the network is small: weights are used in place from the models partition
or a PSRAM copy).  A JSON manifest is written next to it.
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
DEFAULT_OUT = ROOT / "firmware/xiao_esp32s3_sense/models/gazec_weights.bin"
HEADER_BYTES = 128

BLOCK_KEYS = ["norm1.weight", "norm1.bias", "qkv.weight", "qkv.bias", "projection.weight", "projection.bias",
              "norm2.weight", "norm2.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias"]
REQUIRED = {"arch": "twostream", "local_channels": True, "eye_z_masked": True, "use_camera_context": True, "pose_head": True,
            "subject_stats": True, "subject_stats_mode": "linear", "output_mode": "vector", "canonical_channels": False,
            "eye_confidence_channels": False, "subject_conditioning": False, "eye_gaze_head": False, "head_frame_gaze": False,
            "confidence_head": False, "ray_frame_output": False, "z_masked": False}


def tensor_keys(cfg: dict) -> list[str]:
    keys = ["token_embedding", "cls", "context_embedding", "input_projection.weight", "input_projection.bias",
            "context_projection.weight", "context_projection.bias"]
    for i in range(cfg["depth"]):
        keys += [f"blocks.{i}.{k}" for k in BLOCK_KEYS]
    keys += ["norm.weight", "norm.bias", "eye_embedding", "eye_cls", "eye_context_embedding", "eye_projection.weight",
             "eye_projection.bias", "eye_context_projection.weight", "eye_context_projection.bias",
             "fusion_projection.weight", "fusion_projection.bias"]
    for i in range(cfg["eye_depth"]):
        keys += [f"eye_blocks.{i}.{k}" for k in BLOCK_KEYS]
    keys += ["eye_norm.weight", "eye_norm.bias", "gaze_head.0.weight", "gaze_head.0.bias", "gaze_head.2.weight", "gaze_head.2.bias",
             "geometric_head.0.weight", "geometric_head.0.bias", "geometric_head.1.weight", "geometric_head.1.bias",
             "geometric_head.4.weight", "geometric_head.4.bias", "pose_head.0.weight", "pose_head.0.bias",
             "pose_head.2.weight", "pose_head.2.bias", "stats_mean", "stats_scale", "stats_pitch_offset.weight",
             "stats_pitch_offset.bias"]
    return keys


def build(checkpoint: Path) -> tuple[bytes, dict]:
    import torch

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"])
    for k, v in REQUIRED.items():
        if cfg.get(k, v) != v:
            raise SystemExit(f"model_config[{k!r}] = {cfg.get(k)!r}; the C network implements {v!r}")
    if cfg.get("token_subset") not in ("eye98", "all478"):
        raise SystemExit(f"token_subset {cfg.get('token_subset')!r}")
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in ck["model"].items()}
    keys = tensor_keys(cfg)
    n_face = 98 if cfg["token_subset"] == "eye98" else 478
    table, chunks, offset, manifest = [], [], 0, []
    for k in keys:
        a = np.ascontiguousarray(sd[k].reshape(-1), dtype=np.float32)
        table.append(struct.pack("<2I", offset, a.size))
        manifest.append({"key": k, "shape": list(sd[k].shape), "count": int(a.size), "offset": offset})
        raw = a.tobytes()
        chunks.append(raw + b"\0" * ((-len(raw)) % 16))
        offset += len(chunks[-1])
    table_offset = HEADER_BYTES
    data_offset = (table_offset + 8 * len(keys) + 15) // 16 * 16
    total = data_offset + offset
    mask = sum(int(m) << i for i, m in enumerate(cfg["subject_stats_mask"]))
    params = int(sum(sd[k].size for k in keys if k not in ("stats_mean", "stats_scale")))
    icfg = [cfg["d_model"], cfg["depth"], cfg["heads"], cfg.get("mlp_ratio", 4), cfg["eye_d_model"], cfg["eye_depth"], cfg["eye_heads"],
            cfg["geometric_dim"], n_face, mask, params, 0, 0, 0, 0, 0]
    gate = cfg.get("eye_gate", (0.0, 0.0))
    fcfg = [float(gate[0]), float(gate[1]), 6.0, 1e-5]
    header = b"GZC1" + struct.pack("<5I", 1, len(keys), table_offset, data_offset, total) + struct.pack("<16i", *icfg) + struct.pack("<4f", *fcfg)
    header += b"\0" * (HEADER_BYTES - len(header))
    blob = header + b"".join(table)
    blob += b"\0" * (data_offset - len(blob))
    blob += b"".join(chunks)
    assert len(blob) == total
    info = {"checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "blob_sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob), "parameters": params,
            "model_config": cfg, "face_tokens": n_face, "tensors": manifest}
    return blob, info


def parity_fixture(checkpoint: Path, research: Path, frames: Path) -> dict:
    """PyTorch outputs of the checkpoint on real LBW landmark sets (tests/test_gazec_parity.py)."""
    import torch

    sys.path.insert(0, str(research))
    sys.path.insert(0, str(ROOT))
    from gaze_direct.model import DirectGazeNet  # noqa: PLC0415

    from dms.gaze_inputs import camera_context, landmark_validity, row_statistics, weak3d_cloud  # noqa: PLC0415

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = DirectGazeNet(ck["model_config"])
    model.load_state_dict(ck["model"])
    model.eval()
    with np.load(frames) as z:
        lm = z["landmarks"].astype(np.float64)
    cloud = np.stack([weak3d_cloud(l, 800, 800) for l in lm]).astype(np.float32)
    stats = np.stack([row_statistics(c) for c in cloud])
    ctx = np.concatenate([np.stack([camera_context(l, 800, 800, 1.1614) for l in lm]), stats], axis=1).astype(np.float32)
    val = np.stack([landmark_validity(l) for l in lm]).astype(np.float32)
    with torch.no_grad():
        out = model(torch.from_numpy(cloud), torch.from_numpy(ctx), torch.from_numpy(val))
    return {"cloud": cloud, "context": ctx, "validity": val, "gaze": out["gaze"].numpy().astype(np.float64),
            "rotation": out["rotation"].numpy().astype(np.float64)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--parity-frames", type=Path, default=ROOT / "tests/data/lbw_frames_200.npz",
                    help="LBW landmark sets for the parity fixture written next to the blob (needs the research repo)")
    ap.add_argument("--research", type=Path, default=Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct"))
    args = ap.parse_args()
    blob, info = build(args.checkpoint)
    args.out.write_bytes(blob)
    args.out.with_suffix(".manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{args.out}: {len(blob)} bytes, {info['parameters']} parameters")
    if args.parity_frames and args.parity_frames.is_file() and args.research.is_dir():
        fx = parity_fixture(args.checkpoint, args.research, args.parity_frames)
        np.savez_compressed(args.out.with_suffix(".parity.npz"), **fx)
        print(f"parity fixture: {len(fx['gaze'])} frames -> {args.out.with_suffix('.parity.npz')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
