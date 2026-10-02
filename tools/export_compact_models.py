#!/usr/bin/env python3
"""Install trained compact models into the firmware's model directory (the inputs of
tools/build_models_partition.py):

    face_landmarks_compact.tflite / .norm   <- tools/student_train.py run directory
    eye_landmarks_compact.tflite / .norm    <- tools/student_train_eye.py run directory
    gazec_weights.bin (+ manifest, parity)  <- tools/gen_gaze_compact.py on a gaze-direct checkpoint

A ``.norm`` file is the model output's de-normalization: float32 mean[n] then std[n] (little-endian),
read by main/tflm_models.cc.

    python tools/export_compact_models.py --face runs/lm_a --eye runs/eye_b --gaze gaze/gh_s475.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "firmware/xiao_esp32s3_sense/models"


def write_norm(run: Path, dst: Path) -> int:
    import torch

    n = torch.load(run / "norm.pt", map_location="cpu", weights_only=True)
    mean = n["mean"].numpy().astype("<f4")
    std = n["std"].numpy().astype("<f4")
    dst.write_bytes(mean.tobytes() + std.tobytes())
    return len(mean)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--face", type=Path, required=True)
    ap.add_argument("--eye", type=Path, required=True)
    ap.add_argument("--gaze", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=MODELS)
    args = ap.parse_args()
    out = args.out
    manifest = {}
    for run, stem in ((args.face, "face_landmarks_compact"), (args.eye, "eye_landmarks_compact")):
        shutil.copyfile(run / f"{stem}.tflite", out / f"{stem}.tflite")
        n = write_norm(run, out / f"{stem}.norm")
        summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").is_file() else {}
        manifest[stem] = {"run": str(run), "outputs_normalized": n, "sha256": hashlib.sha256((out / f"{stem}.tflite").read_bytes()).hexdigest(),
                          "summary": summary}
        print(f"{stem}: {(out / f'{stem}.tflite').stat().st_size:,} B, {n} normalized outputs")
    subprocess.run([sys.executable, str(ROOT / "tools/gen_gaze_compact.py"), str(args.gaze), "--out", str(out / "gazec_weights.bin")], check=True)
    manifest["gazec_weights"] = {"checkpoint": str(args.gaze)}
    (out / "compact_models_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
