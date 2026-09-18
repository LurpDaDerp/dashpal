#!/usr/bin/env python3
"""Vendor the deployment stack into the Windows demo repository.

Copies ``dms/`` (the package only: no tests, no caches) and ``models/`` (the ONNX gaze bundle,
the MediaPipe task file and the mirror permutation) into the demo repo and writes
``VENDORED.md`` with the deployment-stack commit the copy was taken from.  The demo never
imports from this repository directly (it is Windows-native and self-contained); re-run this
tool after every change to ``dms/`` or to the model bundle.

    python tools/sync_demo.py                      # -> /mnt/c/Users/lurpd/Documents/dev/gaze-demo
    python tools/sync_demo.py --demo /path/to/demo
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEMO = Path("/mnt/c/Users/lurpd/Documents/dev/gaze-demo")
MODEL_FILES = ("gaze_direct.onnx", "gaze_direct.meta.json", "gaze_direct.parity.npz",
               "face_landmarker.task", "face_landmarks_detector.tflite", "mediapipe_mirror_permutation_478.npy")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_head(repo: Path) -> str:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "dms", "models"], capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + (" (dms/models modified in the working tree)" if dirty else "")
    except Exception:  # pragma: no cover
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=DEFAULT_DEMO)
    args = parser.parse_args()
    demo = args.demo
    if not demo.is_dir():
        raise SystemExit(f"demo repo not found: {demo}")
    dst_pkg = demo / "dms"
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    dst_pkg.mkdir()
    copied = []
    for src in sorted((ROOT / "dms").glob("*.py")):
        shutil.copy2(src, dst_pkg / src.name)
        copied.append(f"dms/{src.name}")
    dst_models = demo / "models"
    dst_models.mkdir(exist_ok=True)
    digests = {}
    for name in MODEL_FILES:
        src = ROOT / "models" / name
        if not src.is_file():
            raise SystemExit(f"missing model file: {src}")
        shutil.copy2(src, dst_models / name)
        digests[name] = sha256(src)
    lines = [
        "# Vendored deployment stack",
        "",
        f"Copied by `deployment-stack/tools/sync_demo.py` on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"from deployment-stack commit `{git_head(ROOT)}`.",
        "",
        "Do not edit `dms/` or `models/` here; change the deployment stack and re-run the tool.",
        "",
        "## Package files",
        "",
        *[f"- `{c}`" for c in copied],
        "",
        "## Model bundle (sha256)",
        "",
        *[f"- `models/{k}`: `{v}`" for k, v in digests.items()],
        "",
    ]
    (demo / "VENDORED.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"vendored {len(copied)} package files and {len(digests)} model files into {demo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
