#!/usr/bin/env python3
"""Build the calibration crops for the MCU model quantizer: the 128x128 letterboxed detector
inputs and the 256x256 mesh crops (uint8, exactly as the MCU produces them) of N Look Both
Ways frames spread over all drivers.  Thin entry point over
``tools/mcu_pipeline_validate.py crops``.

    python tools/calibration_set.py --frames 320 --seed 1 --out artifacts/calib_crops.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcu_pipeline_validate import cmd_crops  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=320)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--border", nargs="+", default=["zero"])
    parser.add_argument("--tracking-fraction", type=float, default=0.0)
    parser.add_argument("--out", type=str, default="artifacts/calib_crops.npz")
    cmd_crops(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
