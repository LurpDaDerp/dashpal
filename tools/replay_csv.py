#!/usr/bin/env python3
"""Replay a feature log (the ESP32's features.csv, the app's log, or a synthetic stream) through
dms-core on the PC (spec "Validation plan" stage 1) and print the events and the trip summary.

    python tools/dms_device.py pull                          # the dashcam's trips -> dms_download/
    python tools/replay_csv.py dms_download/dms/trip_0007    # a trip folder: all its features.csv segments
    python tools/replay_csv.py features.csv --config my_config.json --audible-only
    python tools/replay_csv.py features.csv features.csv.1 --events-out events.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.config import DmsConfig  # noqa: E402
from dms.replay import read_csv, replay  # noqa: E402


def segment_number(path: Path) -> int:
    """features.csv -> 0, features.csv.3 -> 3 (the dashcam's log segments, oldest first)."""
    suffix = path.name[len("features.csv"):].lstrip(".")
    return int(suffix) if suffix.isdigit() else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, nargs="+", help="features.csv segments, or trip folders holding them")
    ap.add_argument("--config", type=Path, help="a config.json (the same file the ESP32 reads)")
    ap.add_argument("--audible-only", action="store_true")
    ap.add_argument("--events-out", type=Path)
    args = ap.parse_args()
    cfg = DmsConfig()
    if args.config:
        data = json.loads(args.config.read_text(encoding="utf-8"))
        data.pop("device", None)
        aliases = {"driver_side": "vehicle.driver_side", "sensitivity": "vehicle.sensitivity",
                   "tz_offset_min": "vehicle.tz_offset_min", "units": "vehicle.units",
                   "camera_mirrored": "vehicle.camera_mirrored", "shadow_mode": "alerts.shadow_mode"}
        cfg.update({aliases.get(k, k): v for k, v in data.items()})
        cfg.validate()
    inputs = []
    for path in args.csv:
        segments = sorted(path.glob("features.csv*"), key=segment_number) if path.is_dir() else [path]
        if not segments:
            raise SystemExit(f"{path}: no features.csv in this folder")
        for seg in segments:
            inputs += read_csv(seg)
    inputs.sort(key=lambda x: x.t)   # the segments of a trip are consecutive; sorting also merges any order given
    core, outs = replay(inputs, cfg)
    sink = open(args.events_out, "w", encoding="utf-8") if args.events_out else None
    for o in outs:
        for e in o.events:
            if args.audible_only and not e.audible:
                continue
            line = json.dumps(e.to_dict())
            print(line)
            if sink:
                sink.write(line + "\n")
    if sink:
        sink.close()
    print(json.dumps({"frames": len(inputs), "summary": core.trip_summary()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
