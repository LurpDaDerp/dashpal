#!/usr/bin/env python3
"""Replay a feature log (the ESP32's features.csv, the app's log, or a synthetic stream) through
dms-core on the PC (spec "Validation plan" stage 1) and print the events and the trip summary.

    python tools/replay_csv.py /media/sd/dms/trip_0007/features.csv
    python tools/replay_csv.py features.csv --config my_config.json --audible-only
    python tools/replay_csv.py features.csv --events-out events.jsonl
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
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
    inputs = read_csv(args.csv)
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
