#!/usr/bin/env python3
"""Staged-scenario battery (spec "Validation plan" stage 4, synthetic): the spec's scripted
behaviours - infotainment glances of 2, 3.5 and 4.5 s, lap glances, mirror and shoulder checks,
blinks and long eye closures, a yawn, talking - each inserted into calibrated highway driving,
replayed at several frame rates.  A behaviour passes when the expected alert fires (or, for
normal behaviour, when nothing audible fires).  The low rates show what the ESP32 can detect at
the frame rate it reaches (its serial output prints the measured period).

    python tools/scenario_battery.py                 # -> artifacts/scenario_battery.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from scenarios import Driver, events, run  # noqa: E402

FPS = (30.0, 15.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.2)

# (name, builder, expected event or None for "no audible alert", must be audible)
SCENARIOS = [
    ("normal driving 10 min (blinks, scanning)", lambda d: d.road(600), None),
    ("mirror check 1.5 s x 20", lambda d: [(d.glance(-45, 0, 1.5), d.road(10)) for _ in range(20)], None),
    ("instrument cluster 2 s x 10", lambda d: [(d.glance(0, -18, 2.0), d.road(10)) for _ in range(10)], None),
    ("infotainment glance 2.0 s", lambda d: (d.glance(30, -25, 2.0), d.road(10)), None),
    ("infotainment glance 3.5 s", lambda d: (d.glance(30, -25, 3.5), d.road(10)), "LONG_GLANCE"),
    ("infotainment glance 4.5 s", lambda d: (d.glance(30, -25, 4.5), d.road(10)), "LONG_GLANCE"),
    ("lap / phone glance 3.0 s", lambda d: (d.glance(0, -40, 3.0, head_share=0.6), d.road(10)), "LONG_GLANCE"),
    ("texting: 5 lap glances of 1.5 s within 30 s", lambda d: [(d.glance(0, -40, 1.5, head_share=0.6), d.road(4)) for _ in range(5)], "PHONE_PATTERN"),
    ("passenger look 5 s", lambda d: (d.glance(55, -5, 5.0, head_share=0.7), d.road(10)), "LONG_GLANCE"),
    ("long stare at the centre stack 8 s (no return)", lambda d: (d.glance(30, -25, 8.0), d.road(10)), "UNRESPONSIVE"),
    ("eye closure 0.4 s x 20 (slow blinks)", lambda d: [(d.closure(0.4), d.road(5)) for _ in range(20)], None),
    ("microsleep 1.5 s", lambda d: (d.closure(1.5), d.road(10)), "MICROSLEEP"),
    ("sleep 4 s", lambda d: (d.closure(4.0), d.road(10)), "SLEEP"),
    ("eyes closed 20 s", lambda d: (d.closure(20.0), d.road(10)), "UNRESPONSIVE"),
    ("yawn 3 s", lambda d: (d.yawn(high_s=3.0, ramp_s=1.2), d.road(10)), "YAWN"),
    ("talking 20 s", lambda d: (d.talk(20.0), d.road(10)), None),
    ("looking down at the phone with lowered lids 5 s", lambda d: (d.look_down(5.0, 0.2), d.road(10)), "LONG_GLANCE"),
]


def run_one(builder, fps: float, seed: int):
    d = Driver(fps=fps, seed=seed)
    d.road(80)
    t0 = d.t
    builder(d)
    core, outs = run(d.frames)
    evs = [e for e in events(outs) if e.t >= t0]
    return evs


def main() -> int:
    table = []
    for name, builder, expected in SCENARIOS:
        row = {"scenario": name, "expected": expected or "no audible alert", "fps": {}}
        for fps in FPS:
            evs = run_one(builder, fps, seed=7)
            audible = sorted({e.type.value for e in evs if e.audible})
            if expected is None:
                ok = not audible
            else:
                ok = any(e.type.value == expected for e in evs)
            row["fps"][str(fps)] = {"pass": ok, "audible": audible}
        table.append(row)
    out = ROOT / "artifacts" / "scenario_battery.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    header = "scenario".ljust(52) + "".join(f"{f:>7g}" for f in FPS)
    print(header)
    for row in table:
        print(row["scenario"][:51].ljust(52) + "".join(f"{'ok' if row['fps'][str(f)]['pass'] else 'MISS':>7}" for f in FPS))
    for f in FPS:
        n = sum(1 for r in table if r["fps"][str(f)]["pass"])
        print(f"{f:>6g} fps: {n}/{len(table)} pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
