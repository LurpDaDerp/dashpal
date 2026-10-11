#!/usr/bin/env python3
"""Staged-scenario battery (spec "Validation plan" stage 4, synthetic): the spec's scripted
behaviours - infotainment glances of 2, 4 and 4.5 s, lap glances, mirror and shoulder checks,
blinks and long eye closures, a yawn, talking - plus the realistic look-down cases (the lids follow
the eyes; the gaze network reads vertical gaze at a gain of 0.3), nodding off, drowsy blinking,
prolonged off-road gaze, a camera bump and glare, each inserted into calibrated highway driving and
replayed at several frame rates.  A behaviour passes when the expected alert fires - audibly, unless it
is a log-only (tier 0) event such as YAWN - (or, for normal behaviour, when nothing audible fires).
The firmware runs at 15-17 fps and must stay correct at 8-20.

    python tools/scenario_battery.py [--out artifacts/scenario_battery.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import parity_streams as ps  # noqa: E402
from scenarios import Driver, events, run  # noqa: E402

from dms.alerts import Tier, tier_of  # noqa: E402

FPS = (30.0, 20.0, 15.0, 10.0, 8.0, 5.0, 2.0, 1.0, 0.5, 0.2)
REAL = {"pitch_gain": 0.3}       # a gaze network that under-reads vertical gaze (LBW / 100-Driver)


def _drowsy(d: Driver) -> None:
    t_end = d.t + 300.0                  # 5 min of 0.6-s closures every 2.4 s (PERCLOS ~0.25)
    while d.t < t_end:
        t0 = d.t
        d.road(1.8)
        d.closure(0.6, openness=0.05)
        if d.t == t0:                    # a frame period longer than the pattern: one frame per period
            d.road(1.0 / d.fps)


def _glare(d: Driver) -> None:
    n0 = len(d.frames)
    d.road(120)
    rng = random.Random(5)
    for x in d.frames[n0:]:
        if x.face and rng.random() < 0.1:
            x.ear_r *= 0.3
            if rng.random() < 0.5:
                x.ear_l *= 0.3


def _bump(d: Driver) -> None:
    k = d.cfg.front_end.focal_scale * math.pi / 180.0
    ps._recentre(d, 0.4 * 10.0)          # the camera turns 10 deg; the gaze read follows 40 % of it
    d.box = (d.box[0] + k * 10.0, d.box[1])
    d.road(60)


# (name, builder, expected event (None: no audible alert; a tuple: any of them), Driver kwargs)
SCENARIOS = [
    ("normal driving 10 min (blinks, scanning)", lambda d: d.road(600), None, {}),
    ("mirror check 1.5 s x 20", lambda d: [(d.glance(-45, 0, 1.5), d.road(10)) for _ in range(20)], None, {}),
    ("instrument cluster 2 s x 10", lambda d: [(d.glance(0, -18, 2.0), d.road(10)) for _ in range(10)], None, {}),
    ("infotainment glance 2.0 s", lambda d: (d.glance(30, -25, 2.0), d.road(10)), None, {}),
    ("infotainment glance 4.0 s", lambda d: (d.glance(30, -25, 4.0), d.road(10)), "LONG_GLANCE", {}),
    ("infotainment glance 4.5 s", lambda d: (d.glance(30, -25, 4.5), d.road(10)), "LONG_GLANCE", {}),
    ("lap / phone glance 3.0 s", lambda d: (d.glance(0, -40, 3.0, head_share=0.6), d.road(10)), "LONG_GLANCE", {}),
    ("texting: 5 lap glances of 1.5 s within 30 s", lambda d: [(d.glance(0, -40, 1.5, head_share=0.6), d.road(4)) for _ in range(5)], "PHONE_PATTERN", {}),
    ("passenger look 6 s", lambda d: (d.glance(55, -5, 6.0, head_share=0.7), d.road(10)), "LONG_GLANCE", {}),
    ("long stare at the centre stack 10 s (no return)", lambda d: (d.glance(30, -25, 10.0), d.road(10)), "UNRESPONSIVE", {}),
    ("4-s looks with 1.5-s returns x 3 (no real return)", lambda d: [(d.glance(30, -25, 4.0), d.road(1.5)) for _ in range(3)], "UNRESPONSIVE", {}),
    ("prolonged off-road 20 s (side window)", lambda d: (d.glance(-50, 0, 20.0, head_share=0.8), d.road(10)), "UNRESPONSIVE", {}),
    ("eye closure 0.4 s x 20 (slow blinks)", lambda d: [(d.closure(0.4), d.road(5)) for _ in range(20)], None, {}),
    ("microsleep 1.5 s", lambda d: (d.closure(1.5), d.road(10)), "MICROSLEEP", {}),
    ("sleep 4 s", lambda d: (d.closure(4.0), d.road(10)), "SLEEP", {}),
    ("eyes closed 20 s", lambda d: (d.closure(20.0), d.road(10)), "UNRESPONSIVE", {}),
    ("head nod with closed eyes", lambda d: (d.nod(depth=22.0, openness=0.02), d.road(10)), "MICROSLEEP", {}),
    ("nodding off: eyes close, then the head drops", lambda d: (ps._nod_off(d), d.road(10)), "MICROSLEEP", {}),
    ("drowsy blinking 5 min (PERCLOS ~0.25)", _drowsy, ("FATIGUE_DROWSY", "FATIGUE_SEVERE"), {}),   # (FATIGUE_EARLY is silent)
    ("yawn 3 s", lambda d: (d.yawn(high_s=3.0, ramp_s=1.2), d.road(10)), "YAWN", {}),
    ("talking 20 s", lambda d: (d.talk(20.0), d.road(10)), None, {}),
    ("looking down at the phone with lowered lids 5 s", lambda d: (d.look_down(5.0, 0.2), d.road(10)), "LONG_GLANCE", {}),
    ("eyes-only phone glance 2 s, lids follow the eyes", lambda d: (d.gaze_down(2.0, -30, -3), d.road(10)), None, REAL),
    ("eyes-only texting 5 s, lids follow the eyes", lambda d: (d.gaze_down(5.0, -35, -4), d.road(10)), "LONG_GLANCE", REAL),
    ("head-down phone 5 s, lids follow the eyes", lambda d: (d.gaze_down(5.0, -40, -25), d.road(10)), "LONG_GLANCE", REAL),
    ("texting 5 x 1.5 s, lids follow the eyes", lambda d: [(d.gaze_down(1.5, -35, -6), d.road(4)) for _ in range(5)], "PHONE_PATTERN", REAL),
    ("speedometer checks 1.5 s x 10, lids follow the eyes", lambda d: [(d.gaze_down(1.5, -18, -5), d.road(8)) for _ in range(10)], None, REAL),
    ("deep cluster checks 2 s x 5, lids follow the eyes", lambda d: [(d.gaze_down(2.0, -24, -3), d.road(8)) for _ in range(5)], None, REAL),
    ("camera bumped 10 deg mid-drive", _bump, None, {}),
    ("glasses glare: 10 % of frames read the eyes shut", _glare, None, {}),
]


def hold_gaze(frames, every_n: int) -> None:
    """The firmware's gaze cadence (device.gaze_every_n) on engine inputs, in place: the gaze network runs on
    every Nth frame (counted from the first, faces or not: main.cpp, tools/hil_twin.py), and a face frame in
    between reuses the last gaze with its age (dms_frontend.c: has_gaze / t_gaze outlive a lost face)."""

    if every_n <= 1:
        return
    last = None                      # (yaw, pitch, t) of the last gaze the network produced
    for i, x in enumerate(frames):
        if not x.face:
            continue
        if i % every_n == 0 and math.isfinite(x.gaze_yaw) and math.isfinite(x.gaze_pitch):
            last = (x.gaze_yaw, x.gaze_pitch, x.t - x.gaze_age)
        elif i % every_n != 0:
            if last is None:
                x.gaze_yaw = x.gaze_pitch = math.nan
                x.gaze_age = 0.0
            else:
                x.gaze_yaw, x.gaze_pitch, x.gaze_age = last[0], last[1], x.t - last[2]


def run_one(builder, fps: float, seed: int, kw: dict, gaze_every_n: int = 1):
    d = Driver(fps=fps, seed=seed, **kw)
    d.road(80)
    t0 = d.t
    builder(d)
    hold_gaze(d.frames, gaze_every_n)
    core, outs = run(d.frames)
    return [e for e in events(outs) if e.t >= t0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "scenario_battery.json")
    ap.add_argument("--gaze-every-n", type=int, default=1,
                    help="the gaze network on every Nth frame, the last gaze reused in between (the firmware's device.gaze_every_n)")
    args = ap.parse_args()
    table = []
    for name, builder, expected, kw in SCENARIOS:
        want = expected if isinstance(expected, tuple) else ((expected,) if expected else ())
        row = {"scenario": name, "expected": " / ".join(want) or "no audible alert", "fps": {}}
        for fps in FPS:
            evs = run_one(builder, fps, 7, kw, args.gaze_every_n)
            audible = sorted({e.type.value for e in evs if e.audible})
            ok = not audible if not want else any(e.type.value in want and (e.audible or tier_of(e.type) == Tier.LOG) for e in evs)
            row["fps"][str(fps)] = {"pass": ok, "audible": audible}
        table.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print("scenario".ljust(52) + "".join(f"{f:>6g}" for f in FPS))
    for row in table:
        print(row["scenario"][:51].ljust(52) + "".join(f"{'ok' if row['fps'][str(f)]['pass'] else 'MISS':>6}" for f in FPS))
    for f in FPS:
        n = sum(1 for r in table if r["fps"][str(f)]["pass"])
        print(f"{f:>6g} fps: {n}/{len(table)} pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
