"""Frame-by-frame parity of the C engine (firmware/components/dms_engine/) with the Python reference dms on the recorded tune
streams of tools/engine_replay.py (build_engine/streams/; make them with tools/engine_streams.py).

Both engines get the same float32-rounded FRAME (the link's precision) and the same context. Every output field is compared on
every frame (tests/dms_engine_c.py compare_out): integers, flags, states and the events exactly (type, tier, audible, detail,
BLE record; times within 1e-9 s, values within 1e-6), timers and PERCLOS within 1e-9, deviations within 1e-6 deg. Clips are
replayed from a copy of each engine after the stream's prefix, as the replay does.

Runs:
  product   the product configuration, speed unknown (as tools/engine_replay.py)
  speed     the product configuration with a synthetic phone context (speed steps through the 10 / 15 / 20 / 50 km/h edges,
            phone gone, mute) so the speed gates, the no-face moving rule (the aim watch) and the stand-down clock are exercised
  reference reference_mode() (the gaze-deploy settings), where the reference outputs also exist

  .venv/bin/python tools/engine_c_parity.py                 # every stream, the three runs; build_engine/replay/c_parity.json
  .venv/bin/python tools/engine_c_parity.py --variant plain        # the device arithmetic (plain products)
  .venv/bin/python tools/engine_c_parity.py --variant fast         # float32 centre loops
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from dms import config as C  # noqa: E402
from dms import streams as S  # noqa: E402
from dms.engine import Engine  # noqa: E402
from dms.frame import Context  # noqa: E402

_G = {}


def speed_ctx(t):
    """Synthetic phone context, a 240 s cycle."""
    u = t % 240.0
    if u < 20:
        return Context()
    if u < 50:
        return Context(speed_kmh=8.0, phone_live=1.0)
    if u < 80:
        return Context(speed_kmh=17.0, phone_live=1.0)
    if u < 120:
        return Context(speed_kmh=35.0 + (int(u) % 3), phone_live=1.0)
    if u < 170:
        return Context(speed_kmh=60.0 + (int(u) % 2), phone_live=1.0)
    if u < 190:
        return Context(speed_kmh=14.0, phone_live=1.0)
    if u < 210:
        return Context(phone_live=0.0)
    return Context(speed_kmh=52.0, phone_live=1.0, muted=True)


def run_cfg(run):
    return C.reference_mode() if run == "reference" else C.load()


def compare_stream(d, sl, cfg, startup_s, run, variant, max_report=3):
    from dms_engine_c import CEngine, compare_out, f32_frame
    c = copy.deepcopy(cfg)
    if startup_s is not None:
        c["runtime"]["startup_s"] = min(c["runtime"]["startup_s"], startup_s)
        c["calibration"]["startup_s"] = min(c["calibration"]["startup_s"], startup_s)
    py, ce = Engine(c), CEngine(c, variant=variant)
    res = dict(frames=0, mismatched_frames=0, first=[], stats={}, events=0, overflows=0, field_counts={}, ev_py=[], ev_c=[])

    def run_range(pe, cc, a, b):
        for i in range(a, b):
            k, fr = S.frame_at(d, i)
            t = float(d["t"][i])
            ctx = speed_ctx(t) if run == "speed" else Context()
            if k < 0:
                o1, o2 = pe.no_data(t, ctx), cc.no_data(t, ctx)
            else:
                fr = f32_frame(fr)
                o1, o2 = pe.step(fr, ctx), cc.step(fr, ctx)
            res["frames"] += 1
            res["events"] += len(o1.events)
            res["ev_py"] += [(e.type, e.detail, e.tier, bool(e.audible), float(e.t)) for e in o1.events]
            res["ev_c"] += [(e.type, e.detail, e.tier, bool(e.audible), float(e.t)) for e in o2.events]
            bad = compare_out(o1, o2, res["stats"], py_engine=pe)
            if bad:
                res["mismatched_frames"] += 1
                for b_ in bad:
                    f = b_.split(":")[0]
                    res["field_counts"][f] = res["field_counts"].get(f, 0) + 1
                if len(res["first"]) < max_report:
                    res["first"].append(dict(frame=i, t=t, bad=bad[:6]))

    a, b = sl[0]
    run_range(py, ce, a, b)
    for seg in sorted(k for k in sl if k != 0):
        p2, c2 = copy.deepcopy(py), ce.copy()
        a, b = sl[seg]
        run_range(p2, c2, a, b)
        res["overflows"] = max(res["overflows"], c2.overflows)
    res["overflows"] = max(res["overflows"], ce.overflows)
    return res


def job(args):
    sid, run = args
    d, sls, units, variant = _G["d"], _G["sls"], _G["units"], _G["variant"]
    su = units[sid]["startup_s"] if sid in units else None
    return sid, run, compare_stream(d, sls[sid], run_cfg(run), su, run, variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="product,speed,reference")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--variant", default="np", choices=("np", "plain", "fast"),
                    help="np: numpy's product order (parity host); plain: the device arithmetic; fast: float32 centre loops")
    ap.add_argument("--name", default=None)
    ap.add_argument("--subset", action="store_true", help="every 4th LBW drive, the first 6 units per 100-Driver file")
    a = ap.parse_args()
    from dms_engine_c import lib
    lib(a.variant)          # build and load once, before the workers fork (they inherit the loaded library)
    runs = a.runs.split(",")
    t0 = time.time()
    tot = {r: dict(streams=0, frames=0, mismatched_frames=0, mismatched_streams=0, events=0, overflows=0, stats={}, field_counts={}, firsts=[])
           for r in runs}
    for p in sorted(S.STREAMS.glob("*.npz")):
        d = S.load(p)
        sls = S.stream_slices(d)
        ids = sorted(sls)
        if a.subset:
            ids = ids[::4] if p.name.startswith("lbw") else ids[:6]
        _G.update(d=d, sls=sls, units={u[0]: u[2] for u in d["meta"].get("units", [])}, variant=a.variant)
        work = [(sid, r) for r in runs for sid in ids]
        if a.workers > 1:
            with mp.get_context("fork").Pool(a.workers) as pool:
                rr = pool.map(job, work, chunksize=1)
        else:
            rr = [job(w) for w in work]
        for sid, r, res in rr:
            T = tot[r]
            T["streams"] += 1
            T["frames"] += res["frames"]
            T["events"] += res["events"]
            T["mismatched_frames"] += res["mismatched_frames"]
            T["overflows"] = max(T["overflows"], res["overflows"])
            for k, v in res["stats"].items():
                T["stats"][k] = max(T["stats"].get(k, 0.0), v)
            for k, v in res["field_counts"].items():
                T["field_counts"][k] = T["field_counts"].get(k, 0) + v
            if res["mismatched_frames"]:
                T["mismatched_streams"] += 1
                if len(T["firsts"]) < 10:
                    T["firsts"].append(dict(file=p.name, stream=sid, first=res["first"]))
        print(f"{p.name}: " + "; ".join(f"{r} frames {tot[r]['frames']} mismatched frames {tot[r]['mismatched_frames']}" for r in runs), flush=True)
        _G.clear()
    out = dict(runs=tot, variant=a.variant, seconds=time.time() - t0, subset=a.subset)
    name = a.name or f"c_parity_{a.variant}"
    dst = ROOT / "build_engine" / "replay" / f"{name}.json"
    dst.write_text(json.dumps(out, indent=1, default=str))
    for r in runs:
        T = tot[r]
        print(f"{r}: {T['streams']} streams, {T['frames']} frames, {T['events']} events, mismatched frames {T['mismatched_frames']} "
              f"in {T['mismatched_streams']} streams, overflows {T['overflows']}, max diffs {T['stats']}")
        if T["firsts"]:
            print("  first:", json.dumps(T["firsts"][:2], default=str)[:1500])
    return 0 if all(tot[r]["mismatched_frames"] == 0 for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
