"""Every LBW tune drive (the T4 replay streams, build_engine/streams/lbw_tune.npz) and the synthetic alert drive through the
host build of the XIAO app (firmware/host/xiao_sim), checked against dms on the same engine calls (tests/xiao_sim_harness.py).

  .venv/bin/python tools/xiao_sim_replay.py [--builds xiao_sim xiao_sim_fast] [--out build_review/T8b/xiao_sim_replay.json]

xiao_sim is the engine in its parity arithmetic (exact comparison of every output field and event); xiao_sim_fast is the
device arithmetic of the ESP-IDF build (every output field exact except the event times and values, which are compared by
id, tier, audible and detail). Prints one line per drive with a difference and the totals."""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms import streams as S  # noqa: E402
from tests import xiao_sim_harness as H  # noqa: E402


def one(drive, binary):
    sim = H.XSim(binary)
    try:
        sim.run(drive)
    finally:
        sim.close()
    calls = H.parse_trace(sim.lines)
    outs = H.run_dms(calls, drive.frames)
    exact = binary == "xiao_sim"
    diffs = H.compare_calls(calls, outs, exact=exact)
    ee, ge = H.expected_events(calls, outs), H.got_events(sim)
    ev_ok = ee == ge if exact else [e[:3] for e in ee] == [e[:3] for e in ge]
    stops = []
    ea, ga = H.expected_alerts(calls, outs, stops), H.got_alerts(sim)
    bad = H.status_mismatches(sim, calls, outs, drive)
    inputs_bad = H.input_mismatches(calls, drive)   # engine times, speed, phone_live, hello against the stream and the phone
    names = collections.Counter(n for n, f in sim.rx_frames)
    r = dict(frames=len(drive.frames), calls=len(calls), call_diffs=len(diffs), dropped=sum(c.dropped for c in calls), events=len(ge),
             events_ok=int(ev_ok), alerts=len(ga), alerts_ok=int(ea == ga), stops_ok=int(H.got_stops(sim) == stops), status=names["STATUS"],
             status_bad=len(bad), inputs_bad=len(inputs_bad), fallbacks=names["ALERT_FALLBACK"], triplog_events=sum(1 for x in sim.trip if x.startswith("JL ")),
             drive_s=(drive.end_us - drive.items[0][0]) / 1e6)
    return r, ge, diffs[:2], bad[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", default=["xiao_sim", "xiao_sim_fast"])
    ap.add_argument("--out", default=str(ROOT / "build_review" / "T8b" / "xiao_sim_replay.json"))
    a = ap.parse_args()
    H.build()
    d = S.load(S.STREAMS / "lbw_tune.npz")
    sl = S.stream_slices(d)
    res = {}
    for binary in a.builds:
        t0 = time.time()
        tot = collections.Counter()
        ids = collections.Counter()
        drives = [(f"lbw{sid}", H.lbw_drive(d, sl, sid)) for sid in sorted(sl)] + [("synthetic", H.synth_drive())]
        for name, drive in drives:
            r, ge, diffs, bad = one(drive, binary)
            for k, v in r.items():
                tot[k] += v
            tot["drives"] += 1
            ids.update(e[0] for e in ge)
            if r["call_diffs"] or not (r["events_ok"] and r["alerts_ok"] and r["stops_ok"]) or r["status_bad"] or r["inputs_bad"] or r["fallbacks"]:
                print(binary, name, r, diffs, bad, flush=True)
        tot["wall_s"] = round(time.time() - t0, 1)
        res[binary] = dict(tot) | {"event_ids": dict(sorted(ids.items()))}
        print(binary, res[binary], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
