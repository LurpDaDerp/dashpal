#!/usr/bin/env python3
"""No-face alert evaluation: false alerts on attentive drivers, and the coverage of real look-aways.

Replays the repository's datasets through two engines side by side - a baseline (the ``dms`` package of
a git revision, ``--baseline``, default the commit before the no-face false-alert rules) and the
working tree - and writes ``artifacts/noface_eval.json``:

* **LBW** (Look Both Ways, 75 attentive real drives, 5 Hz, ``dms/replay.py`` input cache): every
  FACE_LOST is a false alert.  Engine at a known 60 km/h with a live phone.  FACE_LOST counts
  (audible / silent), no-face sound seconds and the histogram of LOST runs.
* **100-Driver** (Cam3, 22 staged behaviours, ``tools/d100_lookdown_eval.py`` cache, 7.5 fps), each clip
  after a prefix of the same driver's C1 (drive safe) frames, at a known 60 km/h with a live phone,
  then 2 s of C1 frames, run twice:
  - ``calibrated``: a 75-s prefix (the engine ready);
  - ``uncalibrated``: a 10-s prefix, which arms the no-face rule but leaves the engine uncalibrated
    (clips where the engine is ready at the clip's start are dropped and counted).
  For the benign classes (every class but C6, C7, C9, C10, C12 and C20): the clips with an audible
  FACE_LOST and the no-face sound seconds, in all and for the attentive ones (every benign class but C2
  asleep and C22 turned to the passenger, whose eyes are off the road: a face turned away or with closed
  eyes holds the absence by design).  For the look-away classes (C6, C7 texting, C9 / C10 looking
  left / right, C12 looking down, C20 reaching behind): the clips with any audible alert (FACE_LOST,
  LONG_GLANCE, VATS or UNRESPONSIVE) and the median time from the clip's start to the first; the
  glance warnings (an audible LONG_GLANCE or VATS) followed by D4 (UNRESPONSIVE no_return) and those
  followed by an audible FACE_LOST without a D4 (the no-face hand-over).
* **HIL** (``artifacts/hil/*_device/frames.csv``: the board's own detector and engine on LBW sessions):
  LOST frames and the face-presence histogram (engine-independent).

Dataset caveats: the 100-Driver clips are short (median about 5-6 s), so long absences are censored;
MediaPipe float landmarks on crops are not the board's detector; 100-Driver night is near-infrared and no
dataset carries the whole-frame luma (``scene_luma`` is NaN), so the too-dark / too-bright rule is never
exercised here (it is pinned by synthetic parity streams).

    python tools/noface_eval.py                       # baseline vs the working tree -> artifacts/noface_eval.json
    python tools/noface_eval.py --set quality.face_lost_s=6   # a sweep of the working tree's engine
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASELINE_REV = "657dbbd"       # the last commit before the no-face false-alert rules
D100_CACHE = Path("/mnt/c/Users/lurpd/Documents/dev/dms-student-work/dms_logic/d100_inputs.npz")
D100_FPS = 7.5
D100_FOCAL = 1.1614
LOOK_AWAY = (6, 7, 9, 10, 12, 20)
EYES_OFF_BENIGN = (2, 22)      # benign classes whose driver is not watching the road: C2 asleep, C22 turned to the passenger
PREFIXES = {"calibrated": 75.0, "uncalibrated": 10.0}
OUT = ROOT / "artifacts" / "noface_eval.json"


# ------------------------------------------------------------------ worker (runs inside one engine's tree)
def _engine(root: Path):
    sys.path.insert(0, str(root))
    import dms
    if Path(dms.__file__).resolve().parent != (root / "dms").resolve():
        raise SystemExit(f"imported {dms.__file__}, not the engine under {root}")
    from dms.alerts import EventType
    from dms.config import DmsConfig
    from dms.engine import DmsCore
    from dms.features import FIELDS, from_row
    return EventType, DmsConfig, DmsCore, FIELDS, from_row


def _cfg(DmsConfig, focal: float, sets: list[str]):
    cfg = DmsConfig()
    cfg.front_end.focal_scale = focal
    for kv in sets:
        k, v = kv.split("=")
        cfg.set(k, float(v))
    return cfg.validate()


def _runs(flags: list[bool], ts: np.ndarray) -> list[float]:
    out, start = [], None
    for k, f in enumerate(flags):
        if f and start is None:
            start = k
        if not f and start is not None:
            out.append(float(ts[k] - ts[start]))
            start = None
    if start is not None:
        out.append(float(ts[-1] - ts[start]))
    return out


def eval_lbw(root: Path, cache: Path, sets: list[str]) -> dict:
    EventType, DmsConfig, DmsCore, FIELDS, from_row = _engine(root)
    z = np.load(cache, allow_pickle=False)
    rows, sids = z["rows"], z["session_ids"].astype(str)
    cfg = _cfg(DmsConfig, 1.1614, sets)
    tot: Counter = Counter()
    lost_runs: list[float] = []
    sessions_alerted = []
    for s in sorted(np.unique(sids)):
        core = DmsCore(copy.deepcopy(cfg))
        ts, lost, nf = [], [], []
        alerted = False
        for r in rows[np.flatnonzero(sids == s)]:
            x = from_row(r)
            x.speed_kmh, x.phone_live = 60.0, 1.0
            o = core.step(x)
            ts.append(o.t)
            lost.append(o.quality == "LOST")
            nf.append(o.sound_name == "no_face")
            for e in o.events:
                if e.type == EventType.FACE_LOST:
                    tot["face_lost_audible" if e.audible else "face_lost_silent"] += 1
                    alerted = alerted or bool(e.audible)
                elif e.type == EventType.UNRESPONSIVE and e.audible:
                    tot[f"unresponsive_{e.detail}"] += 1
        t = np.asarray(ts)
        if len(t) > 1:
            tot["no_face_sound_s"] += float(np.diff(t)[np.asarray(nf[:-1])].sum())
        tot["frames"] += len(ts)
        tot["lost_frames"] += int(sum(lost))
        lost_runs += _runs(lost, t)
        if alerted:
            sessions_alerted.append(str(s))
    lr = np.asarray(lost_runs)
    return {"sessions": int(len(np.unique(sids))), "frames": tot["frames"], "lost_frames": tot["lost_frames"],
            "face_lost_audible": tot["face_lost_audible"], "face_lost_silent": tot["face_lost_silent"],
            "no_face_sound_s": round(tot["no_face_sound_s"], 1),
            "unresponsive_audible": {k[len("unresponsive_"):]: v for k, v in sorted(tot.items()) if k.startswith("unresponsive_")},
            "lost_run_hist": {f">={th}s": int((lr >= th).sum()) for th in (0.4, 1, 2, 3, 4, 5, 6, 10)},
            "sessions_with_audible_face_lost": sessions_alerted}


def _d100_load(FIELDS, cache: Path):
    z = np.load(cache, allow_pickle=False)
    fields = [str(f) for f in z["fields"]]
    rows = z["rows"]
    idx = [fields.index(f) if f in fields else -1 for f in FIELDS]
    full = np.stack([rows[:, i] if i >= 0 else np.full(len(rows), np.nan) for i in idx], axis=1)
    return full, z["label"], z["person"], z["mod"], z["clip"], z["frame_no"]


def eval_d100(root: Path, cache: Path, sets: list[str]) -> dict:
    EventType, DmsConfig, DmsCore, FIELDS, from_row = _engine(root)
    rows, lab, per, mod, clip, fno = _d100_load(FIELDS, cache)
    cfg = _cfg(DmsConfig, D100_FOCAL, sets)
    dt = 1.0 / D100_FPS
    fi = FIELDS.index("face")
    order = np.lexsort((fno, clip))
    clips: dict[str, list[int]] = defaultdict(list)
    for i in order:
        clips[str(clip[i])].append(int(i))
    by_driver: dict[tuple[int, int], list[str]] = defaultdict(list)
    for c, idx in clips.items():
        by_driver[(int(per[idx[0]]), int(mod[idx[0]]))].append(c)
    glance = {EventType.LONG_GLANCE, EventType.VATS}
    any_alert = {EventType.FACE_LOST, EventType.LONG_GLANCE, EventType.VATS, EventType.UNRESPONSIVE}

    def frame(i: int, t: float):
        x = from_row(rows[i])
        x.t, x.speed_kmh, x.phone_live = t, 60.0, 1.0
        return x

    out = {}
    for mode, prefix_s in PREFIXES.items():
        benign = {"clips": 0, "face_lost_clips": 0, "no_face_sound_s": 0.0, "face_lost_by_class": Counter()}
        look: dict[int, dict] = defaultdict(lambda: {"clips": 0, "alerted": 0, "first_s": [], "face_lost": 0})
        d4 = Counter()
        dropped_ready = 0
        for key, cnames in sorted(by_driver.items()):
            base = [i for c in cnames if int(lab[clips[c][0]]) == 1 for i in clips[c] if rows[i, fi] > 0.5]
            if len(base) < 20:
                continue
            core = DmsCore(copy.deepcopy(cfg))
            t, k = 0.0, 0
            while t < prefix_s:
                core.step(frame(base[k % len(base)], t))
                t += dt
                k += 1
            ready0 = core.last_output.ready if core.last_output is not None else False
            for c in cnames:
                cls = int(lab[clips[c][0]])
                if mode == "uncalibrated" and ready0:
                    dropped_ready += 1
                    continue
                eng = copy.deepcopy(core)
                tt = t
                seq = clips[c] + [base[j % len(base)] for j in range(int(2.0 * D100_FPS))]
                first = None
                fl = nf = 0
                pending_glance = False
                for n, i in enumerate(seq):
                    o = eng.step(frame(i, tt))
                    in_clip = n < len(clips[c])
                    nf += int(o.sound_name == "no_face")
                    for e in o.events:
                        if not e.audible:
                            continue
                        if e.type == EventType.FACE_LOST:
                            fl += 1
                            if pending_glance:
                                d4["glance_then_handover"] += 1
                                pending_glance = False
                        if e.type in glance:
                            d4["glance_warnings"] += 1
                            pending_glance = True
                        if e.type == EventType.UNRESPONSIVE and e.detail == "no_return" and pending_glance:
                            d4["glance_then_d4"] += 1
                            pending_glance = False
                        if e.type in any_alert and first is None and in_clip:
                            first = tt - t
                    tt += dt
                if cls in LOOK_AWAY:
                    r = look[cls]
                    r["clips"] += 1
                    r["face_lost"] += int(fl > 0)
                    if first is not None:
                        r["alerted"] += 1
                        r["first_s"].append(first)
                else:
                    benign["clips"] += 1
                    benign["face_lost_clips"] += int(fl > 0)
                    if fl > 0:
                        benign["face_lost_by_class"][f"C{cls}"] += 1
                    benign["no_face_sound_s"] += nf * dt
        table = {}
        tot = {"clips": 0, "alerted": 0}
        for cls in sorted(look):
            r = look[cls]
            table[f"C{cls}"] = {"clips": r["clips"], "alerted": r["alerted"], "face_lost_clips": r["face_lost"],
                                "median_first_s": round(statistics.median(r["first_s"]), 2) if r["first_s"] else None}
            tot["clips"] += r["clips"]
            tot["alerted"] += r["alerted"]
        benign["no_face_sound_s"] = round(benign["no_face_sound_s"], 1)
        benign["face_lost_by_class"] = dict(sorted(benign["face_lost_by_class"].items(), key=lambda kv: int(kv[0][1:])))
        out[mode] = {"prefix_s": prefix_s, "benign": benign, "look_away": table, "look_away_total": tot,
                     "d4": dict(sorted(d4.items())), "clips_dropped_ready": dropped_ready}
    return out


def eval_hil() -> dict:
    out = {}
    for p in sorted((ROOT / "artifacts" / "hil").glob("*_device/frames.csv")):
        import csv
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f))
        pres = [float(r["pres"]) for r in rows if r.get("pres") not in (None, "")]
        hist = Counter()
        for v in pres:
            hist["<0.3" if v < 0.3 else "0.3-0.5" if v < 0.5 else ">=0.5"] += 1
        out[p.parent.name] = {"frames": len(rows), "lost_frames": sum(1 for r in rows if r.get("q") == "LOST"),
                              "presence": dict(sorted(hist.items()))}
    return out


def worker(args) -> int:
    root = Path(args.root)
    res = {"lbw": eval_lbw(root, Path(args.lbw_cache), args.set)}
    if Path(args.d100_cache).is_file():
        res["d100"] = eval_d100(root, Path(args.d100_cache), args.set)
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


# ------------------------------------------------------------------ driver
def _baseline_tree(rev: str, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    blob = subprocess.run(["git", "-C", str(ROOT), "archive", rev, "dms"], check=True, capture_output=True).stdout
    tar = dst / "dms.tar"
    tar.write_bytes(blob)
    subprocess.run(["tar", "-xf", str(tar), "-C", str(dst)], check=True)
    return dst


def _lbw_cache() -> Path:
    sys.path.insert(0, str(ROOT))
    from dms.replay import lbw_input_cache
    lbw_input_cache()                                   # builds the working tree's cache if it is missing
    import hashlib

    from dms import face_geometry, features
    from dms.replay import LBW_DENSE, LBW_FIXTURE, DATA
    h = hashlib.sha256()
    for part in (LBW_DENSE, LBW_FIXTURE, Path(features.__file__), Path(face_geometry.__file__)):
        h.update(str(part).encode())
        h.update(str(Path(part).stat().st_size).encode())
        if part.suffix == ".py":
            h.update(Path(part).read_bytes())
    return DATA / f"lbw_inputs_{h.hexdigest()[:10]}.npz"


def attentive_face_lost(benign: dict) -> int:
    """Benign clips with an audible FACE_LOST, less those of the classes whose driver is not watching the road."""

    by = benign["face_lost_by_class"]
    return benign["face_lost_clips"] - sum(by.get(f"C{c}", 0) for c in EYES_OFF_BENIGN)


def gate(res: dict) -> list[str]:
    """The gate: LBW gives no audible FACE_LOST; in both 100-Driver runs no look-away class has fewer clips with an
    audible alert than with the baseline engine, and the attentive benign clips with an audible FACE_LOST are not more
    than with the baseline engine.  (All benign clips are reported side by side; tests/test_noface_eval.py also holds
    them at or below the stored value.)"""

    bad = []
    new, base = res["new"], res["baseline"]
    if new["lbw"]["face_lost_audible"] != 0:
        bad.append(f"LBW audible FACE_LOST {new['lbw']['face_lost_audible']}")
    if "d100" in new and "d100" in base:
        for mode in PREFIXES:
            n, b = new["d100"][mode], base["d100"][mode]
            for cls, row in b["look_away"].items():
                if n["look_away"][cls]["alerted"] < row["alerted"]:
                    bad.append(f"{mode} {cls}: look-away clips alerted {n['look_away'][cls]['alerted']} < {row['alerted']}")
            na, ba = attentive_face_lost(n["benign"]), attentive_face_lost(b["benign"])
            if na > ba:
                bad.append(f"{mode}: attentive benign clips with an audible FACE_LOST {na} > {ba}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default=BASELINE_REV, help="git revision of the baseline engine")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value for the working tree's engine")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--root", help=argparse.SUPPRESS)
    ap.add_argument("--lbw-cache", help=argparse.SUPPRESS)
    ap.add_argument("--d100-cache", default=str(D100_CACHE), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)
    cache = _lbw_cache()
    res = {"baseline_rev": args.baseline, "sets": args.set, "hil": eval_hil()}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base_root = _baseline_tree(args.baseline, tmp / "base")
        procs = {}
        for name, root, sets in (("baseline", base_root, []), ("new", ROOT, args.set)):
            out = tmp / f"{name}.json"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--root", str(root), "--lbw-cache", str(cache),
                   "--d100-cache", args.d100_cache, "--out", str(out)] + (["--set", *sets] if sets else [])
            procs[name] = (subprocess.Popen(cmd, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}), out)
        for name, (p, out) in procs.items():
            if p.wait() != 0:
                raise SystemExit(f"{name} worker failed")
            res[name] = json.loads(out.read_text())
    res["gate_failures"] = gate(res)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("baseline_rev", "gate_failures")}, indent=1))
    for name in ("baseline", "new"):
        r = res[name]
        print(name, "LBW audible FACE_LOST", r["lbw"]["face_lost_audible"], "no-face s", r["lbw"]["no_face_sound_s"])
        for mode in r.get("d100", {}):
            m = r["d100"][mode]
            print(f"  {mode}: benign FACE_LOST clips {m['benign']['face_lost_clips']}/{m['benign']['clips']}"
                  f" ({m['benign']['no_face_sound_s']} s), attentive {attentive_face_lost(m['benign'])}; look-away alerted {m['look_away_total']['alerted']}/"
                  f"{m['look_away_total']['clips']}; d4 {m['d4']}")
    return 1 if res["gate_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
