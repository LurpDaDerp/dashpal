#!/usr/bin/env python3
"""100-Driver (Cam3, dashboard camera) replay of the drowsiness rules on real faces: sleep, yawns, the covered-yawn
(hand-over-mouth) proxy, and what fires on the mouth-busy classes.

The same replay as tools/d100_lookdown_eval.py (its feature cache, the per-driver calibration prefix from the
driver's C1 drive-safe frames, every clip from a copy of the calibrated engine, 2 s of the driver's own road frames
after it), at an assumed 7.5 fps (the clips are every 4th frame of 30-fps video).  Per class it counts the clips with

* a closure alert (MICROSLEEP / SLEEP / UNRESPONSIVE eyes_closed), any audible alert;
* a YAWN (full, value 1) and a covered YAWN (detail "covered", value 0.5), HEAD_NOD;

and per C2 (sleep) clip without a closure alert, why:

* ``too_short``: the clip is shorter than the 1-s microsleep rule;
* ``no_face``: the face was tracked in under half the frames;
* ``closed_look_down``: the engine read the eyes closed for >= 1 s, but with look-down evidence in that closure, where
  F1 counts only from drowsiness.look_down_min_s (1.5 s), and the closure (or the clip) ended before that;
* ``closed_shallow``: the engine read the eyes closed for >= 1 s without look-down evidence, but under half of the
  closure's frames were >= 80 % closed (drowsiness.deep_share, the squint guard);
* ``not_read_closed``: long enough, face tracked, but the engine never read the eyes closed for 1 s: either the staged
  "sleep" clip holds no 1-s closure or the perception missed it (check the frames).

What it cannot do: the clips are seconds long (median ~5.6 s), so the fatigue score (10-min baseline, 5- and 15-min
windows) never runs; the fatigue weights and ramps need minutes-long drowsy-driving video (UTA-RLDD, NTHU-DDD or
DMD), replayed with tools/hil_replay.py (docs/FATIGUE_VERIFICATION.md).

Two runs by default (``--perception both``): landmarks only (closed_p_r/l absent), and the eye model head filling
closed_p_r/l (the board's pipeline; the probabilities ``d100_closedp.npz`` cached next to the feature cache by
tools/d100_lookdown_eval.py --eye-model are reused).  ``--classes all`` replays every class.

    python tools/d100_fatigue_eval.py [--fps 7.5] [--perception landmarks|eye|both] [--classes 1 2 3 4 5 15 16 17 | all]
                                      # -> artifacts/d100_fatigue_eval.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from d100_lookdown_eval import CACHE, EYE_MODEL, FOCAL, eye_probs, load  # noqa: E402

from dms.alerts import EventType  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.engine import DmsCore  # noqa: E402
from dms.features import FIELDS, from_row  # noqa: E402

NAMES = {1: "C1 drive safe", 2: "C2 sleep", 3: "C3 yawn", 4: "C4 talk left", 5: "C5 talk right", 15: "C15 smoke mouth",
         16: "C16 eat left", 17: "C17 eat right"}
DEFAULT_CLASSES = [1, 2, 3, 4, 5, 15, 16, 17]


def is_closure(e) -> bool:
    return e.type in (EventType.MICROSLEEP, EventType.SLEEP) or (e.type == EventType.UNRESPONSIVE and e.detail == "eyes_closed")


def run(cfg: DmsConfig, fps: float, cache: Path, classes: set[int] | None, probs: np.ndarray | None = None,
        prefix_s: float = 75.0) -> dict:
    rows, lab, per, mod, clip, fno = load(cache)
    if probs is not None:
        rows = rows.copy()
        rows[:, FIELDS.index("closed_p_r")] = probs[:, 0]
        rows[:, FIELDS.index("closed_p_l")] = probs[:, 1]
    face_i = FIELDS.index("face")
    order = np.lexsort((fno, clip))
    clips: dict[str, list[int]] = defaultdict(list)
    for i in order:
        clips[str(clip[i])].append(int(i))
    by_driver: dict[tuple[int, int], list[str]] = defaultdict(list)
    for c, idx in clips.items():
        by_driver[(int(per[idx[0]]), int(mod[idx[0]]))].append(c)
    dt = 1.0 / fps
    need = int(np.ceil(cfg.drowsiness.microsleep_s * fps))      # frames in a 1-s closure
    res: dict[int, dict] = defaultdict(lambda: defaultdict(int))
    per_clip = []
    n_drivers = 0
    for key, cnames in sorted(by_driver.items()):
        base = [i for c in cnames if int(lab[clips[c][0]]) == 1 for i in clips[c] if rows[i, face_i] > 0.5]
        if len(base) < 20:
            continue
        todo = [c for c in cnames if classes is None or int(lab[clips[c][0]]) in classes]
        if not todo:
            continue
        n_drivers += 1
        core = DmsCore(cfg)
        t, k = 0.0, 0
        while t < prefix_s:
            x = from_row(rows[base[k % len(base)]])
            x.t = t
            core.step(x)
            t += dt
            k += 1
        for c in todo:
            cls = int(lab[clips[c][0]])
            eng = copy.deepcopy(core)
            tt = t
            evs = []
            frames = faces = run_closed = longest_closed = 0
            run_ld = longest_ld = False
            for i in clips[c]:
                x = from_row(rows[i])
                x.t = tt
                o = eng.step(x)
                tt += dt
                frames += 1
                faces += int(rows[i, face_i] > 0.5)
                run_ld = (run_ld or bool(o.look_down)) if o.eyes_closed else False
                run_closed = run_closed + 1 if o.eyes_closed else 0
                if run_closed > longest_closed:
                    longest_closed, longest_ld = run_closed, run_ld
                evs += o.events
            for j in range(int(2.0 * fps)):   # a little road after the clip so a running closure can end
                x = from_row(rows[base[j % len(base)]])
                x.t = tt
                o = eng.step(x)
                tt += dt
                evs += o.events
            closure = [e for e in evs if is_closure(e)]
            yawn = [e for e in evs if e.type == EventType.YAWN and e.detail != "covered"]
            covered = [e for e in evs if e.type == EventType.YAWN and e.detail == "covered"]
            audible = sorted({e.type.value for e in evs if e.audible})
            r = res[cls]
            r["clips"] += 1
            r["closure"] += int(bool(closure))
            r["microsleep"] += int(any(e.type == EventType.MICROSLEEP for e in evs))
            r["sleep"] += int(any(e.type == EventType.SLEEP for e in evs))
            r["yawn"] += int(bool(yawn))
            r["covered_yawn"] += int(bool(covered))
            r["head_nod"] += int(any(e.type == EventType.HEAD_NOD for e in evs))
            r["audible_any"] += int(bool(audible))
            item = {"clip": c, "class": cls, "frames": frames, "seconds": round(frames * dt, 2), "face_frames": faces,
                    "longest_closed_s": round(longest_closed * dt, 2), "look_down_in_it": longest_ld, "closure_alert": bool(closure), "yawn": len(yawn),
                    "covered_yawn": len(covered), "audible": audible}
            if cls == 2 and not closure:
                item["why"] = ("too_short" if frames < need else "no_face" if faces < 0.5 * frames
                               else ("closed_look_down" if longest_ld else "closed_shallow") if longest_closed >= need
                               else "not_read_closed")
                r["miss_" + item["why"]] += 1
            per_clip.append(item)
    table = {}
    for cls in sorted(res):
        r = res[cls]
        n = r["clips"]
        row = {"clips": n}
        for k in ("closure", "microsleep", "sleep", "yawn", "covered_yawn", "head_nod", "audible_any"):
            row[k + "_share"] = round(r[k] / n, 4)
        for k in sorted(r):
            if k.startswith("miss_"):
                row[k] = r[k]
        table[NAMES.get(cls, f"C{cls}")] = row
    return {"fps": fps, "drivers": n_drivers, "classes": table, "clips": per_clip}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=float, nargs="+", default=[7.5])
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "d100_fatigue_eval.json")
    ap.add_argument("--perception", choices=("landmarks", "eye", "both"), default="both",
                    help="closed_p_r/l: absent (landmarks only), from the eye model (the board's pipeline), or both runs")
    ap.add_argument("--eye-model", type=Path, default=EYE_MODEL,
                    help="the eye model (esp-eyestate's; probabilities cached next to the feature cache are reused)")
    ap.add_argument("--classes", nargs="+", default=[str(c) for c in DEFAULT_CLASSES])
    args = ap.parse_args()
    if not args.cache.is_file():
        print(f"no feature cache at {args.cache}: run tools/d100_lookdown_eval.py --extract first", file=sys.stderr)
        return 2
    classes = None if args.classes == ["all"] else {int(c) for c in args.classes}
    cfg = DmsConfig()
    cfg.front_end.focal_scale = FOCAL
    variants = []
    if args.perception in ("landmarks", "both"):
        variants.append(("landmarks only", None))
    if args.perception in ("eye", "both"):
        variants.append((f"eye model ({args.eye_model.name})", eye_probs(args.eye_model, args.cache.with_name("d100_closedp.npz"))))
    runs = []
    for label, probs in variants:
        for f in args.fps:
            r = run(cfg, f, args.cache, classes, probs)
            r["perception"] = label
            r["sleep_clips_without_closure_alert"] = [
                {k: c[k] for k in ("clip", "seconds", "face_frames", "frames", "longest_closed_s", "look_down_in_it", "why")}
                for c in r["clips"] if "why" in c]
            runs.append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"classes": "all" if classes is None else sorted(classes),
                                    "runs": [{k: v for k, v in r.items() if k != "clips"} for r in runs]}, indent=1) + "\n",
                        encoding="utf-8")
    for r in runs:
        print(f"\n{r['perception']}, {r['fps']:g} fps, {r['drivers']} driver-sessions (day / night separately)")
        print(f"{'class':16s} {'clips':>6s} {'closure':>8s} {'yawn':>7s} {'covered':>8s} {'nod':>6s} {'audible':>8s}  sleep misses")
        for name, v in r["classes"].items():
            miss = {k[5:]: v[k] for k in v if k.startswith("miss_")}
            print(f"{name:16s} {v['clips']:6d} {100 * v['closure_share']:7.1f}% {100 * v['yawn_share']:6.1f}%"
                  f" {100 * v['covered_yawn_share']:7.1f}% {100 * v['head_nod_share']:5.1f}% {100 * v['audible_any_share']:7.1f}%  "
                  f"{miss if miss else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
