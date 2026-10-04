#!/usr/bin/env python3
"""100-Driver (Cam3, dashboard camera) end-to-end replay: looking down vs eyes closed.

The 100-Driver dataset stages 22 behaviours per driver (C1 drive safe, C2 sleep, C6 / C7 texting,
C12 look down, C18 radio, C19 GPS, ...) as short clips (median 42 frames, every 4th video frame).
Each clip is replayed through dms-core after a calibration prefix built from the same driver's C1
(drive safe) frames, at an assumed 7.5 fps (every 4th frame of 30-fps video).  Per clip it records
whether a closure alert (MICROSLEEP / SLEEP / UNRESPONSIVE eyes_closed) and a distraction alert
(LONG_GLANCE / VATS / PHONE_PATTERN) fired and how many frames were called eyes-closed.

* C2 (sleep) clips should raise a closure alert (labels are per clip: not every C2 clip holds a
  >= 1-s closure, so the recall ceiling is below 100 %);
* C6 / C7 / C12 / C18 / C19 (texting, looking down, radio, GPS) must NOT raise a closure alert -
  their lids drop because the eyes look down; a long look down is a distraction (eyes off road);
* C1 (drive safe) must raise nothing.

Landmarks: ``packed_landmarks/{day,night}_cam3_facex.npz`` (MediaPipe 478 points on LBW-framed
square crops).  Gaze: the repository's ``gaze_direct.onnx`` (single pass), the subject statistic =
the driver's median over C1 frames.  The features are cached (``--cache``; the first run extracts,
~20 min).

    python tools/d100_lookdown_eval.py [--fps 7.5] [--out artifacts/d100_lookdown_eval.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.alerts import EventType  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.engine import DmsCore  # noqa: E402
from dms.features import FIELDS, from_row, to_row  # noqa: E402

PACK = Path("/home/lurpd/DevelopmentWSL2/Datasets/100-driver/packed_landmarks")
CACHE = Path("/mnt/c/Users/lurpd/Documents/dev/dms-student-work/dms_logic/d100_inputs.npz")
KEY_RE = re.compile(r"^(C\d+)_[A-Za-z_]+/P(\d+)_V(\d+)_S(\d+)_(\d+)[a-z]?\.jpg$")
CROP = 320            # landmarks are crop-normalized: any square size gives the same features
FOCAL = 1.1614        # LBW framing (the crops were made LBW-like for the gaze network)
NAMES = {1: "C1 drive safe", 2: "C2 sleep", 3: "C3 yawn", 6: "C6 text left", 7: "C7 text right", 11: "C11 look up",
         12: "C12 look down", 18: "C18 radio", 19: "C19 GPS", 22: "C22 passenger"}
CLOSURE = {EventType.MICROSLEEP, EventType.SLEEP}
DISTRACTION = {EventType.LONG_GLANCE, EventType.VATS, EventType.PHONE_PATTERN}


def _frame_numbers(ctrs):
    pref = ctrs[0]
    for c in ctrs[1:]:
        while not c.startswith(pref):
            pref = pref[:-1]
    if len(pref) == max(len(c) for c in ctrs):
        pref = pref[:-1]
    return np.array([int(c[len(pref):] or 0) for c in ctrs])


def extract(cache: Path) -> None:
    from dms.features import extract as fx_extract
    from dms.gaze_inputs import camera_context, landmark_validity, row_statistics, weak3d_cloud
    from dms.gaze_model import GazeModel

    model = GazeModel(tta=False)
    out = defaultdict(list)
    for mod_i, mod in enumerate(("day", "night")):
        keys = json.load(open(PACK / f"{mod}_cam3_keys.json"))
        fx = np.load(PACK / f"{mod}_cam3_facex.npz")
        det, lms = fx["detected"], fx["landmarks"]
        n = len(keys)
        lab, per, clipk, ctrs = [], [], [], []
        for k in keys:
            m = KEY_RE.match(k)
            lab.append(int(m.group(1)[1:]))
            per.append(int(m.group(2)))
            clipk.append(f"{mod}/{m.group(1)}/P{int(m.group(2)):03d}_V{m.group(3)}_S{m.group(4)}")
            ctrs.append(m.group(5))
        by = defaultdict(list)
        for i, c in enumerate(clipk):
            by[c].append(i)
        fno = np.zeros(n, np.int64)
        for c, idx in by.items():
            fno[idx] = _frame_numbers([ctrs[i] for i in idx])
        lab_a, per_a = np.array(lab), np.array(per)
        clouds, stats = {}, np.full((n, 4), np.nan)
        for i in range(n):
            if det[i]:
                try:
                    clouds[i] = weak3d_cloud(lms[i].astype(np.float64), CROP, CROP)
                    stats[i] = row_statistics(clouds[i])
                except ValueError:
                    pass
        pstat = {}
        for p in np.unique(per_a):
            sel = (per_a == p) & (lab_a == 1) & np.isfinite(stats[:, 0])
            pstat[p] = np.median(stats[sel], axis=0) if sel.sum() >= 10 else model.stats_training_mean
        idx = sorted(clouds)
        gaze = np.full((n, 3), np.nan)
        for s in range(0, len(idx), 512):
            b = idx[s:s + 512]
            ctx = np.stack([np.concatenate([camera_context(lms[i].astype(np.float64), CROP, CROP, FOCAL), pstat[per_a[i]]]) for i in b])
            va = np.stack([landmark_validity(lms[i].astype(np.float64)) for i in b])
            g, _ = model.run_batch(np.stack([clouds[i] for i in b]), ctx, va)
            gaze[b] = g / np.linalg.norm(g, axis=1, keepdims=True)
        for i in range(n):
            ok = i in clouds
            x = fx_extract(0.0, lms[i].astype(np.float64) if ok else None, CROP, CROP, gaze[i] if ok else None,
                           cloud=clouds.get(i))
            out["rows"].append(to_row(x))
            out["label"].append(lab[i])
            out["person"].append(per[i])
            out["mod"].append(mod_i)
            out["clip"].append(clipk[i])
            out["frame_no"].append(fno[i])
        print(f"{mod}: {n} frames, {len(idx)} with a face", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, fields=np.array(FIELDS), **{k: np.array(v) for k, v in out.items()})


def load(cache: Path):
    z = np.load(cache, allow_pickle=False)
    fields = [str(f) for f in z["fields"]]
    rows = z["rows"]
    idx = [fields.index(f) if f in fields else -1 for f in FIELDS]
    full = np.stack([rows[:, i] if i >= 0 else np.full(len(rows), np.nan) for i in idx], axis=1)
    return full, z["label"], z["person"], z["mod"], z["clip"], z["frame_no"]


def run(cfg: DmsConfig, fps: float, cache: Path, prefix_s: float = 75.0, limit: int | None = None) -> dict:
    rows, lab, per, mod, clip, fno = load(cache)
    order = np.lexsort((fno, clip))
    clips: dict[str, list[int]] = defaultdict(list)
    for i in order:
        clips[str(clip[i])].append(int(i))
    by_driver: dict[tuple[int, int], list[str]] = defaultdict(list)
    for c, idx in clips.items():
        by_driver[(int(per[idx[0]]), int(mod[idx[0]]))].append(c)
    dt = 1.0 / fps
    res: dict[int, dict] = defaultdict(lambda: {"clips": 0, "closure": 0, "distraction": 0, "frames": 0, "closed_frames": 0,
                                                "audible_other": 0})
    per_clip = []
    n_drivers = 0
    for key, cnames in sorted(by_driver.items()):
        base = [i for c in cnames if int(lab[clips[c][0]]) == 1 for i in clips[c] if rows[i, FIELDS.index("face")] > 0.5]
        if len(base) < 20:
            continue
        n_drivers += 1
        core = DmsCore(cfg)
        t = 0.0
        k = 0
        while t < prefix_s:
            x = from_row(rows[base[k % len(base)]])
            x.t = t
            core.step(x)
            t += dt
            k += 1
        for c in cnames:
            cls = int(lab[clips[c][0]])
            if cls == 1 and limit is None:
                pass
            eng = copy.deepcopy(core)
            tt = t
            got = set()
            closed = frames = 0
            audible_other = 0
            for i in clips[c]:
                x = from_row(rows[i])
                x.t = tt
                o = eng.step(x)
                tt += dt
                frames += 1
                closed += int(o.eyes_closed)
                for e in o.events:
                    got.add(e.type)
                    if e.audible and e.type not in CLOSURE and e.type not in DISTRACTION and e.type != EventType.UNRESPONSIVE:
                        audible_other += 1
            # a little road after the clip so a running closure / glance can end
            for j in range(int(2.0 * fps)):
                x = from_row(rows[base[j % len(base)]])
                x.t = tt
                o = eng.step(x)
                tt += dt
                for e in o.events:
                    got.add(e.type)
            r = res[cls]
            r["clips"] += 1
            r["frames"] += frames
            r["closed_frames"] += closed
            r["closure"] += int(bool(got & CLOSURE))
            r["distraction"] += int(bool(got & DISTRACTION))
            r["audible_other"] += audible_other
            per_clip.append({"clip": c, "class": cls, "frames": frames, "closed_frames": closed,
                             "closure_alert": bool(got & CLOSURE), "distraction_alert": bool(got & DISTRACTION)})
    table = {}
    for cls in sorted(res):
        r = res[cls]
        table[NAMES.get(cls, f"C{cls}")] = {
            "clips": r["clips"],
            "closure_alert_share": round(r["closure"] / r["clips"], 4),
            "distraction_alert_share": round(r["distraction"] / r["clips"], 4),
            "eyes_closed_frame_share": round(r["closed_frames"] / max(1, r["frames"]), 4),
        }
    return {"fps": fps, "drivers": n_drivers, "classes": table, "clips": per_clip}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=float, nargs="+", default=[7.5])
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--extract", action="store_true", help="re-extract the features even if the cache exists")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "d100_lookdown_eval.json")
    args = ap.parse_args()
    if args.extract or not args.cache.is_file():
        extract(args.cache)
    cfg = DmsConfig()
    cfg.front_end.focal_scale = FOCAL
    runs = [run(cfg, f, args.cache) for f in args.fps]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"runs": [{k: v for k, v in r.items() if k != "clips"} for r in runs]}, indent=1) + "\n",
                        encoding="utf-8")
    for r in runs:
        print(f"\n{r['fps']:g} fps, {r['drivers']} driver-sessions (day / night separately)")
        print(f"{'class':16s} {'clips':>6s} {'closure alert':>14s} {'distraction':>12s} {'closed frames':>14s}")
        for name, v in r["classes"].items():
            print(f"{name:16s} {v['clips']:6d} {100 * v['closure_alert_share']:13.1f}% {100 * v['distraction_alert_share']:11.1f}%"
                  f" {100 * v['eyes_closed_frame_share']:13.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
