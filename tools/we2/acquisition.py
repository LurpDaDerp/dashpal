#!/usr/bin/env python3
"""Track T11 part (a): face acquisition and tracking on sequences at real mount face sizes, T10 front end ('full') against
the T11 face-window front end ('zoom'), with the shipped integer models (device) and with MediaPipe's float models.

  .venv/bin/python -B tools/we2/acquisition.py [--jobs 12] [--out tools/we2/results/acquisition.json]

Sequences (tools/we2/mount_data.py; people held out of T1 and in gaze-deploy's tune split): per 100-Driver recording
(Cam1, Cam2, day and night) the C1_Drive_Safe clip followed by the C9_Look_Left clip (7.5 Hz stored frames, gaze-deploy
PROTOCOL.md), per LBW session (subjects 21-27) 100 consecutive stored frames. The camera does not move within a sequence:
the scale and placement that give the chosen IOD are fixed from the sequence's first frame, so the face moves and turns
in the frame as it did in the recording. Each frame goes through I420 and back.

Truth per frame: the driver's landmark box from MediaPipe's float models on the full-resolution source frame
(mount_data.locate_face), mapped into the rendered frame. A frame counts as covered when the front end outputs landmarks
whose eye midpoint lies inside that box; as a wrong face when it outputs landmarks elsewhere; frames without a truth face
(the driver turned away or hidden) are counted apart (an output there is 'face without truth').

Also: the ROI the face window gives against the ROI the full-frame detector gives on the same frame (both found the
face), as % of the face size (T1's detector-gate measure), next to the float detector's own change under +-0.5 grey-level
input noise (T1: max 7.4 %, p95 1.3 %).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "we2"))

import numpy as np  # noqa: E402

import frontend_ref as FR  # noqa: E402
import mount_data as D  # noqa: E402

IODS = (20, 24, 28, 32, 40, 50, 60, 75, 90)
W, H = D.W, D.H
_N = {}


def nets(kind):
    if kind not in _N:
        from tests import mpgraph_ref as R
        _N[kind] = R.Nets() if kind == "float" else FR.IntNets()
    return _N[kind]


def sequences(seed=5):
    out = []
    for g in D.d100_groups(cams=("Cam1", "Cam2"), need=("C1_Drive_Safe", "C9_Look_Left")):
        out.append(dict(key=g["key"], src="d100", tod=g["tod"], frames=g["clips"]["C1_Drive_Safe"] + g["clips"]["C9_Look_Left"],
                        dt_ms=1000 / 7.5))
    rng = np.random.default_rng(seed)
    for s in D.lbw_sequences():
        ids = np.array(s["ids"])
        ok = np.flatnonzero(np.convolve((np.diff(ids) == 3).astype(int), np.ones(99, int), "valid") == 99)
        if len(ok) == 0:
            continue
        st = int(rng.choice(ok))
        out.append(dict(key=s["key"], src="lbw", tod="day", frames=s["frames"][st:st + 100], dt_ms=200.0))
    return out


def roi_change(a, b):
    """ROI change as % of face size (T1 detector gate): max of centre shift and size change over the ROI side."""
    s = max(a[2], b[2])
    return 100.0 * max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) / s


def work(seq):
    from tests import mpgraph_ref as R
    src = [D.load_rgb(p) for p in seq["frames"]]
    truth = [D.locate_face(im, nets("float")) if im is not None else None for im in src]
    first = next((t for t in truth if t is not None), None)
    if first is None:
        return dict(key=seq["key"], src=seq["src"], tod=seq["tod"], located=False)
    rng = np.random.default_rng(zlib.crc32(seq["key"].encode()))
    place = (rng.uniform(0.35, 0.65), rng.uniform(0.4, 0.6))
    res = dict(key=seq["key"], src=seq["src"], tod=seq["tod"], located=True, n=len(src), by_iod={})
    for T in IODS:
        frames, boxes = [], []
        for im, tr in zip(src, truth):
            fr, tf = D.render_mount(im, first["centre"], first["iod"], T, place)
            frames.append(D.yuv_round_trip(fr)[1])
            if tr is None:
                boxes.append(None)
            else:
                p = D.map_points(tr["lm_px"], tf)
                boxes.append(np.r_[p.min(0), p.max(0)])
        e = {}
        for kind in ("int", "float"):
            for mode in ("full", "zoom"):
                fe = FR.FrontEnd(nets(kind), mode=mode, W=W, H=H, geometry=False)
                cov = wrong = notruth_out = runs = 0
                first_hit = None
                srcs = {}
                for i, (rgb, box) in enumerate(zip(frames, boxes)):
                    o = fe.step(rgb, int(i * seq["dt_ms"]))
                    runs += fe.last["det_runs"]
                    srcs[fe.last["roi_src"]] = srcs.get(fe.last["roi_src"], 0) + 1
                    if o is None:
                        continue
                    if box is None:
                        notruth_out += 1
                        continue
                    m = 0.5 * (o["lm"][33, :2] + o["lm"][263, :2]) * [W, H]
                    if box[0] <= m[0] <= box[2] and box[1] <= m[1] <= box[3]:
                        cov += 1
                        if first_hit is None:
                            first_hit = i
                    else:
                        wrong += 1
                e[f"{kind}_{mode}"] = dict(truth=int(sum(b is not None for b in boxes)), covered=cov, wrong=wrong,
                                           out_without_truth=notruth_out, first_hit=first_hit, det_runs=runs, roi_src=srcs,
                                           size_rejected=int(getattr(fe, "rejected", 0)))
        # face-window ROI against full-frame ROI on the same frame (integer detector), where both find the face
        if T in (40, 50, 60):
            ch = []
            for rgb, box in zip(frames, boxes):
                if box is None:
                    continue
                c = (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))
                side = 1.5 * max(box[2] - box[0], box[3] - box[1])       # about the landmark ROI side
                win = FR.face_window((c[0], c[1], side, side, 0.0), W, H)
                if win is None:
                    continue
                lb = R.letterbox(W, H) + (0.0,)
                a = FR._largest(FR._detections(rgb, nets("int"), lb, W, H))
                b = FR._largest(FR._detections(rgb, nets("int"), (win[0], win[1], win[2], win[2], 0.0), W, H))
                if a is None or b is None:
                    continue
                ch.append(roi_change(R.roi_from_detection(a, W, H), R.roi_from_detection(b, W, H)))
            e["roi_change_window_vs_full_pct"] = ch
        res["by_iod"][str(T)] = e
    return res


def summarise(rows):
    ok = [r for r in rows if r.get("located")]
    out = {}
    for sub in ("all", "d100_day", "d100_night", "lbw"):
        sel = [r for r in ok if sub == "all" or (r["src"] + ("_" + r["tod"] if r["src"] == "d100" else "")) == sub]
        if not sel:
            continue
        per = {}
        for T in IODS:
            e = {}
            for key in ("int_full", "int_zoom", "float_full", "float_zoom"):
                xs = [r["by_iod"][str(T)][key] for r in sel]
                truth = sum(x["truth"] for x in xs)
                nfr = sum(r["n"] for r in sel)
                srcs = {}
                for x in xs:
                    for k, v in x["roi_src"].items():
                        srcs[k] = srcs.get(k, 0) + v
                fh = [x["first_hit"] for x in xs]
                e[key] = dict(coverage=sum(x["covered"] for x in xs) / max(1, truth), wrong=sum(x["wrong"] for x in xs),
                              out_without_truth=sum(x["out_without_truth"] for x in xs),
                              sequences_never_acquired=int(sum(f is None for f in fh)),
                              first_hit_median=float(np.median([f for f in fh if f is not None])) if any(f is not None for f in fh) else None,
                              first_hit_max=max([f for f in fh if f is not None], default=None),
                              det_runs_per_frame=sum(x["det_runs"] for x in xs) / nfr,
                              size_rejected=int(sum(x.get("size_rejected", 0) for x in xs)),
                              roi_src_share={k: v / nfr for k, v in sorted(srcs.items())})
            ch = [c for r in sel for c in r["by_iod"][str(T)].get("roi_change_window_vs_full_pct", [])]
            if ch:
                e["roi_change_window_vs_full_pct"] = dict(n=len(ch), mean=float(np.mean(ch)), p95=float(np.percentile(ch, 95)),
                                                          max=float(np.max(ch)))
            per[str(T)] = e
        out[sub] = dict(sequences=len(sel), frames=int(sum(r["n"] for r in sel)), by_iod=per)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "tools" / "we2" / "results" / "acquisition.json"))
    a = ap.parse_args()
    t0 = time.time()
    seqs = sequences()
    if a.limit:
        seqs = seqs[:a.limit]
    print(f"{len(seqs)} sequences, {sum(len(s['frames']) for s in seqs)} frames, IODs {IODS}", flush=True)
    rows = []
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(work, seqs)):
            rows.append(r)
            print(f"{i + 1}/{len(seqs)} {r['key']} {time.time() - t0:.0f} s", flush=True)
    rep = dict(about=__doc__.split("\n\n")[0], iods=IODS, constants=dict(win_per_roi=FR.ACQ_WIN_PER_ROI, win_min=FR.ACQ_WIN_MIN, win_enter=FR.ACQ_WIN_ENTER, win_exit=FR.ACQ_WIN_EXIT,
               tiles=FR.ACQ_TILES, last_ms=FR.ACQ_LAST_MS, refresh_ms=FR.ACQ_REFRESH_MS,
               min_size_ratio=FR.ACQ_MIN_SIZE_RATIO, size_memory_ms=FR.ACQ_SIZE_MEMORY_MS),
               summary=summarise(rows), seconds=round(time.time() - t0, 1), sequences=rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=float) + "\n")
    s = rep["summary"]["all"]["by_iod"]
    for T in s:
        print(T, " ".join(f"{k}={s[T][k]['coverage']:.3f}/w{s[T][k]['wrong']}/n{s[T][k]['sequences_never_acquired']}/r{s[T][k]['det_runs_per_frame']:.2f}/x{s[T][k]['size_rejected']}"
                          for k in ("int_full", "int_zoom", "float_full", "float_zoom")),
              s[T].get("roi_change_window_vs_full_pct", ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
