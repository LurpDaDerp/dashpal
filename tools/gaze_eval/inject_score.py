"""Score the board-injected stills (tools/hw/inject_face.py) against ground truth, as the harness scores device-path rows.

The rendered still is one similarity of the dataset camera (devpath render), so the camera-frame label is the dataset row's
label (adapters.load, PROTOCOL 3). Twin = host build on the same grey stills (build_hw/inject/val200.npz); board =
build_hw/inject/device.jsonl (same order). Also compares the twin with the M1 device-path cache rows (colour I420 frames).

Usage: PYTHONPATH=$WT $WT/.venv/bin/python -B tools/gaze_eval/inject_score.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import devpath as D
from tools.gaze_eval import geometry as G
from tools.gaze_eval import score as S

WT = Path(__file__).resolve().parents[2]
TWIN = WT / "build_hw/inject/val200.npz"
BOARD = WT / "build_hw/inject/device.jsonl"


def stats(e, subj):
    ok = np.isfinite(e)
    b = S.error_block(e, subj)
    return dict(n=int(ok.sum()), subject_mean=b["subject_mean"], frame_mean=float(np.mean(e[ok])), median=float(np.median(e[ok])),
                p95=float(np.percentile(e[ok], 95)))


def bias(a, b):
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    ay, ap = G.yaw_pitch_deg(a[ok])
    by, bp = G.yaw_pitch_deg(b[ok])
    return dict(yaw=float(np.mean(ay - by)), pitch=float(np.mean(ap - bp)))


def main():
    z = np.load(TWIN)
    board = [json.loads(line) for line in BOARD.read_text().splitlines() if line.strip()]
    assert len(board) == len(z["src"])
    subj = np.array([s.split(":", 1)[0] for s in z["src"]])
    src = np.array([s.split(":", 1)[1] for s in z["src"]])
    label = np.full((len(src), 3), np.nan)
    cache_g = np.full((len(src), 3), np.nan)
    for sj in sorted(set(subj)):
        d = A.load("mpiifacegaze", [sj])
        pos = {s: i for i, s in enumerate(d["src"])}
        c = D.load_cache("shipped", "mpiifacegaze", [sj])
        cpos = {s: i for i, s in enumerate(c["src"])}
        for k in np.flatnonzero(subj == sj):
            label[k] = d["label"][pos[src[k]]]
            if src[k] in cpos:
                i = cpos[src[k]]
                if int(c["flags"][i]) & 2:
                    cache_g[k] = c["gaze"][i]
    twin = np.where(((z["flags"] & 2) > 0)[:, None], z["gaze"].astype(np.float64), np.nan)
    brd = np.array([b["gaze"] if (b.get("flags", 0) & 2) else [np.nan] * 3 for b in board], np.float64)
    out = dict(label="board (on device, WE2 injected stills) vs host twin (host device-path, grey stills); truth = PROTOCOL 3 label",
               rows=int(len(src)),
               twin=dict(err=stats(G.ang_err(twin, label), subj), bias=bias(twin, label)),
               board=dict(err=stats(G.ang_err(brd, label), subj), bias=bias(brd, label)),
               board_minus_twin=dict(angle=stats(G.ang_err(brd, twin), subj), bias=bias(brd, twin)),
               twin_vs_m1_cache=dict(rows=int(np.isfinite(cache_g).all(1).sum()), angle=stats(G.ang_err(twin, cache_g), subj),
                                     note="M1 cache frames are colour I420; the injected stills are grey (U = V = 128)"),
               m1_cache_same_rows=dict(err=stats(G.ang_err(cache_g, label), subj)))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
