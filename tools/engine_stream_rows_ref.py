"""Record rows behind every frame of the engine replay streams (build_engine/streams/), for swapping the gaze channel (G5).

Run with the reference project's interpreter (like tools/engine_streams_ref.py; launcher: tools/gaze_eval/g5_engine.py rows). It
repeats the frame order of engine_streams_ref.py (LBW: drives sorted, the 15 Hz index with unlabelled slots; 100-Driver: units
sorted, the Drive_Safe prefix then every target clip, then the held-out Drive_Safe clip; units with a short prefix skipped) without
running the monitor, and writes, per stream file, the record row of every frame (-1 = no observation) and, for each face row, the
record's landmarks, image size, camera (fx, fy, cx, cy), face matrix and image source (src_frame / w_frame / h_frame / K_frame: every
observed frame, face or not, for the device path). TUNE rows only (the record loader's role filter); never
sealed. Reads the reference project; writes only to --out.

Usage: <ref python> -B engine_stream_rows_ref.py --out DIR [--sets lbw,d100]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

REF_ROOT = os.environ["DMS_REF_ROOT"]
LBW_REC = os.path.join(REF_ROOT, "cache", "records", "lbw__h_hyb.npz")
D100_DIR = "/mnt/c/gaze-datasets/deploy/records"
D100_STEMS = [f"{t}_{c}" for t in ("Day", "Night") for c in ("Cam1", "Cam2", "Cam3")]
KEYS = ["subject", "session", "order", "lm", "detected", "w", "h", "matrix", "K", "camera", "label", "x_tod", "x_vehicle", "x_clip", "src"]


def dump(out_dir, name, rec, face, K, rows, info):
    rows = np.asarray(rows, np.int64)
    used = np.unique(rows[rows >= 0])
    used = used[face[used]]
    pos = np.full(len(face), -1, np.int64)
    pos[used] = np.arange(len(used))
    np.savez(os.path.join(out_dir, f"rows_{name}.npz"), row=rows, face_pos=np.where(rows >= 0, pos[np.maximum(rows, 0)], -1),
             lm=rec["lm"][used].astype(np.float32), w=rec["w"][used].astype(np.float32), h=rec["h"][used].astype(np.float32),
             K=K[used].astype(np.float64), matrix=rec["matrix"][used].astype(np.float32), subject=np.asarray(rec["subject"])[used].astype(str),
             src=np.asarray(rec["src"])[used].astype(str),
             src_frame=np.where(rows >= 0, np.asarray(rec["src"]).astype(str)[np.maximum(rows, 0)], ""),
             w_frame=np.where(rows >= 0, rec["w"][np.maximum(rows, 0)], np.nan).astype(np.float32),
             h_frame=np.where(rows >= 0, rec["h"][np.maximum(rows, 0)], np.nan).astype(np.float32),
             K_frame=np.where((rows >= 0)[:, None], K[np.maximum(rows, 0)], np.nan),
             info=json.dumps(info))
    print(f"rows_{name}: {len(rows)} frames, {len(used)} face rows", flush=True)


def run_lbw(out_dir):
    from bench import records as RC
    from bench import sealed_runtime as SR
    rec, _ = RC.load_record(LBW_REC, keys=KEYS, roles=("tune",))
    SR.check_roles(rec, ("tune",))
    face, K = SR.face_rows(rec), SR.cameras(rec)
    allrows, drives = [], []
    for sid, (s, rows) in enumerate(sorted(SR.lbw_drives(rec).items())):
        o = rec["order"][rows].astype(np.int64)
        slots = o - o[0]
        row_of = np.full(int(slots[-1]) + 1, -1, np.int64)
        row_of[slots] = rows
        allrows.append(row_of)
        drives.append([sid, s, str(rec["subject"][rows[0]]), int(len(row_of))])
    dump(out_dir, "lbw_tune", rec, face, K, np.concatenate(allrows), dict(set="lbw", record=LBW_REC, drives=drives))


def run_d100(out_dir, stems):
    from bench import records as RC
    from bench import sealed_runtime as SR
    for stem in stems:
        path = os.path.join(D100_DIR, f"100driver__h_hyb__{stem}.npz")
        rec, _ = RC.load_record(path, keys=KEYS, roles=("tune",))
        SR.check_roles(rec, ("tune",))
        face, K = SR.face_rows(rec), SR.cameras(rec)
        allrows, units = [], []
        for sid, (u, cl) in enumerate(sorted(SR.d100_units(rec, ("tune",)).items())):
            pre, held = SR.split_safe(cl)
            if pre is None or face[pre].sum() < SR.MIN_PREFIX_FACES:
                continue
            seq = [pre] + [rows for c, (lab, rows, s) in sorted(cl.items()) if lab != 0]
            if held is not None and len(held):
                seq.append(held)
            allrows.append(np.concatenate(seq).astype(np.int64))
            units.append([sid, "|".join(u), [int(len(x)) for x in seq]])
        dump(out_dir, f"d100_tune_{stem}", rec, face, K, np.concatenate(allrows), dict(set="100driver", stem=stem, record=path, units=units))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="lbw,d100")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.commonpath([out, os.path.realpath(REF_ROOT)]) == os.path.realpath(REF_ROOT):
        raise SystemExit("refusing to write inside the reference project")
    os.makedirs(out, exist_ok=True)
    if "lbw" in a.sets:
        run_lbw(out)
    if "d100" in a.sets:
        run_d100(out, D100_STEMS)


if __name__ == "__main__":
    sys.exit(main())
