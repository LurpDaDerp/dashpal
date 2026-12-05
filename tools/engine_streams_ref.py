"""Per-frame engine input streams and reference outputs from the reference runtime's TUNE drives (never sealed rows).

Run ONLY through tools/engine_streams.py, which starts this file with the reference project's own interpreter, its code on
PYTHONPATH, bytecode writing off, the working directory in build_engine/ and every output under build_engine/streams/.
This file only reads the reference project (its code, configs/dms_default.json, the gaze model and the record files); it
writes nothing there.

For every stream it runs the reference DriverMonitor exactly as its own bench does (bench/sealed_runtime.py: LBW drives on
the 15 Hz index with unlabelled slots as 'no data'; 100-Driver Cam1-Cam3 units = Drive_Safe prefix, then each acted clip
from a copy of the state after the prefix, start-up shortened to the prefix's face time), configured as the device:
no blendshapes (EAR drowsiness, drowsy_no_blend), the MediaPipe matrix for the head, the record's camera. The per-frame
input dict that DriverMonitor.inputs() returns is recorded (that is the WE2's FRAME content), together with the
DriverMonitor output of the frame. The gaze model (runs/onnx/control_s0.onnx) runs batched over all face rows first; inside
inputs() a stub returns that batched output for the current row (a sample of rows is checked against per-row calls).

Usage (from tools/engine_streams.py): <ref python> -B engine_streams_ref.py --set lbw|d100 --out DIR [--workers N]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

REF_ROOT = os.environ["DMS_REF_ROOT"]
LBW_REC = os.path.join(REF_ROOT, "cache", "records", "lbw__h_hyb.npz")
D100_DIR = "/mnt/c/gaze-datasets/deploy/records"
D100_STEMS = [f"{t}_{c}" for t in ("Day", "Night") for c in ("Cam1", "Cam2", "Cam3")]
STATES = ("ok", "startup", "face_lost", "drowsy", "distracted", "microsleep", "sleep", "unresponsive")
LEVELS = ("both", "one", "head", "lost", "none")
KEYS = ["subject", "session", "order", "lm", "detected", "w", "h", "matrix", "K", "gaze_cam", "label", "camera", "x_tod", "x_vehicle",
        "x_clip"]


class RayStub:
    """Stands in for the reference GazeModel inside DriverMonitor.inputs(): returns the batched model output of the current row."""
    n_tokens = 98

    def __init__(self, path):
        from pathlib import Path
        self.path = Path(path)
        self.cur = None

    def predict_ray(self, L, w, h, batch=4096):
        return self.cur[None].copy()


def extras(lm, w, h):
    """WE2 extras the reference inputs() does not return: IOD (px), landmark box (normalised), mouth aspect ratio."""
    px = lm[:, :2] * np.array([w, h])
    iod = float(np.linalg.norm(px[33] - px[263]))
    box = (float(lm[:, 0].min()), float(lm[:, 1].min()), float(lm[:, 0].max()), float(lm[:, 1].max()))
    mw = float(np.linalg.norm(px[61] - px[291]))
    mar = float(np.linalg.norm(px[13] - px[14]) / mw) if mw > 1e-6 else math.nan
    return iod, box, mar


_RECDM = None


def new_monitor():
    """A reference DriverMonitor (device configuration) whose inputs() keeps its last result on the instance (so a deep copy
    of the monitor records into the copy), with the gaze model replaced by RayStub."""
    global _RECDM
    from dms import config as C
    from dms import system as SY
    if _RECDM is None:
        class RecDM(SY.DriverMonitor):
            def inputs(self, *a, **k):
                r = super().inputs(*a, **k)
                self._rec_inp = r
                return r
        _RECDM = RecDM
    dm = _RECDM(config=C.load(SY.DEFAULT_CONFIG), log=False, blendshapes=False)
    real = dm.model
    dm.model = RayStub(real.path)
    dm._rec_inp = None
    return dm, real


def frame_record(dm, out, t, kind, lm=None, w=None, h=None):
    inp = dm._rec_inp if kind == 1 else None
    dm._rec_inp = None
    r = dict(t=t, kind=kind)
    if w is not None and h is not None:
        r["w"], r["h"] = float(w), float(h)
    if inp is not None:
        r.update(gaze=inp["gaze"], ray=inp["ray"], head_R=inp["head_R"], lid=inp["lid"], eye_ok=inp["eye_ok"], resid=inp["resid"],
                 r_drowsy=inp["r_drowsy"], head_pitch=inp["head_pitch"], face_box=inp["face_box"], eye_px=inp["eye_px"])
        r["iod_px"], r["lm_box"], r["mar"] = extras(lm, w, h)
    elif kind == 1:
        r["kind"] = 0          # the reference found the landmarks unusable: no face
    r["ref"] = dict(alert=STATES.index(out["alert"]), urgency=out["urgency"], calibrated=bool(out["calibrated"]),
                    offroad=-1 if out["offroad"] is None else int(bool(out["offroad"])), level=LEVELS.index(out["level"]),
                    degraded=bool(out["degraded"]), dev_yaw=out["dev_yaw"], dev_pitch=out["dev_pitch"], head_yaw=out["head_yaw"],
                    head_pitch=out["head_pitch"], eye_open=out["eye_openness"], closed=bool(out["closed"]),
                    glance_s=float(out["glance_s"]), vats_s=float(out["vats_s"]),
                    perclos60=float(out["perclos"].get(60.0, math.nan)), perclos180=float(out["perclos"].get(180.0, math.nan)))
    r["events"] = [[e["source"], e["kind"], str(e.get("cause", e.get("state", ""))), float(e["t"]), float(e.get("onset", e["t"]))]
                   for e in out["events"] if e["source"] != "alert" or e["kind"] == "enter"]
    return r


def pack(frames, stream_id, seg):
    n = len(frames)
    nan = math.nan

    def arr(key, shape, default=nan, dtype=np.float64):
        a = np.full((n,) + shape, default, dtype)
        for i, f in enumerate(frames):
            v = f.get(key)
            if v is not None:
                a[i] = np.asarray(v, dtype).reshape(shape) if shape else v
        return a

    d = dict(stream=np.full(n, stream_id, np.int32), seg=np.full(n, seg, np.int16), t=np.array([f["t"] for f in frames]),
             kind=np.array([f["kind"] for f in frames], np.int8), gaze=arr("gaze", (3,)), ray=arr("ray", (3,)), head_R=arr("head_R", (9,)),
             lid=arr("lid", (2,)), eye_ok=arr("eye_ok", (2,), False, bool), resid=arr("resid", ()), r_drowsy=arr("r_drowsy", ()),
             head_pitch=arr("head_pitch", ()), face_box=arr("face_box", (4,)), eye_px=arr("eye_px", (2,)), iod_px=arr("iod_px", ()),
             lm_box=arr("lm_box", (4,)), mar=arr("mar", ()), w=arr("w", ()), h=arr("h", ()))
    for k in ("alert", "urgency", "calibrated", "offroad", "level", "degraded"):
        d["ref_" + k] = np.array([f["ref"][k] for f in frames], np.int8)
    for k in ("dev_yaw", "dev_pitch", "head_yaw", "head_pitch", "eye_open", "glance_s", "vats_s", "perclos60", "perclos180"):
        d["ref_" + k] = np.array([f["ref"][k] for f in frames], np.float64)
    d["ref_closed"] = np.array([f["ref"]["closed"] for f in frames], bool)
    ev = [[i] + e for i, f in enumerate(frames) for e in f["events"]]
    return d, ev


# ------------------------------------------------------------------------------------------------ LBW
_W = {}


def lbw_job(item):
    sid, (s, rows) = item
    rec, gray, K, face, dev = (_W[k] for k in ("rec", "gray", "K", "face", "dev"))
    dm, _ = new_monitor()
    o = rec["order"][rows].astype(np.int64)
    slots = o - o[0]
    n = int(slots[-1]) + 1
    t = (o[0] + np.arange(n)) / 15.0
    row_of = np.full(n, -1, np.int64)
    row_of[slots] = rows
    frames, lab_dev = [], np.full(n, np.nan)
    for j in range(n):
        i = row_of[j]
        tj = float(t[j])
        if i < 0:
            out = dm.no_data(tj)
            frames.append(frame_record(dm, out, tj, -1))
            continue
        lab_dev[j] = dev[i]
        if face[i]:
            dm.model.cur = gray[i]
            M = rec["matrix"][i]
            M = M if np.isfinite(M).all() else None
            out = dm.process_landmarks(rec["lm"][i], float(rec["w"][i]), float(rec["h"][i]), tj, matrix=M, blend=None, camera=K[i])
            frames.append(frame_record(dm, out, tj, 1, rec["lm"][i].astype(np.float64), float(rec["w"][i]), float(rec["h"][i])))
        else:
            out = dm.process_landmarks(None, float(rec["w"][i]), float(rec["h"][i]), tj)
            frames.append(frame_record(dm, out, tj, 0, None, float(rec["w"][i]), float(rec["h"][i])))
    d, ev = pack(frames, sid, 0)
    d["lab_dev"] = lab_dev
    return sid, s, str(rec["subject"][rows[0]]), d, ev


def run_lbw(out_dir, workers):
    from bench import records as RC
    from bench import sealed_runtime as SR
    rec, info = RC.load_record(LBW_REC, keys=KEYS, roles=("tune",))
    SR.check_roles(rec, ("tune",))
    face = SR.face_rows(rec)
    K = SR.cameras(rec)
    gray = batched_gaze(rec, face)
    devs = np.full(len(face), np.nan)
    drives = SR.lbw_drives(rec)
    for s, rows in drives.items():
        _, devs[rows] = SR.label_dev(rec["gaze_cam"][rows].astype(np.float64))
    check = sample_check(rec, face, K, gray)
    _W.update(rec=rec, gray=gray, K=K, face=face, dev=devs)
    items = list(enumerate(sorted(drives.items())))
    res = pool_map(lbw_job, items, workers)
    write(out_dir, "lbw_tune", res, dict(set="lbw", roles=["tune"], record=LBW_REC, record_info=_jsonable(info), inputs_check=check,
                                         drives=[[sid, s, drv] for sid, s, drv, _, _ in res]))


# ------------------------------------------------------------------------------------------------ 100-Driver
D100_CLASSES = ["Drive_Safe", "Sleep", "Yawning", "Talk_Left", "Talk_Right", "Text_Left", "Text_Right", "Make_Up", "Look_Left", "Look_Right",
                "Look_Up", "Look_Down", "Smoke_Left", "Smoke_Right", "Smoke_Mouth", "Eat_Left", "Eat_Right", "Operate_Radio", "Operate_GPS",
                "Reach_Behind", "Leave_Steering_Wheel", "Talk_to_Passenger"]


def d100_job(item):
    sid, (u, cl) = item
    rec, gray, K, face = (_W[k] for k in ("rec", "gray", "K", "face"))
    from bench import sealed_runtime as SR
    pre, held = SR.split_safe(cl)
    if pre is None or face[pre].sum() < SR.MIN_PREFIX_FACES:
        return None
    targets = [(D100_CLASSES[lab], rows) for c, (lab, rows, s) in sorted(cl.items()) if lab != 0]
    if held is not None and len(held):
        targets.append(("Drive_Safe_heldout", held))
    pre_ok = face[pre]
    su = float((pre_ok[1:] & pre_ok[:-1]).sum()) / 7.5
    dm, _ = new_monitor()
    dm.cfg.runtime.startup_s = min(dm.cfg.runtime.startup_s, su)
    dm.cfg.calibration.startup_s = min(dm.cfg.calibration.startup_s, su)

    def feed(dm, t0, rows):
        fr = []
        for j, i in enumerate(rows):
            tj = t0 + j / 7.5
            if face[i]:
                dm.model.cur = gray[i]
                M = rec["matrix"][i]
                M = M if np.isfinite(M).all() else None
                out = dm.process_landmarks(rec["lm"][i], float(rec["w"][i]), float(rec["h"][i]), tj, matrix=M, blend=None, camera=K[i])
                fr.append(frame_record(dm, out, tj, 1, rec["lm"][i].astype(np.float64), float(rec["w"][i]), float(rec["h"][i])))
            else:
                out = dm.process_landmarks(None, float(rec["w"][i]), float(rec["h"][i]), tj)
                fr.append(frame_record(dm, out, tj, 0, None, float(rec["w"][i]), float(rec["h"][i])))
        return fr, t0 + len(rows) / 7.5

    fpre, t_end = feed(dm, 0.0, pre)
    gap = max(dm.cfg.runtime.gap_reset_s, dm.cfg.decision.gap_reset_s)
    parts = [pack(fpre, sid, 0)]
    segs = [dict(seg=0, cls="prefix", n=len(fpre), t0=0.0)]
    from bench.sealed_runtime import copy_monitor
    for k, (cls, rows) in enumerate(targets, start=1):
        d2 = copy_monitor(dm)
        t0 = t_end + gap + 1.0 / 7.5
        fr, _ = feed(d2, t0, rows)
        parts.append(pack(fr, sid, k))
        segs.append(dict(seg=k, cls=cls, n=len(fr), t0=t0))
    d = {key: np.concatenate([p[0][key] for p in parts]) for key in parts[0][0]}
    ev, off = [], 0
    for p in parts:
        ev += [[e[0] + off] + e[1:] for e in p[1]]
        off += len(p[0]["t"])
    return sid, "|".join(u), dict(unit=list(u), startup_s=min(30.0, su), segs=segs), d, ev


def run_d100(out_dir, workers, stems):
    from bench import records as RC
    from bench import sealed_runtime as SR
    for stem in stems:
        path = os.path.join(D100_DIR, f"100driver__h_hyb__{stem}.npz")
        rec, info = RC.load_record(path, keys=KEYS, roles=("tune",))
        SR.check_roles(rec, ("tune",))
        face = SR.face_rows(rec)
        K = SR.cameras(rec)
        gray = batched_gaze(rec, face)
        check = sample_check(rec, face, K, gray, n=200)
        units = SR.d100_units(rec, ("tune",))
        _W.clear()
        _W.update(rec=rec, gray=gray, K=K, face=face)
        items = list(enumerate(sorted(units.items())))
        res = [r for r in pool_map(d100_job, items, workers) if r is not None]
        write(out_dir, f"d100_tune_{stem}", res, dict(set="100driver", stem=stem, roles=["tune"], record=path, record_info=_jsonable(info),
                                                     inputs_check=check, fps_assumed=7.5, units_skipped=len(items) - len(res),
                                                     units=[[sid, key, meta] for sid, key, meta, _, _ in res]))
        del rec, gray, face, K
        _W.clear()


# ------------------------------------------------------------------------------------------------ shared
def batched_gaze(rec, face):
    from dms import system as SY
    model = SY.GazeModel(SY.MODELS["control"], threads=4)
    g = np.full((len(face), 3), np.nan)
    idx = np.flatnonzero(face)
    for s in range(0, len(idx), 4096):
        ii = idx[s:s + 4096]
        g[ii] = model.predict_ray(rec["lm"][ii].astype(np.float64), rec["w"][ii].astype(np.float64), rec["h"][ii].astype(np.float64), batch=4096)
    return g


def sample_check(rec, face, K, gray, n=500):
    """Per-row reference GazeModel calls on a sample of face rows against the batched output (max abs difference)."""
    from dms import system as SY
    model = SY.GazeModel(SY.MODELS["control"], threads=1)
    idx = np.flatnonzero(face)
    rng = np.random.default_rng(0)
    pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
    d = 0.0
    for i in pick:
        g1 = model.predict_ray(rec["lm"][i][None].astype(np.float64), float(rec["w"][i]), float(rec["h"][i]))[0]
        d = max(d, float(np.abs(g1 - gray[i]).max()))
    return dict(rows_checked=int(len(pick)), max_abs_diff_unit_vector=d)


def pool_map(fn, items, workers):
    if workers > 1 and len(items) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            return pool.map(fn, items, chunksize=1)
    return [fn(it) for it in items]


def write(out_dir, name, res, meta):
    keys = res[0][3].keys()
    data = {k: np.concatenate([r[3][k] for r in res]) for k in keys}
    ev, off = [], 0
    for r in res:
        ev += [[e[0] + off] + e[1:] for e in r[4]]
        off += len(r[3]["t"])
    meta["events_columns"] = ["frame", "source", "kind", "cause_or_state", "t", "onset"]
    meta["n_frames"] = int(len(data["t"]))
    meta["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["reference_config"] = "configs/dms_default.json with drowsy_no_blend (no blendshapes), matrix head, record camera"
    np.savez_compressed(os.path.join(out_dir, name + ".npz"), meta=json.dumps(meta), events=json.dumps(ev), **data)
    print(f"wrote {name}: {meta['n_frames']} frames, {len(res)} streams", flush=True)


def _jsonable(o):
    return json.loads(json.dumps(o, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("lbw", "d100"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stems", default=",".join(D100_STEMS))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.commonpath([out, os.path.realpath(REF_ROOT)]) == os.path.realpath(REF_ROOT):
        raise SystemExit("refusing to write inside the reference project")
    os.makedirs(out, exist_ok=True)
    if a.set == "lbw":
        run_lbw(out, a.workers)
    else:
        run_d100(out, a.workers, a.stems.split(","))


if __name__ == "__main__":
    sys.exit(main())
