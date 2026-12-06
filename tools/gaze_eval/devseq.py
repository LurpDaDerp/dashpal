"""Device-path SEQUENCE mode on the engine replay streams (G5 reduced device replay). Label: host device-path.

Unlike devpath.py (PROTOCOL 4: every still alone, tracker reset, 3-8 feeds of the same image), a sequence is fed as the firmware
sees video: OP_RESET_TRACKER once at the sequence start (and at each 100-Driver clip segment start: a different video), then every
observed frame ONCE, in stream order, the clock advanced by the stream's own time steps (LBW: the labelled 5 Hz frames on the
15 Hz index, unlabelled slots advance the clock without a frame; 100-Driver: 7.5 Hz assumed). So the tracker's ROI history,
acquisition and loss behave as on the board (F1 tracking).

Render: one similarity per sequence (devpath's protocol scale, Similarity.for_lens(K), shifted minimally so the median float
face box of the sequence is in frame), the same SET_LENS for the whole sequence. Cameras: LBW the refitted LBW lens
(adapters.lbw_K, as the LBW device caches); 100-Driver the record's camera (bench sealed_runtime.cameras: record K or the
nominal fx = fy = w), no distortion.

Frames: build_engine/g5/rows_<stream>.npz (tools/engine_stream_rows_ref.py: image source of every observed frame). Sets: LBW tune
drives (all 78,030 face frames and every other observed frame) and 100-Driver tune units with the Drive_Safe prefix plus the
chosen clip classes (default Look_Down and the held-out Drive_Safe clip). Never sealed (tune roles only).

Per stream frame (NaN / 0 where not run): the FRAME fields, the merged landmarks (lm: after the eye-net merge in F4 mode) and, in
F4 mode, the mesh's own landmarks before the merge (lm_mesh, dpvh_eye_last) and the eye-net ok flags.
Board frame period: --period-ms P keeps, per clip segment, the newest stream frame at or before each tick (e.g. 196 for
today's C at 5.1 fps); the clock still advances by the real time between kept frames. --lib: another host library (production commit).
Variant: --variant c (the shipped build) or f4 (R192 parts a / b / h + E64m, early release; --eye-net to choose the eye net).
Writes build_models/gaze/devseq/<variant>/<stream>.npz: rows = the planned frames only ('frame' = stream frame index),
merged from per-sequence shards in <stream>_shards/ (a rerun resumes: existing shards are kept).

  .venv-models/bin/python -B -m tools.gaze_eval.devseq --variant f4 --streams lbw_tune,d100_tune_Day_Cam1 [--procs 8]
  ... --limit-seq 1 --limit-frames 40     (smoke test)
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tools.gaze_eval import devpath as DP
from tools.gaze_eval import geometry as G

WT = DP.WT
G5 = WT / "build_engine" / "g5"
STREAMS = WT / "build_engine" / "streams"
OUT = WT / "build_models/gaze/devseq"
D100_ROOT = Path("/mnt/c/gaze-datasets/deploy/100driver")
F4 = dict(a="build_models/student/export/parts/R192_float_a16w8_a.tflite", b="build_models/student/export/parts/R192_float_a16w8_b.tflite",
          h="build_models/student/export/parts/R192_float_a16w8_h.tflite", eye="build_models/eye/train/E64m/E64m_a16w8_minmax.tflite", fs=1)
F4_LIB = WT / "build_models/gaze/devpath/pool_k_f4/lib/libdpv_host_1ce85c302906.so"
FIELDS = {"flags": ((), np.uint16, 0), "gaze": ((3,), np.float32, np.nan), "ray": ((3,), np.float32, np.nan),
          "head_R": ((9,), np.float32, np.nan), "lid": ((2,), np.float32, np.nan), "eye_px": ((2,), np.float32, np.nan),
          "iod_px": ((), np.float32, np.nan), "face_box": ((4,), np.float32, np.nan), "lm_box": ((4,), np.float32, np.nan),
          "lm": ((478, 3), np.float32, np.nan), "lm_mesh": ((478, 3), np.float32, np.nan), "eye_ok": ((2,), np.uint8, 0),
          "ran": ((), np.uint8, 0)}


def variant(name, eye_net=None):
    if name == "c":
        return dict(DP.SHIPPED, name="seq_c")
    v = dict(DP.SHIPPED, name="seq_f4", lib=str(F4_LIB), f4={k: (str(WT / p) if isinstance(p, str) else p) for k, p in F4.items()})
    if eye_net:
        v["f4"]["eye"] = str(Path(eye_net).resolve())
        v["name"] = "seq_f4_" + Path(eye_net).stem
    return v


# ------------------------------------------------------------------------------------------------ plan
def _seq_render(lm_list, K):
    """One similarity for a sequence: protocol scale, minimal shift of the median float face box (device frame)."""
    sim = G.Similarity.for_lens(K)
    boxes = []
    for lm, w, h in lm_list:
        px = G.undistort_px(lm[:, :2].astype(np.float64) * [w, h], K, np.zeros(5))
        pts = np.asarray(sim.apply(px), np.float64).reshape(-1, 2)
        if np.isfinite(pts).all():
            boxes.append(G.face_box(pts))
    if boxes:
        dx, dy = G.minimal_shift(np.median(np.asarray(boxes, np.float64), 0))
        sim = sim.shifted(dx, dy)
    return sim


def plan(name, classes=("Look_Down", "Drive_Safe_heldout"), period_ms=0.0):
    """Sequences of one stream file: list of dict(frames=[stream frame index], src, t, resets, K, sim, lens)."""
    from tools.gaze_eval import adapters as A
    # Read every array ONCE: indexing a lazy np.load(npz) archive (r["lm"][i]) decompresses the whole array on every access,
    # and a row taken from it is a view that pins that full copy (the 2026-12-06 out-of-memory crashes: 43 and 53 GB).
    with np.load(STREAMS / f"{name}.npz", allow_pickle=False) as st:
        kind, t, sid, seg = st["kind"], st["t"], st["stream"], st["seg"]
        meta = json.loads(str(st["meta"]))
    with np.load(G5 / f"rows_{name}.npz", allow_pickle=False) as r:
        fpos, lm_all, w_all, h_all = r["face_pos"], r["lm"], r["w"], r["h"]
        src_frame, K_frame = r["src_frame"], r["K_frame"]
    lbw = name.startswith("lbw")          # lbw_tune, or a sealed LBW stream (--streams-dir / --rows-dir: sealed_e1.py lbwseq)
    Klbw = A.lbw_K() if lbw else None
    keep_seg = None
    if not lbw:
        keep_seg = {u[0]: {sg["seg"] for sg in u[2]["segs"] if sg["seg"] == 0 or sg["cls"] in classes} for u in meta["units"]}
    seqs = []
    for s in np.unique(sid):
        idx = np.flatnonzero((sid == s) & (kind >= 0))
        if keep_seg is not None:
            idx = idx[np.isin(seg[idx], list(keep_seg[int(s)]))]
        if period_ms > 0 and len(idx):
            # board frame period: per clip segment, the newest stream frame at or before each tick t0 + k * period
            keep = []
            for g in np.unique(seg[idx]):
                ii = idx[seg[idx] == g]
                ts = t[ii]
                ticks = np.arange(ts[0], ts[-1] + 1e-9, period_ms / 1000.0)
                keep.append(ii[np.unique(np.searchsorted(ts, ticks + 1e-9, "right") - 1)])
            idx = np.concatenate(keep)
        if not len(idx):
            continue
        K = np.array(Klbw if lbw else K_frame[idx[0]], np.float64)
        lm_list = [(lm_all[fpos[i]].copy(), float(w_all[fpos[i]]), float(h_all[fpos[i]])) for i in idx[::10] if fpos[i] >= 0]
        sim = _seq_render(lm_list, K)
        del lm_list
        src = [str(src_frame[i]).split("#")[0] if lbw else str(D100_ROOT / str(src_frame[i])) for i in idx]
        resets = [0] + [k for k in range(1, len(idx)) if seg[idx[k]] != seg[idx[k - 1]]]
        seqs.append(dict(stream=name, sid=int(s), frames=idx.tolist(), src=src, t=t[idx].tolist(), resets=resets, K=K.tolist(),
                         sim=sim.as_tuple(), lens=list(map(float, G.mpg_lens(sim.device_K(K))))))
    return seqs


# ------------------------------------------------------------------------------------------------ worker
def _sequence(job):
    import cv2
    s, WL, L, v = DP._W["s"], DP._W["WL"], DP._W["L"], DP._W["variant"]
    f4 = "f4" in v
    K, sim, lens = np.asarray(job["K"]), G.Similarity(*job["sim"]), tuple(job["lens"])
    n = len(job["frames"])
    out = {k: np.full((n,) + shp, fill, dt) for k, (shp, dt, fill) in FIELDS.items()}
    resets = set(job["resets"])
    t0 = time.perf_counter()
    for k in range(n):
        if k in resets:
            s.send(L.Control(L.OP_RESET_TRACKER))
            s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
            s.send(L.Control(L.OP_SET_LENS, lens=lens))
            s.poll()
            s.take()
            s.lib.dpvh_orient_flags(0, 0)
            s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)
        bgr = cv2.imread(job["src"][k], cv2.IMREAD_COLOR)
        if bgr is not None:
            frame = G.render(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, np.zeros(5), sim)
            s.frame(WL.i420_from_rgb(frame), G.DEV_W, G.DEV_H, DP._W["fid"], 1)
            DP._W["fid"] += 1
            fr = [m for tt, _, m in s.take() if tt == L.T_FRAME]
            if fr:
                last = fr[-1]
                out["ran"][k] = 1
                for key in ("flags", "gaze", "ray", "head_R", "lid", "eye_px", "iod_px", "face_box", "lm_box"):
                    out[key][k] = np.asarray(getattr(last, key)).reshape(FIELDS[key][0])
                if last.flags & L.FF_FACE:
                    out["lm"][k] = s.landmarks()
                    if f4:
                        lm_mesh = np.zeros((478, 3), np.float32)
                        ok = np.zeros(2, np.uint8)
                        s.lib.dpvh_eye_last(None, None, ok.ctypes.data_as(C.POINTER(C.c_uint8)),
                                            lm_mesh.ctypes.data_as(C.POINTER(C.c_float)), None)
                        out["lm_mesh"][k], out["eye_ok"][k] = lm_mesh, ok
        dt = (job["t"][k + 1] - job["t"][k]) * 1000.0 if k + 1 < n else 66.7
        s.advance(max(dt, 1.0))
        s.poll()
    out["seconds"] = time.perf_counter() - t0
    return job["stream"], job["frames"], out


def _shard_job(job):
    """Run one sequence and write its shard atomically (resume: a shard that exists is complete); return only a summary."""
    out_path = Path(job["shard"])
    _, frames, o = _sequence(job)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp, frames=np.asarray(frames, np.int64), sid=np.int64(job["sid"]), seconds=np.float64(o.pop("seconds")), **o)
    os.replace(tmp, out_path)
    return job["sid"], len(frames), int(o["ran"].sum())


def shard_ok(q):
    """A shard counts as done only if it loads, every field has one row per planned frame, its frames equal the plan's and its
    sequence id (stored, or the s<sid> file name for shards written before the id was stored) is the planned one."""
    path = Path(q["shard"])
    if not path.exists() or path.stem != f"s{q['sid']}":
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if "sid" in z.files and int(z["sid"]) != int(q["sid"]):
                return False
            if z["frames"].tolist() != list(q["frames"]):
                return False
            return all(k in z.files and len(z[k]) == len(q["frames"]) for k in FIELDS)
    except Exception:          # unreadable / truncated file: run the sequence again
        return False


def merge(name, od, seqs, n_all, info):
    """Compact result of one stream: rows = the planned frames only (frame = stream frame index), filled shard by shard.
    Refuses (SystemExit) unless every planned sequence has a valid shard: never assemble from a partial set."""
    good = [q for q in seqs if shard_ok(q)]
    print(json.dumps(dict(stream=name, shards_planned=len(seqs), shards_present=len(good))), flush=True)
    if len(good) != len(seqs):
        missing = sorted(int(q["sid"]) for q in seqs if not shard_ok(q))
        raise SystemExit(f"{name}: {len(seqs) - len(good)} of {len(seqs)} planned shards missing or invalid (sid {missing[:20]}): not merged")
    frames = np.concatenate([np.asarray(q["frames"], np.int64) for q in seqs]) if seqs else np.zeros(0, np.int64)
    order = np.argsort(frames, kind="stable")
    frames = frames[order]
    assert len(np.unique(frames)) == len(frames), f"{name}: a stream frame is in two sequences"
    pos = {int(f): i for i, f in enumerate(frames)}
    res = {k: np.full((len(frames),) + shp, fill, dt) for k, (shp, dt, fill) in FIELDS.items()}
    secs = 0.0
    for q in seqs:
        with np.load(q["shard"], allow_pickle=False) as z:
            fr = z["frames"]
            assert fr.tolist() == list(q["frames"]), f"{q['shard']}: frames differ from the plan"
            idx = np.fromiter((pos[int(f)] for f in fr), np.int64, len(fr))
            for k in FIELDS:
                res[k][idx] = z[k]
            secs += float(z["seconds"])
    info = dict(info, frames_planned=int(len(frames)), frames_run=int(res["ran"].sum()), n_all=int(n_all), worker_seconds=round(secs, 1),
                face_share=float((res["flags"][res["ran"] == 1] & 1).astype(bool).mean()) if res["ran"].any() else None)
    final = od / f"{name}{'_test' if info.get('test') else ''}.npz"
    tmp = final.with_name(final.stem + ".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(info), frame=frames, **res)
    os.replace(tmp, final)  # atomic: a crash never leaves a half-written result under the final name
    return info


def run(streams, var, procs=8, classes=("Look_Down", "Drive_Safe_heldout"), limit_seq=0, limit_frames=0, period_ms=0.0):
    """Each sequence is written to its own shard (<variant>/<stream>[_test]_shards/s<sid>.npz) by the worker that ran it; a rerun
    skips shards that exist (resume after a crash). The parent never holds full-stream arrays; merge() then writes the compact
    stream file (planned frames only, 'frame' = stream frame index)."""
    od = OUT / var["name"]
    od.mkdir(parents=True, exist_ok=True)
    test = bool(limit_seq or limit_frames)
    for name in streams:
        seqs = plan(name, classes, period_ms)
        if limit_seq:
            seqs = seqs[:limit_seq]
        if limit_frames:
            for q in seqs:
                for key in ("frames", "src", "t"):
                    q[key] = q[key][:limit_frames]
                q["resets"] = [x for x in q["resets"] if x < limit_frames]
        sd = od / f"{name}{'_test' if test else ''}_shards"
        sd.mkdir(exist_ok=True)
        tag = json.dumps(dict(classes=list(classes), limit_seq=limit_seq, limit_frames=limit_frames, variant=var), sort_keys=True)
        tag_p = sd / "plan.json"
        if tag_p.exists() and tag_p.read_text() != tag:
            raise SystemExit(f"{sd}: shards were made with another plan; move them away first")
        tag_p.write_text(tag)
        for q in seqs:
            q["shard"] = str(sd / f"s{q['sid']}.npz")
        todo = [q for q in seqs if not shard_ok(q)]
        todo.sort(key=lambda q: -len(q["frames"]))           # longest first: shorter tail at the end of the pool
        with np.load(STREAMS / f"{name}.npz", allow_pickle=False) as st:
            n_all = len(st["t"])
        t0 = time.time()
        done = 0
        if todo:
            if procs <= 1:
                DP._init(var)
                for q in todo:
                    _shard_job(q)
                    done += 1
            else:
                with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=DP._init, initargs=(var,)) as ex:
                    for sid, n, nr in ex.map(_shard_job, todo, chunksize=1):
                        done += 1
                        print(json.dumps(dict(stream=name, sid=sid, frames=n, ran=nr, done=done, of=len(todo),
                                              t=round(time.time() - t0, 1))), flush=True)
        info = dict(stream=name, variant=var, sequences=len(seqs), shards_run_now=len(todo), seconds=round(time.time() - t0, 1),
                    classes=list(classes), period_ms=period_ms, test=test, label="host device-path, sequence mode", doc=__doc__.split("\n")[0])
        info = merge(name, od, seqs, n_all, info)
        print(json.dumps({k: v for k, v in info.items() if k != "variant"}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("c", "f4"), default="f4")
    ap.add_argument("--eye-net", default=None)
    ap.add_argument("--streams", default="lbw_tune")
    ap.add_argument("--classes", default="Look_Down,Drive_Safe_heldout")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit-seq", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--lib", default=None, help="host library to use instead of the variant's (e.g. a build of the production commit)")
    ap.add_argument("--harness", default=None, help="directory holding tests/we2app_lib.py of the commit --lib was built from")
    ap.add_argument("--period-ms", type=float, default=0.0,
                    help="board frame period: keep, per clip segment, the newest stream frame at or before each tick (0 = every frame)")
    ap.add_argument("--suffix", default="", help="output directory <variant name>_<suffix> (another class set beside an existing run)")
    ap.add_argument("--streams-dir", default=None, help="directory of the <stream>.npz frame index (default build_engine/streams)")
    ap.add_argument("--rows-dir", default=None, help="directory of rows_<stream>.npz (default build_engine/g5)")
    a = ap.parse_args()
    global STREAMS, G5
    if a.streams_dir:
        STREAMS = Path(a.streams_dir).resolve()
    if a.rows_dir:
        G5 = Path(a.rows_dir).resolve()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    v = variant(a.variant, a.eye_net)
    if a.lib:
        v["lib"] = str(Path(a.lib).resolve())
    if a.harness:
        v["harness"] = str(Path(a.harness).resolve())
    if a.suffix:
        v["name"] = f"{v['name']}_{a.suffix}"
    run(a.streams.split(","), v, a.procs, tuple(a.classes.split(",")), a.limit_seq, a.limit_frames, a.period_ms)


if __name__ == "__main__":
    main()
