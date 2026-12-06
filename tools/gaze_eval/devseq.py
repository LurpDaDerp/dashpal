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
Variant: --variant c (the shipped build) or f4 (R192 parts a / b / h + E64m, early release; --eye-net to choose the eye net).
Writes build_models/gaze/devseq/<variant>/<stream>.npz.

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


def plan(name, classes=("Look_Down", "Drive_Safe_heldout")):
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
    lbw = name == "lbw_tune"
    Klbw = A.lbw_K() if lbw else None
    keep_seg = None
    if not lbw:
        keep_seg = {u[0]: {sg["seg"] for sg in u[2]["segs"] if sg["seg"] == 0 or sg["cls"] in classes} for u in meta["units"]}
    seqs = []
    for s in np.unique(sid):
        idx = np.flatnonzero((sid == s) & (kind >= 0))
        if keep_seg is not None:
            idx = idx[np.isin(seg[idx], list(keep_seg[int(s)]))]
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


def run(streams, var, procs=8, classes=("Look_Down", "Drive_Safe_heldout"), limit_seq=0, limit_frames=0):
    od = OUT / var["name"]
    od.mkdir(parents=True, exist_ok=True)
    for name in streams:
        seqs = plan(name, classes)
        if limit_seq:
            seqs = seqs[:limit_seq]
        if limit_frames:
            for q in seqs:
                for key in ("frames", "src", "t"):
                    q[key] = q[key][:limit_frames]
                q["resets"] = [x for x in q["resets"] if x < limit_frames]
        with np.load(STREAMS / f"{name}.npz", allow_pickle=False) as st:
            n_all = len(st["t"])
        res = {k: np.full((n_all,) + shp, fill, dt) for k, (shp, dt, fill) in FIELDS.items()}
        t0 = time.time()

        def put(item):  # fill each sequence's result as it arrives; never hold all of them at once
            _, frames, o = item
            for k in FIELDS:
                res[k][frames] = o[k]

        if procs <= 1:
            DP._init(var)
            for q in seqs:
                put(_sequence(q))
        else:
            with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=DP._init, initargs=(var,)) as ex:
                for item in ex.map(_sequence, seqs, chunksize=1):
                    put(item)
        info = dict(stream=name, variant=var, sequences=len(seqs), frames_run=int(res["ran"].sum()), seconds=round(time.time() - t0, 1),
                    face_share=float((res["flags"][res["ran"] == 1] & 1).astype(bool).mean()) if res["ran"].any() else None,
                    classes=list(classes), label="host device-path, sequence mode", doc=__doc__.split("\n")[0])
        final = od / f"{name}{'_test' if (limit_seq or limit_frames) else ''}.npz"
        tmp = final.with_name(final.stem + ".tmp.npz")
        np.savez_compressed(tmp, meta=json.dumps(info), **res)
        os.replace(tmp, final)  # atomic: a crash never leaves a half-written result under the final name
        del res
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
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    run(a.streams.split(","), variant(a.variant, a.eye_net), a.procs, tuple(a.classes.split(",")), a.limit_seq, a.limit_frames)


if __name__ == "__main__":
    main()
