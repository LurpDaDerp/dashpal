"""Device-path caches (PROTOCOL 4): every dataset still through the host build of the WE2 front end and gaze stage.

The host build (build_we2app/libdpv_host.so, driven by tests/we2app_lib.Sim) is the device C code; the four networks run in
LiteRT (use .venv-models, LiteRT 2.3.0, bit-exact with the gaze golden file). Nothing here has run on the board: every number
from these caches is "host device-path".

Per still (PROTOCOL 4): render the undistorted image through ONE similarity into 640 x 480 (geometry.render), shift minimally if
the face box (1.5 x the float-cache landmark box) leaves the frame, then OP_RESET_TRACKER, OP_SET_ORIENT k = 0,
dpvh_orient_flags(0, 0), dpvh_gaze_rate(EVERY), SET_LENS with K' (+0.5 mpgraph convention), and feed the I420 frame (BT.601
full range, yuv_fast = 1) 3 times, up to 8 while no face is found, at 66.7 ms; keep the last FRAME.

Also per still, for stage swaps: the device gaze stage run on the FLOAT-cache landmarks mapped into the same device frame with
their own landmark ray (dpvh_gaze_run), so float -> device loss splits into landmarks and model quantisation.

A front-end variant is a dict: name, lib (path of the host .so), models (det, lmk, gaze_a, gaze_b .tflite paths), acq (0/1),
feeds, feeds_max. The default is the shipped build. One Sim per process (the harness is a process singleton): parallel by process.

Cache: build_models/gaze/devpath/<variant>/<set>/<subject>.npz, one row per labelled record row of the subject.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G

WT = Path(__file__).resolve().parents[2]
CACHE = WT / "build_models/gaze/devpath"
MODELS = WT / "firmware/we2/models"
SHIPPED = dict(name="shipped", lib=str(WT / "build_we2app/libdpv_host.so"),
               models=dict(det=str(MODELS / "face_detector_dp_a16w8.tflite"), lmk=str(MODELS / "face_landmarks_v2_dp_a16w8.tflite"),
                           gaze_a=str(MODELS / "gaze_A_head.tflite"), gaze_b=str(MODELS / "gaze_B_eye.tflite")),
               acq=1, feeds=3, feeds_max=8, dt_ms=66.7)
MAX_PROCS = 8
SEED = 20261205

_W = {}


# ------------------------------------------------------------------------------------------------ worker
def _interp(path):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                     num_threads=1)
    it.allocate_tensors()
    return it


def _init(variant):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2
    cv2.setNumThreads(1)
    sys.path.insert(0, str(WT))
    if variant.get("harness"):          # the harness (tests/we2app_lib.py) of the commit the library was built from
        sys.path.insert(0, str(variant["harness"]))
    import tests.we2app_lib as WL
    from dms import dp_link as L
    WL.SO = Path(variant["lib"])
    if not WL.SO.exists():
        raise FileNotFoundError(f"{WL.SO}: build it first (make -C firmware/we2/app/dashpal_vision/host lib)")
    WL.build = lambda: None
    s = WL.Sim()
    tmap = {np.int8: WL.T_I8, np.float32: WL.T_F32, np.int16: WL.T_I16}

    def wire(path, net_id):
        it = _interp(path)

        def desc(d):
            sc, zp = d["quantization"]
            return dict(array=np.zeros(d["shape"], d["dtype"]), type=tmap[d["dtype"]], scale=sc, zp=zp, name=d["name"])
        ins = [desc(d) for d in it.get_input_details()]
        outs = [desc(d) for d in it.get_output_details()]
        idx_in = [d["index"] for d in it.get_input_details()]
        idx_out = [d["index"] for d in it.get_output_details()]

        def run():
            for i, k in zip(ins, idx_in):
                it.set_tensor(k, i["array"])
            it.invoke()
            for o, k in zip(outs, idx_out):
                o["array"][...] = it.get_tensor(k)
            return 0
        s.set_net(net_id, ins, outs, run)
    m = variant["models"]
    wire(m["det"], WL.NET_DET)
    wire(m["lmk"], WL.NET_LMK)
    wire(m["gaze_a"], WL.NET_GAZE_A)
    wire(m["gaze_b"], WL.NET_GAZE_B)
    assert s.check_nets() == 0 and s.gaze_init() == 1
    if "f4" in variant:          # F4 two-stage landmark stage ('x lm 192'): R192 parts a, b, h (nets 4-6) and the eye net (7)
        f4 = variant["f4"]
        for key, nid in (("a", 4), ("b", 5), ("h", 6), ("eye", 7)):
            wire(f4[key], nid)
        assert s.lib.dpvh_lm_mode(192) == 0
        s.lib.dpvh_release_early(int(f4.get("fs", 1)))
    s.lib.dpvh_acq_enable(int(variant.get("acq", 1)))
    s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)
    s.lib.dpvh_orient_flags(0, 0)
    s.start()
    s.take()
    host_calls(s, variant.get("host_calls"))
    _W.update(s=s, WL=WL, L=L, variant=variant, data={}, fid=0)


def host_calls(s, calls):
    """Run-time switches of a variant, applied once after start, as tools/hw/inject_face.py host_pre_plan maps the console --pre
    lines: [[fn, [args]], ...] with fn one of dpvh_lm_mode, dpvh_gaze_head, dpvh_track_only, dpvh_track_roi_mode,
    dpvh_release_early, dpvh_fit_every (a refused dpvh_lm_mode / dpvh_gaze_head raises)."""
    import ctypes as C
    if not calls:
        return
    s.lib.dpvh_track_only.argtypes = [C.c_int, C.c_int, C.c_float, C.c_int, C.c_float, C.c_float, C.c_float]
    s.lib.dpvh_track_roi_mode.argtypes = [C.c_int, C.c_void_p]
    for fn, args in calls:
        if fn not in ("dpvh_lm_mode", "dpvh_gaze_head", "dpvh_track_only", "dpvh_track_roi_mode", "dpvh_release_early",
                      "dpvh_fit_every"):
            raise ValueError(f"host call {fn}: not a run-time switch")
        rc = getattr(s.lib, fn)(*args)
        if fn in ("dpvh_lm_mode", "dpvh_gaze_head") and rc != 0:
            raise RuntimeError(f"host call {fn}{tuple(args)} refused (rc {rc})")


def _f32p(a):
    import ctypes as C
    return a.ctypes.data_as(C.POINTER(C.c_float))


def _gaze_last(s):
    feat, a6, R, e3, e, g = (np.zeros(n, np.float32) for n in (392, 6, 9, 3, 3, 3))
    s.lib.dpvh_gaze_last(_f32p(feat), _f32p(a6), _f32p(R), _f32p(e3), _f32p(e), _f32p(g))
    return feat, a6, R, e3, e, g


def _still(job):
    """One still through the host device path. job: dict(set, src, K, dist, sim, lens, lm_dev, ray_fl_dev)."""
    import ctypes as C
    s, WL, L, v = _W["s"], _W["WL"], _W["L"], _W["variant"]
    if job.get("skip"):          # no usable render (IVGaze subject without any scale): counted as no frame
        return dict(feeds=0, face_feed=-1, frame_ok=0)
    t0 = time.perf_counter()
    img = A.read_src(job["set"], job["src"])
    sim = G.Similarity(*job["sim"])
    frame = G.render(img, job["K"], job["dist"], sim)
    buf = WL.i420_from_rgb(frame)
    t_render = time.perf_counter() - t0
    s.send(L.Control(L.OP_RESET_TRACKER))
    s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
    s.send(L.Control(L.OP_SET_LENS, lens=tuple(float(x) for x in job["lens"])))
    s.poll()
    s.take()
    s.lib.dpvh_orient_flags(0, 0)
    s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)
    lens_back = np.array(s.lens(), np.float32)
    last, n, face_at = None, 0, -1
    while True:
        s.frame(buf, G.DEV_W, G.DEV_H, _W["fid"], 1)
        _W["fid"] += 1
        n += 1
        fr = [m for t, _, m in s.take() if t == L.T_FRAME]
        if fr:
            last = fr[-1]
            if face_at < 0 and last.flags & L.FF_FACE:
                face_at = n
        s.advance(v.get("dt_ms", 66.7))
        s.poll()
        has_face = last is not None and (last.flags & L.FF_FACE)
        if n >= v.get("feeds", 3) and (has_face or n >= v.get("feeds_max", 8)):
            break
    out = dict(feeds=n, face_feed=face_at, lens_back=lens_back, t_render=t_render)
    if last is None:
        out["frame_ok"] = 0
        return out
    out["frame_ok"] = 1
    for k in ("flags", "gaze", "ray", "head_R", "head_ypr_deg", "iod_px", "eye_px", "face_box", "lm_box", "det_score", "presence",
              "orient_k", "lid"):
        out[k] = np.asarray(getattr(last, k))
    out["why"] = s.gaze_state()["why"]
    feat, a6, R, e3, e, g = _gaze_last(s)
    ran = bool(last.flags & L.FF_GAZE_RAN)
    nanif = (lambda a: a if ran else np.full_like(a, np.nan))
    out.update(feat=nanif(feat), a6=nanif(a6), R=nanif(R), e3=nanif(e3), e=nanif(e), g_ray=nanif(g))
    out["lm"] = s.landmarks().copy() if last.flags & L.FF_FACE else np.full((478, 3), np.nan, np.float32)
    if "f4" in v and last.flags & L.FF_FACE:      # F4: the mesh's own landmarks before the eye-net merge, and the eye-net ok flags
        lmm, eok = np.zeros((478, 3), np.float32), np.zeros(2, np.uint8)
        s.lib.dpvh_eye_last(None, None, eok.ctypes.data_as(C.POINTER(C.c_uint8)), lmm.ctypes.data_as(C.POINTER(C.c_float)), None)
        out["lm_mesh"], out["eye_ok"] = lmm, eok
    for hd in v.get("reruns", ()):              # the gaze stage re-run on this frame's own inputs with head hd (dpvh_gaze_rerun)
        if not ran:
            break
        f = s.lib.dpvh_gaze_rerun
        f.argtypes = [C.c_uint32, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_uint32), C.POINTER(C.c_float)]
        o4, gz4 = np.zeros(4, np.uint32), np.zeros(3, np.float32)
        rc = f(0, int(hd), G.DEV_W, G.DEV_H, o4.ctypes.data_as(C.POINTER(C.c_uint32)), _f32p(gz4))
        out[f"rr{hd}_rc"], out[f"rr{hd}_valid"], out[f"rr{hd}_why"], out[f"rr{hd}_eyeok"] = rc, int(o4[1]), int(o4[2]), int(o4[3])
        out[f"rr{hd}_gaze"] = gz4 if (rc == 0 and o4[1]) else np.full(3, np.nan, np.float32)
    # stage swap: device gaze stage on the float-cache landmarks in the same device frame, with their own landmark ray
    if job.get("lm_dev") is not None:
        lm = np.ascontiguousarray(job["lm_dev"], np.float32)
        ray = np.ascontiguousarray(job["ray_fl_dev"], np.float32)
        o3 = np.zeros(3, np.uint32)
        gz = np.zeros(3, np.float32)
        s.lib.dpvh_gaze_run(_f32p(lm), G.DEV_W, G.DEV_H, _f32p(ray), o3.ctypes.data_as(C.POINTER(C.c_uint32)), _f32p(gz))
        f2, a2, R2, e32, e2, g2 = _gaze_last(s)
        okr = bool(o3[0])
        nan2 = (lambda a: a if okr else np.full_like(a, np.nan))
        out.update(fl_ran=int(o3[0]), fl_valid=int(o3[1]), fl_why=int(o3[2]), fl_gcam=gz if o3[1] else np.full(3, np.nan, np.float32),
                   fl_feat=nan2(f2), fl_R=nan2(R2), fl_e=nan2(e2), fl_g_ray=nan2(g2))
    out["t_total"] = time.perf_counter() - t0
    return out


# ------------------------------------------------------------------------------------------------ jobs
def iod_similarity(d, i, iod):
    """Far-seat render (PROTOCOL 12.4): one similarity with s = iod / outer-corner distance (undistorted float-cache landmarks;
    without a float face: the annotated eye depth with the 90 mm outer-corner span) and the face centre (landmark-box centre, or
    the projected annotated eye midpoint) on the device principal point. Returns (Similarity, source) or (None, 'none')."""
    K, dist = np.asarray(d["K"][i], np.float64), np.asarray(d["dist"][i], np.float64)
    w, h = int(d["w"][i]), int(d["h"][i])
    lm = d["lm"][i]
    if np.isfinite(lm[:, :2]).all():
        px = G.undistort_px(lm[:, :2].astype(np.float64) * [w, h], K, dist)
        s = iod / float(np.linalg.norm(px[33] - px[263]))
        c = 0.5 * (px.min(0) + px.max(0))
        src = "float_landmarks"
    elif np.isfinite(d["eye_mm"][i]).all():
        Z = float(d["eye_mm"][i][2])
        s = iod / (0.5 * (K[0] + K[1]) * G.EYE_SPAN_MM / Z)
        c = G.project(d["eye_mm"][i][None], K)[0]
        src = "annotated_eye"
    else:
        return None, "none"
    return G.Similarity(s, G.DEV_C_CV[0] - s * c[0], G.DEV_C_CV[1] - s * c[1]), src


def plan_rows(d, i_rows=None, iod=None):
    """Render parameters for each row: similarity (with the face-in-frame shift), SET_LENS tuple, float landmarks in the device frame.
    iod: None = protocol scale (PROTOCOL 4); a number = far-seat render at that outer-corner IOD (iod_similarity)."""
    n = len(d["subject"])
    i_rows = np.arange(n) if i_rows is None else np.asarray(i_rows)
    jobs, meta = [], []
    for i in i_rows:
        K = np.asarray(d["K"][i], np.float64)
        dist = np.asarray(d["dist"][i], np.float64)
        w, h = int(d["w"][i]), int(d["h"][i])
        sim = G.Similarity.for_lens(K)
        if iod is not None:
            sim_i, _ = iod_similarity(d, i, iod)
            sim = sim_i if sim_i is not None else G.Similarity(np.nan, np.nan, np.nan)
        lm = d["lm"][i]
        box_src = "none"
        lm_dev = ray_fl = None
        unplaceable = False
        if np.isfinite(lm[:, :2]).all():
            px = G.undistort_px(lm[:, :2].astype(np.float64) * [w, h], K, dist)
            pts = np.asarray(sim.apply(px), np.float64).reshape(-1, 2)
            if np.isfinite(pts).all(1).any():
                box = G.face_box(pts)
                box_src = "float_landmarks"
            else:                # PROTOCOL erratum (section 9a): no landmark point can be placed -> counted as no face
                box, box_src, unplaceable = None, "unplaceable", True
        elif np.isfinite(d["eye_mm"][i]).all() and d.get("flags", {}).get("ray_policy") != "annot":
            Z = float(d["eye_mm"][i][2])
            c = G.project(d["eye_mm"][i][None], sim.device_K(K))[0]
            box = G.square_box(c, 3.0 * G.DEV_F * G.EYE_SPAN_MM / Z)
            box_src = "annotated_eye"
        else:
            box = None
        dx, dy = G.minimal_shift(box) if box is not None else (0.0, 0.0)
        sim = sim.shifted(dx, dy)
        Kd = sim.device_K(K)
        lens = G.mpg_lens(Kd)
        if box_src == "float_landmarks" and np.isfinite(lens).all():
            lm_dev = G.device_landmarks(lm, w, h, K, dist, sim)
            mid = 0.5 * (lm_dev[33, :2] + lm_dev[263, :2]).astype(np.float64) * [G.DEV_W, G.DEV_H]
            ray_fl = G.mpg_pixel_ray(mid, lens)[0].astype(np.float32)
        jobs.append(dict(set=d["set"], src=str(d["src"][i]), K=K, dist=dist, sim=sim.as_tuple(), lens=lens, lm_dev=lm_dev,
                         ray_fl_dev=ray_fl, skip=unplaceable or not np.isfinite(lens).all()))
        meta.append(dict(sim=sim.as_tuple(), shift=(dx, dy), lens=lens, box_src=box_src))
    return jobs, meta


FIELDS = {"flags": ((), np.uint16), "gaze": ((3,), np.float32), "ray": ((3,), np.float32), "head_R": ((9,), np.float32),
          "head_ypr_deg": ((3,), np.float32), "iod_px": ((), np.float32), "eye_px": ((2,), np.float32), "face_box": ((4,), np.float32),
          "lm_box": ((4,), np.float32), "det_score": ((), np.float32), "presence": ((), np.float32), "orient_k": ((), np.int16),
          "lid": ((2,), np.float32), "why": ((), np.int16), "feat": ((392,), np.float32), "a6": ((6,), np.float32),
          "R": ((9,), np.float32), "e3": ((3,), np.float32), "e": ((3,), np.float32), "g_ray": ((3,), np.float32),
          "lm": ((478, 3), np.float32), "feeds": ((), np.int16), "face_feed": ((), np.int16), "frame_ok": ((), np.int8),
          "lens_back": ((6,), np.float32), "fl_ran": ((), np.int8), "fl_valid": ((), np.int8), "fl_why": ((), np.int16),
          "fl_gcam": ((3,), np.float32), "fl_feat": ((392,), np.float32), "fl_R": ((9,), np.float32), "fl_e": ((3,), np.float32),
          "fl_g_ray": ((3,), np.float32), "t_total": ((), np.float32), "t_render": ((), np.float32)}


# Written only when a still produced them (F4 variants; variants with 'reruns'): older caches keep their layout.
EXTRA_FIELDS = {"lm_mesh": ((478, 3), np.float32), "eye_ok": ((2,), np.uint8)}
for _h in (1, 2, 3):
    EXTRA_FIELDS.update({f"rr{_h}_rc": ((), np.int16), f"rr{_h}_valid": ((), np.int8), f"rr{_h}_why": ((), np.int16),
                         f"rr{_h}_eyeok": ((), np.int8), f"rr{_h}_gaze": ((3,), np.float32)})


def _stack(results):
    n = len(results)
    out = {}
    fields = dict(FIELDS)
    fields.update({k: v for k, v in EXTRA_FIELDS.items() if any(k in r for r in results)})
    for k, (shape, dt) in fields.items():
        fill = np.nan if np.issubdtype(dt, np.floating) else (-1 if k in ("why", "fl_why", "face_feed") or k.endswith(("_rc", "_why"))
                                                              else 0)
        a = np.full((n,) + shape, fill, dt)
        for i, r in enumerate(results):
            if k in r:
                a[i] = np.asarray(r[k]).reshape(shape)
        out[k] = a
    return out


def run_jobs(jobs, variant=SHIPPED, procs=MAX_PROCS, chunksize=8):
    procs = max(1, min(procs, MAX_PROCS))
    if procs == 1:
        if not _W:
            _init(variant)
        return [_still(j) for j in jobs]
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=_init, initargs=(variant,)) as ex:
        return list(ex.map(_still, jobs, chunksize=chunksize))


def float_ray(d, i):
    """The float path's landmark ray for row i in the dataset camera (undistorted; NaN without a float face)."""
    lm = d["lm"][i]
    if not np.isfinite(lm[[33, 263], :2]).all():
        return np.full(3, np.nan)
    return G.landmark_ray(lm, int(d["w"][i]), int(d["h"][i]), d["K"][i], d["dist"][i])


def cache_path(variant_name, set_name, subject):
    return CACHE / variant_name / set_name / f"{subject}.npz"


def run_subject(set_name, subject, variant=SHIPPED, procs=MAX_PROCS, allow_sealed=False, overwrite=False, log=print):
    path = cache_path(variant["name"], set_name, subject)
    if path.exists() and not overwrite:
        log(f"{set_name} {subject}: cached")
        return path
    d = A.load(set_name, [subject], allow_sealed=allow_sealed)
    stride = int(variant.get("stride", 1))
    if stride > 1:
        n0 = len(d["subject"])
        keep = np.arange(0, n0, stride)
        d = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n0 else v) for k, v in d.items()}
    t0 = time.time()
    jobs, meta = plan_rows(d, iod=variant.get("iod"))
    res = run_jobs(jobs, variant, procs)
    out = _stack(res)
    n = len(jobs)
    if d.get("flags", {}).get("ray_policy") == "annot":     # IVGaze: no intrinsics, the annotated ray is the only ray (PROTOCOL 3)
        ray_fl = np.asarray(d["ray_annot"], np.float64)
    else:
        ray_fl = np.array([float_ray(d, i) for i in range(n)], np.float64)
    out.update(subject=d["subject"], unit=d["unit"], camera=d["camera"], row_index=d["row_index"], src=d["src"],
               label=d["label"], label_pub=d["label_pub"], ray_annot=d["ray_annot"], eye_mm=d["eye_mm"], head_R_truth=d["head_R"],
               K=d["K"], ray_float=ray_fl, sim=np.array([m["sim"] for m in meta]), shift=np.array([m["shift"] for m in meta]),
               lens=np.array([m["lens"] for m in meta], np.float32),
               box_src=np.array([m["box_src"] for m in meta]))
    info = dict(set=set_name, subject=subject, variant=variant, rows=n, seconds=round(time.time() - t0, 1), procs=procs,
                label="host device-path", protocol="docs/gaze_eval/PROTOCOL.md section 4", flags=d.get("flags", {}))
    out["meta"] = np.array(json.dumps(info))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    face = (out["flags"] & 1).astype(bool)
    valid = (out["flags"] & 2).astype(bool)
    log(f"{set_name} {subject}: {n} rows, face {face.mean():.3f}, valid {valid.mean():.3f}, {info['seconds']} s")
    return path


def load_cache(variant_name, set_name, subjects):
    parts = [np.load(cache_path(variant_name, set_name, s), allow_pickle=False) for s in subjects]
    keys = [k for k in parts[0].files if k != "meta"]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}
