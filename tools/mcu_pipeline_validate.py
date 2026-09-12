#!/usr/bin/env python3
"""Validate dms/mcu_pipeline.py and the quantized MCU models on Look Both Ways driver frames.

    python tools/mcu_pipeline_validate.py image  [--frames 200]     # IMAGE mode vs the release landmarks (= MediaPipe IMAGE mode)
    python tools/mcu_pipeline_validate.py video  [--frames 50]      # VIDEO (tracking) mode vs mediapipe.tasks FaceLandmarker VIDEO mode
    python tools/mcu_pipeline_validate.py gaze   [--frames 2000] --variant float --variant int8 ...   # end-to-end gaze error per model variant
    python tools/mcu_pipeline_validate.py crops  --frames 300 --out artifacts/calib_crops.npz   # calibration inputs

Every command reads the datasets read-only.  Model variants are named by the suffix of the
files in firmware/xiao_esp32s3_sense/models: "f16" (the original bundle models),
"f32", "int8", "16x8" (or any pair "<det_suffix>+<mesh_suffix>").
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.mcu_pipeline import LiteRtBackend, McuFacePipeline  # noqa: E402

LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")
DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
MODELS = ROOT / "firmware/xiao_esp32s3_sense/models"
TASK = ROOT / "models/face_landmarker.task"
IRIS = np.arange(468, 478)
LBW_FOCAL = 1.1614
SIDE = 800


def model_paths(variant: str) -> tuple[Path, Path]:
    det, _, mesh = variant.partition("+")
    mesh = mesh or det

    def path(stem: str, suffix: str) -> Path:
        return MODELS / (f"{stem}.tflite" if suffix == "f16" else f"{stem}_{suffix}.tflite")

    return path("face_detector", det), path("face_landmarks_detector", mesh)


def make_pipeline(variant: str, border: str = "zero", redetect_every: int | None = None) -> McuFacePipeline:
    det, mesh = model_paths(variant)
    kwargs = {} if redetect_every is None else {"redetect_every": int(redetect_every)}
    return McuFacePipeline(LiteRtBackend(det), LiteRtBackend(mesh), border=border, **kwargs)


def sample_frames(n: int, seed: int = 0, per_session: int | None = None):
    """``[(session, frame_id, release_landmarks, gaze_camera)]`` spread over the sessions."""

    with np.load(DENSE, allow_pickle=False) as z:
        sessions = z["session_ids"]
        fids = z["frame_ids"]
        lm = z["landmarks_direct"]
        gaze = z["gaze_camera"]
    rng = np.random.default_rng(seed)
    uniq = np.unique(sessions)
    k = per_session or max(1, int(np.ceil(n / len(uniq))))
    rows = []
    for s in uniq:
        idx = np.flatnonzero(sessions == s)
        rows.extend(rng.choice(idx, min(k, len(idx)), replace=False).tolist())
    rows = sorted(rng.choice(rows, min(n, len(rows)), replace=False).tolist())
    return [(str(sessions[i]), int(fids[i]), lm[i].astype(np.float64), gaze[i].astype(np.float64)) for i in rows]


def sample_sequences(n: int, seed: int = 0, run_length: int = 80):
    """Consecutive-frame runs (session order, frame order) for tracking-mode validation:
    ``n // run_length`` sessions, one run each, starting at a random offset."""

    with np.load(DENSE, allow_pickle=False) as z:
        sessions = z["session_ids"]
        fids = z["frame_ids"]
        lm = z["landmarks_direct"]
        gaze = z["gaze_camera"]
    rng = np.random.default_rng(seed)
    uniq = list(np.unique(sessions))
    rng.shuffle(uniq)
    rows = []
    for s in uniq[: max(1, n // run_length)]:
        idx = np.flatnonzero(sessions == s)
        idx = idx[np.argsort(fids[idx])]
        start = int(rng.integers(0, max(1, len(idx) - run_length)))
        rows.extend(idx[start: start + run_length].tolist())
    return [(str(sessions[i]), int(fids[i]), lm[i].astype(np.float64), gaze[i].astype(np.float64)) for i in rows]


def load_frame(session: str, frame_id: int) -> np.ndarray:
    import cv2

    img = cv2.imread(str(LBW / session / "face_ims" / f"{frame_id:08d}_face.png"))
    if img is None:
        raise FileNotFoundError(f"{session} {frame_id}")
    return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def px_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.linalg.norm((a[:, :, :2] - b[:, :, :2]) * SIDE, axis=-1)
    di = d[:, IRIS]
    dz = np.abs(a[:, :, 2] - b[:, :, 2]) * SIDE
    return {"all_mean": float(d.mean()), "all_p95": float(np.percentile(d, 95)), "all_max": float(d.max()),
            "iris_mean": float(di.mean()), "iris_p95": float(np.percentile(di, 95)), "iris_max": float(di.max()),
            "z_mean": float(dz.mean()), "frames": int(len(a))}


# ----------------------------------------------------------------------------- image mode
def cmd_image(args) -> None:
    frames = sample_frames(args.frames, args.seed)
    results = {}
    for border in args.border:
        pipe = make_pipeline(args.variant, border)
        mine, ref, missed, t0 = [], [], 0, time.time()
        for session, fid, lm, _ in frames:
            r = pipe.process(load_frame(session, fid), track=False)
            if r.landmarks is None:
                missed += 1
                continue
            mine.append(r.landmarks)
            ref.append(lm)
        stats = px_stats(np.asarray(mine), np.asarray(ref))
        stats["missed"] = missed
        stats["ms_per_frame"] = 1000.0 * (time.time() - t0) / len(frames)
        results[border] = stats
        print(f"border={border}: {json.dumps(stats)}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


# ----------------------------------------------------------------------------- video mode
def cmd_video(args) -> None:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    with np.load(DENSE, allow_pickle=False) as z:
        sessions, fids = z["session_ids"], z["frame_ids"]
    session = args.session or str(np.unique(sessions)[args.seed % len(np.unique(sessions))])
    ids = sorted(int(f) for f in fids[sessions == session])[args.start: args.start + args.frames]
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(TASK)), running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5, min_tracking_confidence=0.5,
        output_face_blendshapes=False, output_facial_transformation_matrixes=False)
    landmarker = vision.FaceLandmarker.create_from_options(options)
    pipe = make_pipeline(args.variant, args.border[0])
    mine, ref, tracked = [], [], 0
    for k, fid in enumerate(ids):
        frame = load_frame(session, fid)
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), int(k * 200))
        r = pipe.process(frame, track=True)
        if not res.face_landmarks or r.landmarks is None:
            continue
        ref.append(np.asarray([(p.x, p.y, p.z) for p in res.face_landmarks[0]]))
        mine.append(r.landmarks)
        tracked += int(r.tracked)
    stats = px_stats(np.asarray(mine), np.asarray(ref))
    stats["tracked_frames"] = tracked
    stats["session"] = session
    print(f"VIDEO mode ({session}, {len(ids)} frames): {json.dumps(stats)}")
    # the same frames through IMAGE mode of both, to show that tracking changes the landmarks by a similar amount
    pipe.reset()
    mine_img = [pipe.process(load_frame(session, f), track=False).landmarks for f in ids]
    keep = [i for i, m in enumerate(mine_img) if m is not None]
    stats2 = px_stats(np.asarray([mine_img[i] for i in keep]), np.asarray([mine[i] for i in keep if i < len(mine)])) if len(keep) == len(mine) else {}
    print(f"tracked vs per-frame-detected (same pipeline): {json.dumps(stats2)}")
    if args.out:
        Path(args.out).write_text(json.dumps({"video": stats, "tracked_vs_image": stats2}, indent=2) + "\n")


# ----------------------------------------------------------------------------- calibration crops
def previous_landmarks() -> dict[tuple[str, int], np.ndarray]:
    """``(session, frame_id) -> release landmarks of the PREVIOUS released frame`` (frame ids step by 3)."""

    with np.load(DENSE, allow_pickle=False) as z:
        sessions, fids, lm = z["session_ids"], z["frame_ids"], z["landmarks_direct"]
    index = {(str(s), int(f)): i for i, (s, f) in enumerate(zip(sessions, fids))}
    out = {}
    for (s, f), i in index.items():
        j = index.get((s, f - 3))
        if j is not None:
            out[(s, f)] = lm[j].astype(np.float64)
    return out


def cmd_crops(args) -> None:
    from dms.mcu_pipeline import DETECTOR_SIZE, letterbox_roi, crop_rotated_rect, landmarks_to_roi

    frames = sample_frames(args.frames, args.seed)
    pipe = make_pipeline("f32", args.border[0])
    prev = previous_landmarks() if args.tracking_fraction > 0 else {}
    rng = np.random.default_rng(args.seed + 1)
    det_in, mesh_in, meta, tracked = [], [], [], 0
    for session, fid, _, _ in frames:
        frame = load_frame(session, fid)
        h, w = frame.shape[:2]
        det_in.append(crop_rotated_rect(frame, letterbox_roi(w, h, DETECTOR_SIZE, DETECTOR_SIZE), DETECTOR_SIZE, DETECTOR_SIZE, pipe.border))
        use_tracking = (session, fid) in prev and rng.random() < args.tracking_fraction
        if use_tracking:
            # the ROI the MCU tracker would use on this frame: derived from the previous frame's landmarks
            roi = landmarks_to_roi(prev[(session, fid)], w, h)
            tracked += 1
        else:
            r = pipe.process(frame, track=False)
            if r.landmarks is None:
                continue
            roi = r.roi
        mesh_in.append(pipe.mesh_crop(frame, roi))
        meta.append((session, fid))
    print(f"mesh crops from tracking ROIs: {tracked} / {len(mesh_in)}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, detector_u8=np.asarray(det_in, dtype=np.uint8), mesh_u8=np.asarray(mesh_in, dtype=np.uint8),
                        sessions=np.asarray([m[0] for m in meta]), frame_ids=np.asarray([m[1] for m in meta]))
    print(f"wrote {out}: detector {len(det_in)} x 128x128, mesh {len(mesh_in)} x 256x256 (uint8)")


# ----------------------------------------------------------------------------- end-to-end gaze
def cmd_gaze(args) -> None:
    from dms.gaze_inputs import camera_context, landmark_validity, row_statistics, weak3d_cloud
    from dms.gaze_model import GazeModel
    from dms.util import angular_distance_deg

    model = GazeModel(tta=False)
    frames = sample_sequences(args.frames, args.seed) if args.tracked else sample_frames(args.frames, args.seed)
    labels = np.asarray([f[3] for f in frames])
    labels /= np.linalg.norm(labels, axis=1, keepdims=True)
    release = np.asarray([f[2] for f in frames])
    # per-session causal statistic is what deployment uses; for a sampled subset we use each
    # session's median over ITS sampled frames (release landmarks) as the statistic
    stat_by_session: dict[str, np.ndarray] = {}
    for s in sorted({f[0] for f in frames}):
        rows = [i for i, f in enumerate(frames) if f[0] == s]
        stats = np.asarray([row_statistics(weak3d_cloud(release[i], SIDE, SIDE)) for i in rows])
        stat_by_session[s] = np.median(stats, axis=0)

    def gaze_errors(landmark_sets: np.ndarray) -> np.ndarray:
        errs = []
        for (session, _, _, _), lm, lab in zip(frames, landmark_sets, labels):
            if lm is None or not np.all(np.isfinite(lm)):
                errs.append(np.nan)
                continue
            cloud = weak3d_cloud(lm, SIDE, SIDE)
            ctx = np.concatenate([camera_context(lm, SIDE, SIDE, LBW_FOCAL), stat_by_session[session] if args.session_stat else model.stats_training_mean])
            g, _ = model.predict(cloud, ctx, landmark_validity(lm))
            errs.append(angular_distance_deg(g, lab))
        return np.asarray(errs)

    table = {}
    e_rel = gaze_errors(release)
    table["release (MediaPipe IMAGE mode)"] = {"gaze_mae": float(np.nanmean(e_rel)), "frames": int(np.isfinite(e_rel).sum())}
    print(f"release landmarks: gaze MAE {np.nanmean(e_rel):.3f} deg over {np.isfinite(e_rel).sum()} frames")
    float_lm = None
    for variant in args.variant:
        pipe = make_pipeline(variant, args.border[0], args.redetect_every)
        t0 = time.time()
        lms = []
        last_session = None
        for session, fid, _, _ in frames:
            if session != last_session:
                pipe.reset()
                last_session = session
            r = pipe.process(load_frame(session, fid), track=bool(args.tracked))
            lms.append(r.landmarks if r.landmarks is not None else np.full((478, 3), np.nan))
        lms = np.asarray(lms)
        ms = 1000.0 * (time.time() - t0) / len(frames)
        e = gaze_errors(lms)
        ok = np.isfinite(lms).all(axis=(1, 2))
        row = {"gaze_mae": float(np.nanmean(e)), "frames": int(np.isfinite(e).sum()), "missed": int((~ok).sum()), "ms_per_frame_host": ms,
               "vs_release": px_stats(lms[ok], release[ok])}
        if variant in ("f32", "f16") and float_lm is None:
            float_lm = lms
        if float_lm is not None and variant not in ("f32", "f16"):
            both = ok & np.isfinite(float_lm).all(axis=(1, 2))
            row["vs_float"] = px_stats(lms[both], float_lm[both])
            # paired gaze error difference against the float pipeline
            e_f = gaze_errors(float_lm)
            row["gaze_mae_paired_delta_vs_float"] = float(np.nanmean(e[both] - e_f[both]))
        table[variant] = row
        print(f"{variant}: {json.dumps(row)}")
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=2) + "\n")


# ----------------------------------------------------------------------------- mesh-only probe
def cmd_mesh(args) -> None:
    """Held-out 256x256 crops (float pipeline ROI) through each listed mesh model against the
    float32 reference: mean / p95 crop-pixel error over the 478 points, the iris points, and
    the agreement of the face-presence sign."""

    held = Path(args.heldout)
    if not held.is_file():
        pipe = make_pipeline("f32", args.border[0])
        crops = []
        for session, fid, _, _ in sample_frames(args.frames, args.seed):
            frame = load_frame(session, fid)
            r = pipe.process(frame, track=False)
            if r.landmarks is not None:
                crops.append(pipe.mesh_crop(frame, r.roi))
        held.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(held, mesh_u8=np.asarray(crops, dtype=np.uint8))
    with np.load(held) as z:
        crops = z["mesh_u8"]
    ref = LiteRtBackend(MODELS / "face_landmarks_detector_f32.tflite")

    def outputs(backend, crop):
        out = backend.run((crop.astype(np.float32) / 255.0)[None])
        lm = [v for v in out.values() if v.size == 478 * 3][0].reshape(478, 3)
        presence = [v for v in out.values() if v.size == 1][0].reshape(-1)[0]
        return lm, float(presence)

    reference = [outputs(ref, c) for c in crops]
    results = {}
    for name in args.models:
        path = MODELS / name if not Path(name).is_file() else Path(name)
        backend = LiteRtBackend(path)
        errs, iris, agree = [], [], 0
        for crop, (lm_ref, p_ref) in zip(crops, reference):
            lm, p = outputs(backend, crop)
            e = np.linalg.norm(lm[:, :2] - lm_ref[:, :2], axis=1)
            errs.append(float(e.mean()))
            iris.append(float(e[468:].mean()))
            agree += int((p > 0) == (p_ref > 0))
        results[name] = {"crop_px_mean": float(np.mean(errs)), "crop_px_p95": float(np.percentile(errs, 95)),
                         "iris_px_mean": float(np.mean(iris)), "presence_agreement": agree / len(crops), "crops": len(crops)}
        print(f"{name:45s} crop-px mean {np.mean(errs):.3f} p95 {np.percentile(errs, 95):.3f} iris {np.mean(iris):.3f} | presence {agree}/{len(crops)}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


# ----------------------------------------------------------------------------- manifest
def model_facts(path: Path) -> dict:
    """Size, digest, op mix (by output type), MACs of CONV/DWCONV, input/output tensors with
    their quantization parameters — everything the firmware needs to know about a .tflite."""

    import hashlib

    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    data = path.read_bytes()
    interp = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interp.allocate_tensors()
    td = {t["index"]: t for t in interp.get_tensor_details()}
    ops: dict[str, int] = {}
    macs = 0
    macs_by_type: dict[str, int] = {}
    for o in interp._get_ops_details():
        out = td[int(o["outputs"][0])]
        key = f"{o['op_name']}[{np.dtype(out['dtype']).name}]"
        ops[key] = ops.get(key, 0) + 1
        if o["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w = td[int(o["inputs"][1])]["shape"]
            oh, ow, oc = int(out["shape"][1]), int(out["shape"][2]), int(out["shape"][3])
            m = oh * ow * oc * int(w[1]) * int(w[2]) * (int(w[3]) if o["op_name"] == "CONV_2D" else 1)
            macs += m
            macs_by_type[key] = macs_by_type.get(key, 0) + m

    def tensor(d):
        q = d["quantization"]
        return {"name": d["name"], "shape": [int(v) for v in d["shape"]], "dtype": np.dtype(d["dtype"]).name,
                "scale": float(q[0]), "zero_point": int(q[1])}

    return {"file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "ops": ops,
            "macs": macs, "macs_by_op": macs_by_type, "inputs": [tensor(d) for d in interp.get_input_details()],
            "outputs": [tensor(d) for d in interp.get_output_details()], "tensors": len(td)}


def cmd_manifest(args) -> None:
    manifest = {"pipeline": {
        "detector_input": "128x128x3, letterboxed frame (keep aspect, zero padding), int8 = pixel - 128 (float range [-1, 1])",
        "mesh_input": "256x256x3, rotated square ROI crop (zero padding), int8 = pixel - 128 (float range [0, 1])",
        "anchors": "896 SSD anchors: strides 8,16,16,16; 16x16x2 + 8x8x6; fixed size 1; centre offset 0.5",
        "decode": "x/y/w/h scale 128, 6 keypoints, reverse_output_order, sigmoid score clipped at +-100, min score 0.5",
        "nms": "weighted, IoU 0.3", "roi": "box centre/size, rotation eye0->eye1 (target 0), square_long, scale 1.5",
        "tracking_roi": "landmark bbox, rotation landmark 33->263, square_long, scale 1.5; redetect when presence < 0.5",
        "mesh_outputs": "1434 = 478 x (x, y, z) in crop pixels (/256), presence logit, tongue score",
        "reference": "dms/mcu_pipeline.py (verified against MediaPipe 0.10.35 IMAGE mode: 0.013 px mean on 800 px frames)",
    }, "models": {}}
    for name in args.models:
        path = MODELS / name
        if path.is_file():
            manifest["models"][name] = model_facts(path)
    for label, jpath in (("image_parity", "artifacts/mcu_image_parity.json"), ("video_parity", "artifacts/mcu_video_parity.json"),
                         ("gaze_validation", "artifacts/mcu_gaze_validation.json"), ("quantization", None)):
        if jpath and (ROOT / jpath).is_file():
            manifest[label] = json.loads((ROOT / jpath).read_text())
    quant = {}
    for name in args.models:
        q = (MODELS / name).with_suffix(".quant.json")
        if q.is_file():
            quant[name] = json.loads(q.read_text())
    manifest["quantization"] = quant
    out = MODELS / "mcu_models_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    for name, facts in manifest["models"].items():
        print(f"{name}: {facts['bytes']:,} bytes, {facts['macs'] / 1e6:.1f} M MACs, ops {facts['ops']}")
    print(f"wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pmesh = sub.add_parser("mesh")
    pmesh.set_defaults(fn=cmd_mesh)
    pmesh.add_argument("--models", nargs="+", default=["face_landmarks_detector.tflite", "face_landmarks_detector_int8.tflite"])
    pmesh.add_argument("--heldout", default="artifacts/heldout_crops.npz")
    pmesh.add_argument("--frames", type=int, default=64)
    pmesh.add_argument("--seed", type=int, default=11)
    pmesh.add_argument("--border", nargs="+", default=["zero"])
    pmesh.add_argument("--out", type=str, default="")
    pm = sub.add_parser("manifest")
    pm.set_defaults(fn=cmd_manifest)
    pm.add_argument("--models", nargs="+", default=["face_detector.tflite", "face_landmarks_detector.tflite", "face_detector_int8.tflite", "face_landmarks_detector_int8.tflite"])
    for name, fn in (("image", cmd_image), ("video", cmd_video), ("crops", cmd_crops), ("gaze", cmd_gaze)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--frames", type=int, default={"image": 200, "video": 50, "crops": 300, "gaze": 2000}[name])
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--border", nargs="+", default=["zero"])
        p.add_argument("--variant", action="append" if name == "gaze" else None, default=None if name == "gaze" else "f16")
        p.add_argument("--out", type=str, default="")
        if name == "video":
            p.add_argument("--session", type=str, default="")
            p.add_argument("--start", type=int, default=0)
        if name == "crops":
            p.add_argument("--tracking-fraction", type=float, default=0.0, help="share of mesh crops taken from the previous frame's landmark ROI (the tracking path)")
        if name == "gaze":
            p.add_argument("--session-stat", action="store_true", help="per-session median statistic instead of the training mean")
            p.add_argument("--tracked", action="store_true", help="consecutive-frame runs through the tracking ROI (VIDEO-mode path) instead of per-frame detection")
            p.add_argument("--redetect-every", type=int, default=None, help="tracking: re-run the detector every K frames (0 = never; default = the pipeline's REDETECT_EVERY)")
    args = parser.parse_args()
    if args.cmd == "gaze" and not args.variant:
        args.variant = ["f32", "int8"]
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
