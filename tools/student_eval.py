#!/usr/bin/env python3
"""End-to-end accuracy of the compact on-device pipeline on held-out Look Both Ways drivers.

For each sampled frame of the held-out subjects (tools/student_data.HELDOUT_LBW):
  * the frame is shrunk so the face is as large as the XIAO's VGA camera sees it at the mount
    (tracking-ROI side --roi-px) and quantized to RGB565 like the OV3660 frame;
  * the firmware's algorithms (dms/compact_pipeline.py, bit-identical to main/glue/mp_compact.c):
    the face crop -> the int8 face model (LiteRT) -> landmarks; the two eye crops from those
    landmarks -> the int8 eye model -> the eye points replace the face model's;
  * landmarks -> dms.gaze_inputs -> the gaze network(s) -> angular error against the LBW label.
Compared on the same frames: the teacher landmarks (MediaPipe mesh, mirror-averaged), the release
landmarks (MediaPipe task graph) and, with --mcu, the shipped MCU pipeline (int8 BlazeFace + int8
mesh on the full frame).  ROI: from the teacher landmarks of the frame (default) or tracked from
the pipeline's own previous output on consecutive frames (--runs N: N runs of 40 frames).

    python tools/student_eval.py --face runs/lm_a --eye runs/eye_b --gaze-checkpoint gaze/gh_s475.pt --frames 1500 --out eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dms import compact_pipeline as cp  # noqa: E402

LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")
TEACHER = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/module1/lbw_dense_mesh15_track.npz")
RELEASE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
RESEARCH = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct")
SIDE = 800
LBW_FOCAL = 1.1614
EYE_LIDS = list(cp.LEFT_EYE_IDX[:16]) + list(cp.RIGHT_EYE_IDX[:16])
BROWS = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107, 276, 283, 282, 295, 285, 300, 293, 334, 296, 336]


def head_and_eyes(L: np.ndarray) -> np.ndarray:
    """Per frame (yaw, pitch, roll, EAR right, EAR left) the engine derives from the landmarks
    (dms.features.extract: head pose by Procrustes on the weak-3D cloud, eye aspect ratios)."""
    from dms.face_geometry import head_rotation
    from dms.features import head_angles
    from dms.gaze_inputs import eye_aspect_ratios, weak3d_cloud
    out = np.full((len(L), 5), np.nan)
    for k, lm in enumerate(L):
        if not np.isfinite(lm).all():
            continue
        c = weak3d_cloud(lm, SIDE, SIDE)
        out[k, :3] = head_angles(head_rotation(c))
        out[k, 3:] = eye_aspect_ratios(c)
    return out


class TfliteRegressor:
    """An int8 compact model: s2d int8 input -> de-quantized, de-normalized outputs."""

    def __init__(self, run_dir: Path, name: str):
        import torch
        from ai_edge_litert.interpreter import Interpreter

        self.it = Interpreter(model_path=str(run_dir / name))
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        n = torch.load(run_dir / "norm.pt", map_location="cpu", weights_only=True)
        self.mean = n["mean"].numpy().astype(np.float64)
        self.std = n["std"].numpy().astype(np.float64)
        self.scale, self.zp = self.out["quantization"]
        self.s2d = int(round(math.sqrt(int(self.inp["shape"][3]) / 3)))   # input (h / s2d, w / s2d, 3 s2d^2)
        self.size = int(self.inp["shape"][1]) * self.s2d                    # the crop's height (the face crop is square)

    def run(self, x: np.ndarray) -> np.ndarray:
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        y = (self.it.get_tensor(self.out["index"]).reshape(-1).astype(np.float64) - self.zp) * self.scale
        k = len(self.mean)
        out = y[:k] * self.std + self.mean
        return np.concatenate([out, y[k:]])


class CompactPipeline:
    def __init__(self, face_dir: Path, eye_dir: Path | None):
        self.face = TfliteRegressor(face_dir, "face_landmarks_compact.tflite")
        self.eye = TfliteRegressor(eye_dir, "eye_landmarks_compact.tflite") if eye_dir else None

    def __call__(self, frame: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray | None, float]:
        """frame (RGB, the device's resolution), the landmarks that place the face ROI -> normalized landmarks, presence."""
        h, w = frame.shape[:2]
        r = cp.face_rect(ref, w, h)
        fs = self.face.size
        y = self.face.run(cp.space_to_depth_int8(cp.crop(frame, r, fs, fs), self.face.s2d))
        presence = 1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, y[-1]))))
        if presence < 0.5:
            return None, presence
        lm = cp.project_face(y[:-1].reshape(478, 3), r, w, h, fs)
        if self.eye is not None:
            rects = cp.eye_rects(lm, w, h)
            eyes = [self.eye.run(cp.space_to_depth_int8(cp.crop(frame, er, cp.EYE_W, cp.EYE_H), self.eye.s2d)).reshape(21, 2) for er in rects]
            lm = cp.merge_eyes(lm, eyes, rects, w, h)
        return lm, presence


class GazeNets:
    def __init__(self, checkpoints: list[Path]):
        from dms.gaze_model import GazeModel

        self.onnx = GazeModel(tta=False)
        self.compact = {}
        if checkpoints:
            import torch

            sys.path.insert(0, str(RESEARCH))
            from gaze_direct.model import DirectGazeNet

            for ck_path in checkpoints:
                ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                m = DirectGazeNet(ck["model_config"])
                m.load_state_dict(ck["model"])
                m.eval()
                self.compact[ck_path.stem] = m

    def predict_all(self, lms: np.ndarray, stat_by_row: np.ndarray) -> dict[str, np.ndarray]:
        import torch

        from dms.gaze_inputs import camera_context, landmark_validity, weak3d_cloud

        ok = np.isfinite(lms).all(axis=(1, 2))
        res = {name: np.full((len(lms), 3), np.nan) for name in ["promoted"] + list(self.compact)}
        clouds, ctxs, vals, rows = [], [], [], []
        for i in np.flatnonzero(ok):
            cloud = weak3d_cloud(lms[i], SIDE, SIDE)
            ctx = np.concatenate([camera_context(lms[i], SIDE, SIDE, LBW_FOCAL), stat_by_row[i]])
            val = landmark_validity(lms[i])
            g, _ = self.onnx.predict(cloud, ctx, val)
            res["promoted"][i] = g
            clouds.append(cloud); ctxs.append(ctx); vals.append(val); rows.append(i)
        if self.compact and rows:
            c = torch.as_tensor(np.asarray(clouds), dtype=torch.float32)
            x = torch.as_tensor(np.asarray(ctxs), dtype=torch.float32)
            v = torch.as_tensor(np.asarray(vals), dtype=torch.float32)
            for name, m in self.compact.items():
                with torch.no_grad():
                    res[name][rows] = m(c, x, v)["gaze"].numpy()
        return res


def angular(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--face", type=Path, required=True, help="face model run directory (face_landmarks_compact.tflite, norm.pt)")
    ap.add_argument("--eye", type=Path, default=None, help="eye model run directory (eye_landmarks_compact.tflite, norm.pt)")
    ap.add_argument("--gaze-checkpoint", type=Path, action="append", default=[])
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--runs", type=int, default=0, help="tracked mode: N consecutive runs of 40 frames")
    ap.add_argument("--roi-px", type=float, default=270.0, help="tracking-ROI side in the device frame (VGA face at the mount: ~250-300)")
    ap.add_argument("--mcu", action="store_true", help="also run the shipped int8 BlazeFace + mesh pipeline (slow)")
    ap.add_argument("--ablate", action="store_true", help="per landmark group: the teacher set with that group from the compact pipeline")
    ap.add_argument("--train-subjects", action="store_true", help="sample the TRAINING drivers instead (bias / overfitting check)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    import cv2

    from dms.gaze_inputs import row_statistics, weak3d_cloud
    from student_data import HELDOUT_LBW

    z = np.load(TEACHER)
    subj, sess, fids, det = z["subject_ids"], z["session_ids"], z["frame_ids"], z["detected"]
    rows_all = np.flatnonzero((np.isin(subj, sorted(HELDOUT_LBW)) != args.train_subjects) & det)
    rng = np.random.default_rng(args.seed)
    tracked = bool(args.runs)
    if tracked:
        rows = []
        sessions = sorted(set(sess[rows_all]))
        rng.shuffle(sessions)
        for s in sessions[: args.runs]:
            idx = rows_all[sess[rows_all] == s]
            idx = idx[np.argsort(fids[idx])]
            start = int(rng.integers(0, max(1, len(idx) - 40)))
            rows.extend(idx[start: start + 40].tolist())
        rows = np.asarray(rows)
    else:
        rows = np.sort(rng.choice(rows_all, min(args.frames, len(rows_all)), replace=False))
    teacher = z["landmarks"][rows].astype(np.float64)
    labels = z["gaze_camera"][rows].astype(np.float64)
    zr = np.load(RELEASE)
    key = {(s, f): i for i, (s, f) in enumerate(zip(zr["session_ids"], zr["frame_ids"]))}
    rel_idx = np.array([key.get((sess[r], fids[r]), -1) for r in rows])
    release = np.where((rel_idx >= 0)[:, None, None], zr["landmarks_direct"][np.maximum(rel_idx, 0)].astype(np.float64), np.nan)
    print(f"{len(rows)} frames from {len(set(sess[rows]))} sessions of {len(set(subj[rows]))} drivers", flush=True)

    pipe = CompactPipeline(args.face, args.eye)
    lms = np.full((len(rows), 478, 3), np.nan)
    pres = np.zeros(len(rows))
    mcu_lms = np.full((len(rows), 478, 3), np.nan) if args.mcu else None
    if args.mcu:
        from mcu_pipeline_validate import make_pipeline
        mcu = make_pipeline("int8", "zero", 5 if tracked else 1)
    prev, last_session = None, None
    t0 = time.time()
    for k, r in enumerate(rows):
        img = cv2.cvtColor(cv2.imread(str(LBW / sess[r] / "face_ims" / f"{fids[r]:08d}_face.png")), cv2.COLOR_BGR2RGB)
        if sess[r] != last_session:
            prev, last_session = None, sess[r]
            if args.mcu:
                mcu.reset()
        if args.mcu:
            res = mcu.process(img, track=tracked)
            if res.landmarks is not None:
                mcu_lms[k] = res.landmarks
        # the device frame: the face shrunk to the mount's size, RGB565
        f = args.roi_px / cp.face_rect(teacher[k], SIDE, SIDE).w
        small = cp.quantize_rgb565(cv2.resize(img, (round(SIDE * f), round(SIDE * f)), interpolation=cv2.INTER_AREA))
        sw, sh = small.shape[1], small.shape[0]
        kx, ky = sw / SIDE, sh / SIDE

        def to_small(l):   # pixel-index coordinates in the shrunk frame (cv2.resize: (x + 0.5) k - 0.5)
            o = l.copy()
            o[:, 0] = ((l[:, 0] * SIDE + 0.5) * kx - 0.5) / sw
            o[:, 1] = ((l[:, 1] * SIDE + 0.5) * ky - 0.5) / sh
            o[:, 2] = l[:, 2] * SIDE * kx / sw
            return o

        def from_small(l):
            o = l.copy()
            o[:, 0] = ((l[:, 0] * sw + 0.5) / kx - 0.5) / SIDE
            o[:, 1] = ((l[:, 1] * sh + 0.5) / ky - 0.5) / SIDE
            o[:, 2] = l[:, 2] * sw / kx / SIDE
            return o

        ref = prev if (tracked and prev is not None) else teacher[k]
        lm, pres[k] = pipe(small, to_small(ref))
        if lm is not None:
            lms[k] = from_small(lm)
            prev = lms[k]
        else:
            prev = None
    print(f"compact pipeline: {(time.time() - t0) / len(rows) * 1e3:.1f} ms / frame on the host; presence < 0.5 on {(pres < 0.5).sum()} frames",
          flush=True)

    # per-session statistic: the median over the session's sampled frames of the release landmarks (mcu_pipeline_validate --session-stat)
    stat = np.zeros((len(rows), 4))
    for s in set(sess[rows]):
        m = sess[rows] == s
        src = release[m] if np.isfinite(release[m]).all() else teacher[m]
        stat[m] = np.median([row_statistics(weak3d_cloud(l, SIDE, SIDE)) for l in src], axis=0)

    nets = GazeNets(args.gaze_checkpoint)
    sets = {"teacher (mesh15 mirror-avg)": teacher, "release (MediaPipe)": release, "compact int8": lms}
    if args.mcu:
        sets["shipped MCU int8 pipeline"] = mcu_lms
    common = np.isfinite(lms).all(axis=(1, 2)) & np.isfinite(release).all(axis=(1, 2))
    if args.mcu:
        common &= np.isfinite(mcu_lms).all(axis=(1, 2))
    table = {}
    feat_teacher = head_and_eyes(teacher)
    for name, L in sets.items():
        pred = nets.predict_all(L, stat)
        row = {g: {"mae_common": float(np.nanmean(angular(p, labels)[common])), "valid": int(np.isfinite(angular(p, labels)).sum())}
               for g, p in pred.items()}
        if name != "teacher (mesh15 mirror-avg)":
            ok = np.isfinite(L).all(axis=(1, 2))
            d = np.linalg.norm((L[ok, :, :2] - teacher[ok, :, :2]) * SIDE, axis=-1)
            row["landmark_px_vs_teacher"] = {"all": float(d.mean()), "iris": float(d[:, 468:478].mean()), "lids": float(d[:, EYE_LIDS].mean())}
            sd = (head_and_eyes(L) - feat_teacher)[common]
            fd = np.abs(sd)
            row["head_deg_vs_teacher"] = {k: float(np.nanmean(fd[:, i])) for i, k in enumerate(("yaw", "pitch", "roll"))}
            row["head_bias_deg"] = {k: float(np.nanmean(sd[:, i])) for i, k in enumerate(("yaw", "pitch", "roll"))}
            # after removing each session's median offset (what the per-trip road-centre calibration absorbs)
            cs = sd.copy()
            for ss in set(sess[rows][common]):
                m = sess[rows][common] == ss
                cs[m] -= np.nanmedian(sd[m], axis=0)
            row["head_deg_vs_teacher_session_centred"] = {k: float(np.nanmean(np.abs(cs[:, i]))) for i, k in enumerate(("yaw", "pitch", "roll"))}
            row["ear_vs_teacher"] = float(np.nanmean(fd[:, 3:]))
        table[name] = row
        print(name, json.dumps(row), flush=True)
    if args.ablate:
        groups = {"iris": np.arange(468, 478), "eye lids": np.array(EYE_LIDS), "brows": np.array(BROWS),
                  "everything except eyes + iris": np.setdiff1d(np.arange(478), np.concatenate([np.arange(468, 478), EYE_LIDS]))}
        ok = np.flatnonzero(np.isfinite(lms).all(axis=(1, 2)))
        for gname, idx in groups.items():
            mixed = teacher.copy()
            mixed[np.ix_(ok, idx)] = lms[np.ix_(ok, idx)]
            e = angular(nets.predict_all(mixed, stat)["promoted"], labels)
            table[f"teacher + compact {gname}"] = {"promoted": float(np.nanmean(e[common]))}
            print(f"teacher + compact {gname}: promoted {np.nanmean(e[common]):.3f}", flush=True)
    ok = np.isfinite(lms).all(axis=(1, 2))
    d = (lms[ok] - teacher[ok])[..., :2] * SIDE
    print("mean signed error (px, 800 frame): all", d.reshape(-1, 2).mean(0).round(3), "iris", d[:, 468:478].reshape(-1, 2).mean(0).round(3), flush=True)
    table["_meta"] = {"frames": int(len(rows)), "common_frames": int(common.sum()), "tracked": tracked, "roi_px": args.roi_px,
                      "face": str(args.face), "eye": str(args.eye), "gaze_checkpoints": [str(p) for p in args.gaze_checkpoint],
                      "subjects": "train" if args.train_subjects else "held-out"}
    if args.out:
        args.out.write_text(json.dumps(table, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
