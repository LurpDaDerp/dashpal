#!/usr/bin/env python3
"""BlazeFace short-range detector for the Ethos-U55: full-integer quantisation (heads included) and
the fidelity check against the float model.

  detector.py build   -> build_models_probe/t1/fd_*.tflite variants + fd_eval.json (first build, kept for the record)
  detector.py clean   -> calibration without held-out people (calib_set.detector_calib), classifier logits
                         clipped to +-100 as MediaPipe does (CLS100 range override) -> fdc_*.tflite + fd_eval_clean.json
The float graph is the task's face_detector.tflite with fp16 weights widened to fp32 and every
standalone RELU fused into the ADD that feeds it (exact). Quantised variants: activations int8,
heads (the 4 regressor/classifier convs, their RESHAPEs and CONCATENATIONs) int8 or 16x8.

Gate (ARCHITECTURE.md section 5): same faces found, and the landmark ROI (box x1.5, rotation from the
eye keypoints) changes by < 2 % of the face size, on held-out frames, versus float.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import mpfront as F  # noqa: E402
import quant as Q  # noqa: E402

OP = C.OP
# MediaPipe clips the detector logits to +-100 before the sigmoid (note F), so a +-100 range for every
# tensor of the classifier head loses nothing and is about 46 times finer than the calibrated range.
CLS100 = {"classificators": (-100.0, 100.0)}


def fuse_relu(src: Path, dst: Path) -> int:
    m = C.load(src)
    g = m.subgraphs[0]
    prod, cons = C.prod_cons(g)
    drop = set()
    for i, op in enumerate(g.operators):
        if C.code_of(m, op) != OP.RELU:
            continue
        x = op.inputs[0]
        p = prod.get(x)
        if p is None or len(cons[x]) != 1:
            continue
        po = g.operators[p]
        if C.code_of(m, po) not in (OP.ADD, OP.CONV_2D, OP.DEPTHWISE_CONV_2D) or getattr(po.builtinOptions, "fusedActivationFunction", 0):
            continue
        po.builtinOptions.fusedActivationFunction = 1
        po.outputs = [op.outputs[0]]
        drop.add(i)
    g.operators = [op for i, op in enumerate(g.operators) if i not in drop]
    C.save(m, dst)
    return len(drop)


def run_det(path_or_bytes, det_u8: np.ndarray) -> list:
    r = F.TFLiteRunner(path_or_bytes, "det")
    return [r(x.astype(np.float32)) for x in det_u8]


def roi_of(d) -> tuple:
    """Letterbox-normalised ROI (cx, cy, w, h, rot) of a decoded detection (square frame = letterbox)."""
    b, k = d["box"], d["kp"]
    rot = F.norm_rad(-math.atan2(-(k[1, 1] - k[0, 1]), (k[1, 0] - k[0, 0])))
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) * 1.5, (b[3] - b[1]) * 1.5, rot)


def compare(ref: list, q: list) -> dict:
    same, mism, rel = 0, [], []
    for i, ((rr, rc), (qr, qc)) in enumerate(zip(ref, q)):
        dr, dq = F.decode(rr, rc), F.decode(qr, qc)
        match = len(dr) == len(dq) and all(max(F.iou(a["box"], b["box"]) for b in dq) > 0.5 for a in dr)
        if not match:
            mism.append({"frame": i, "float": [round(d["s"], 3) for d in dr], "quant": [round(d["s"], 3) for d in dq]})
            continue
        same += 1
        for a in dr:
            b = max(dq, key=lambda b: F.iou(a["box"], b["box"]))
            ra, rb = roi_of(a), roi_of(b)
            face = (a["box"][2] - a["box"][0] + a["box"][3] - a["box"][1]) / 2      # face size = box side
            corner = abs(F.norm_rad(ra[4] - rb[4])) * ra[2] / math.sqrt(2)          # corner shift from rotation
            rel.append([abs(ra[0] - rb[0]) / face, abs(ra[1] - rb[1]) / face, abs(ra[2] - rb[2]) / face,
                        abs(ra[3] - rb[3]) / face, corner / face, abs(a["s"] - b["s"])])
    rel = np.array(rel).reshape(-1, 6) * [100, 100, 100, 100, 100, 1]
    worst = rel[:, :5].max(1) if len(rel) else np.array([np.inf])
    return {"frames": len(ref), "same_detections": same, "mismatches": mism[:20], "n_mismatch": len(mism),
            "roi_change_pct_face_max": float(worst.max()), "roi_change_pct_face_p95": float(np.percentile(worst, 95)),
            "roi_change_pct_face_mean": float(worst.mean()),
            "per_component_max_pct": {k: float(rel[:, j].max()) if len(rel) else None for j, k in enumerate(["cx", "cy", "w", "h", "rot_corner"])},
            "score_abs_diff_max": float(rel[:, 5].max()) if len(rel) else 0.0,
            "faces_compared": int(len(rel))}


def fold_input_offset(src: Path, dst: Path, delta: float = 1.0 / 255.0) -> None:
    """The integer model is fed q = pixel - 128 at scale 2/255, i.e. f' = (u - 128)/127.5 = f - 1/255.
    Add delta * sum(w) to the first conv's bias so the float graph fed f' equals the original fed f
    (exact except the SAME-padding border taps, where the padded value is off by delta = 0.004)."""
    m = C.load(src)
    g = m.subgraphs[0]
    op = g.operators[0]
    assert C.code_of(m, op) == OP.CONV_2D and op.inputs[0] == g.inputs[0]
    Wt = C.arr(m, g.tensors[op.inputs[1]]).astype(np.float64)
    b = C.arr(m, g.tensors[op.inputs[2]]).astype(np.float64)
    C.set_arr(m, g.tensors[op.inputs[2]], (b + delta * Wt.sum(axis=(1, 2, 3))).astype(np.float32))
    C.save(m, dst)


class ShiftedRunner(F.TFLiteRunner):
    """Float runner fed f' = (u - 128)/127.5 (the integer model's input), for the offset-folded graph."""

    def __call__(self, x_u8f):
        f = (np.round(x_u8f) - 128.0) / 127.5
        self.it.set_tensor(self.di["index"], f[None].astype(np.float32))
        self.it.invoke()
        out = {d["name"]: self.it.get_tensor(d["index"]) for d in self.do}
        reg = next(v for v in out.values() if v.size == 896 * 16).reshape(896, 16)
        cls = next(v for v in out.values() if v.size == 896).reshape(896)
        return reg, cls


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "clean"])
    ap.add_argument("--calib", type=Path, default=C.WORK / "data" / "crops_calib.npz")
    ap.add_argument("--heldout", type=Path, default=C.WORK / "data" / "crops_heldout.npz")
    a = ap.parse_args()
    if a.cmd == "clean":
        return clean(a.heldout)
    W = C.WORK
    import zipfile
    import pickle
    import gptq
    (W / "fd_src.tflite").write_bytes(zipfile.ZipFile(C.TASK).read("face_detector.tflite"))
    C.to_float32(W / "fd_src.tflite", W / "fd_f32_raw.tflite")
    n_fused = fuse_relu(W / "fd_f32_raw.tflite", W / "fd_f32.tflite")
    fold_input_offset(W / "fd_f32.tflite", W / "fd_f32o.tflite")
    fp = W / "fd_f32o.tflite"
    import calib_set
    e = np.load(calib_set.EXTRA)
    # LBW calibration subjects 01-20 only; the first build's cache_fdo.pkl also held the 85 held-out-subject crops
    cal = np.concatenate([np.load(a.calib)["det_u8"], e["detector_u8"][calib_set.extra_clean_mask(e["sessions"])]])
    H = np.load(a.heldout)["det_u8"]
    ref = run_det(W / "fd_src.tflite", H)
    rng = np.random.default_rng(0)
    r0 = F.TFLiteRunner(W / "fd_src.tflite", "det")
    out = {"relu_fused": n_fused, "calib_frames": int(len(cal)), "heldout_frames": int(len(H)),
           "float32_vs_original": compare(ref, run_det(W / "fd_f32.tflite", H)),
           "offset_folded_float_fed_pixel_minus_128_vs_original": compare(ref, [ShiftedRunner(fp, "det")(x.astype(np.float32)) for x in H]),
           "float_original_input_minus_half_level": compare(ref, [r0(x.astype(np.float32) - 0.5) for x in H]),
           "float_original_input_noise_half_level": compare(ref, [r0(x.astype(np.float32) + rng.uniform(-0.5, 0.5, x.shape).astype(np.float32)) for x in H])}
    for k in list(out)[3:]:
        print(k, out[k]["n_mismatch"], round(out[k]["roi_change_pct_face_max"], 3), round(out[k]["roi_change_pct_face_p95"], 3), flush=True)
    calf = (cal.astype(np.float32) - 128.0) / 127.5
    heads = Q.head_ops_of(fp)
    cache = W / "cache_fdo.pkl"
    if cache.exists():
        st, hess = pickle.loads(cache.read_bytes())
    else:
        st = Q.calibrate(fp, calf, sample=512)
        m = C.load(fp)
        convs = [i for i, op in enumerate(m.subgraphs[0].operators) if C.code_of(m, op) in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D)]
        hess = gptq.hessians(fp, calf[::2], convs, per_image=128)
        cache.write_bytes(pickle.dumps((st, hess)))
    n = len(C.load(fp).subgraphs[0].operators)
    rng_in = (-128 / 127.5, 127 / 127.5)     # scale 2/255, zero point 0
    variants = {"fd_q_int8_h16": set(), "fd_q_int16": set(range(n))}
    for mode in ("minmax", "pctl:99.99", "pctl:99.999"):
        for name, i16 in variants.items():
            tag = f"{name}_{mode.replace(':', '')}_gptq"
            p = W / f"{tag}.tflite"
            Q.quantize(fp, p, st, mode=mode, int16_ops=i16, head_ops=heads, input_range=rng_in, hess=hess)
            r = compare(ref, run_det(p, H))
            out[tag] = r
            C.write_json(W / "fd_eval.json", out)
            print(tag, r["n_mismatch"], round(r["roi_change_pct_face_max"], 3), round(r["roi_change_pct_face_p95"], 3), round(r["roi_change_pct_face_mean"], 3), flush=True)
    return 0


def clean(heldout: Path) -> int:
    """Re-calibrate on calibration people only and clip the classifier head to +-100 logits."""
    import pickle
    import gptq
    import calib_set
    W = C.WORK
    fp = W / "fd_f32o.tflite"
    dc = calib_set.detector_calib()
    cal = dc["cal"]
    H = np.load(heldout)["det_u8"]
    ref = run_det(W / "fd_src.tflite", H)
    calf = (cal.astype(np.float32) - 128.0) / 127.5
    cache = W / "cache_fdo_clean.pkl"
    if cache.exists():
        st, hess = pickle.loads(cache.read_bytes())
    else:
        st = Q.calibrate(fp, calf, sample=512)
        m = C.load(fp)
        convs = [i for i, op in enumerate(m.subgraphs[0].operators) if C.code_of(m, op) in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D)]
        hess = gptq.hessians(fp, calf[::2], convs, per_image=128)
        cache.write_bytes(pickle.dumps((st, hess)))
    heads = Q.head_ops_of(fp)
    n = len(C.load(fp).subgraphs[0].operators)
    rng_in = (-128 / 127.5, 127 / 127.5)
    out = {"calib": dc["counts"], "calib_dropped_heldout_subject_rows": dc["extra_dropped_heldout_subjects"], "heldout_frames": int(len(H))}
    for mode in ("pctl:99.99", "pctl:99.999", "minmax"):
        for cls in (False, True):
            if mode != "pctl:99.99" and not cls:
                continue
            tag = f"fdc_q_int16_{mode.replace(':', '')}_gptq" + ("_cls100" if cls else "")
            p = W / f"{tag}.tflite"
            Q.quantize(fp, p, st, mode=mode, int16_ops=set(range(n)), head_ops=heads, input_range=rng_in, hess=hess,
                       range_overrides=CLS100 if cls else None)
            r = compare(ref, run_det(p, H))
            out[tag] = r
            C.write_json(W / "fd_eval_clean.json", out)
            print(tag, r["n_mismatch"], round(r["roi_change_pct_face_max"], 3), round(r["roi_change_pct_face_p95"], 3),
                  round(r["roi_change_pct_face_mean"], 3), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
