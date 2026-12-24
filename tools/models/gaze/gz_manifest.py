"""Final artefacts of the gaze model for the WE2: copies the chosen quantised graphs into firmware/we2/models/, compiles them with
Vela 5.2 (Himax WE2 settings), writes the golden vectors and firmware/we2/models/gaze_manifest.json.

Usage: $PY_TF tools/models/gaze/gz_manifest.py --tag mg_r8v3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

import cside
import gz_vela_summary
from gdref.landmarks import EYE_CORNERS, MODEL_LANDMARKS, OUTER_CORNERS
from paths import BUILD, FW_MODELS, GD_CKPT, GD_ONNX, HERE, RESULTS, out_path

NAMES = {"A": "gaze_A_head", "B": "gaze_B_eye"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def io(path):
    it = Interpreter(model_path=str(path))
    f = lambda d: dict(name=d["name"], shape=[int(x) for x in d["shape"]], dtype=np.dtype(d["dtype"]).name,  # noqa: E731
                       scale=float(d["quantization"][0]), zero_point=int(d["quantization"][1]))
    return [f(d) for d in it.get_input_details()], [f(d) for d in it.get_output_details()]


def cpu_estimate(vela):
    """CPU-side cost estimate for the M55 (no hardware: arithmetic estimate, see the notes in the result)."""
    bmm = {"A": 2 * 4 * 41 * 41 * 32 + 2 * 4 * 1 * 41 * 32, "B": 2 * 4 * 64 * 64 * 32 + 2 * 4 * 1 * 64 * 32}
    macs = sum(bmm.values())
    f_hz = 400e6
    est = dict(
        attention_batch_matmul=dict(
            ops="4 BATCH_MATMUL per graph (q k^T and p v of both encoder layers), int16 in/out, run by TFLM's CMSIS-NN kernel "
                "(arm_batch_matmul_s16, CMSIS-NN 7.0.0 in the Himax SDK, MVE path vmladavaq_s16)",
            macs=dict(bmm, total=macs),
            assumed_macs_per_cycle=dict(low=1.0, mid=1.5, high=2.5),
            ms=dict(best=round(macs / 2.5 / f_hz * 1e3, 2), mid=round(macs / 1.5 / f_hz * 1e3, 2), worst=round(macs / 1.0 / f_hz * 1e3, 2)),
            note="the p v product has adj_y = false, so TFLM transposes v (4 x n x 32 int16) before each call; included in the margin"),
        npu_cpu_handover=dict(count_per_frame=8 + 2, ms_each_assumed=0.03, ms=0.3,
                              note="each CPU op splits the Vela command stream; 4 CPU ops per graph give 5 NPU segments per graph"),
        c_side=dict(ops="features (98 tokens, 3 square roots), gathers, int16 quantisation of 80 + 248 + 9 inputs, rot6d, two normalisations, "
                        "R e, ray_to_cam", ms=0.02, note="a few thousand float operations"),
    )
    est["total_cpu_ms"] = dict(best=round(est["attention_batch_matmul"]["ms"]["best"] + 0.32, 2), mid=round(est["attention_batch_matmul"]["ms"]["mid"] + 0.32, 2),
                               worst=round(est["attention_batch_matmul"]["ms"]["worst"] + 0.32, 2))
    npu = sum(v["time_ms"] for k, v in vela.items() if k.endswith("flash"))
    est["frame_ms_npu_plus_cpu"] = dict(npu_vela_ms=round(npu, 2), mid=round(npu + est["total_cpu_ms"]["mid"], 2), worst=round(npu + est["total_cpu_ms"]["worst"], 2))
    est["status"] = "ESTIMATE: nothing has run on the WE2 (device not assembled). Measure on the board with the U55 PMU and SysTick."
    return est


def float_rewrite_entry(fc):
    """float_check.json with the graph paths pointed at the kept copies in results/graphs (same bytes as the build files)."""
    if fc is None:
        return None
    fc = dict(fc)
    for k in ("graph_a", "graph_b"):
        src, kept = Path(fc[k]), RESULTS / "graphs" / Path(fc[k]).name
        assert kept.exists() and (not src.exists() or sha(src) == sha(kept)), kept
        fc[k] = str(kept.relative_to(HERE.parents[2]))
        fc[k + "_sha256"] = sha(kept)
    return fc


def stress_entry(st):
    """Short form of results/stress_<tag>.json (fidelity on held-out oblique-mount rows and extreme poses, outside the gates)."""
    if st is None:
        return None
    d = st["100driver"]
    return dict(input_range=st["input_range"],
                held_out_100driver_chk={k.split("/")[1]: dict(n=v["n"], clipped_pct=round(v["clipped_pct"], 3), invalid_pct=round(v["invalid_pct"], 3),
                                                              valid_median=round(v["valid"]["median"], 4), valid_p99=round(v["valid"]["p99"], 4),
                                                              valid_max=round(v["valid"]["max"], 4))
                                        for k, v in d.items() if k.startswith("chk/")},
                poses={k: dict(n=v["n"], clipped_pct=round(v["clipped_pct"], 2), p99=round(v["all"]["p99"], 3), max=round(v["all"]["max"], 3),
                               deviation_err_max=round(v["deviation_err_max"], 3)) for k, v in st["poses"].items()},
                note="angle to the float graphs in degrees; rows/stress_100driver.npz part chk (never calibration, diff or design-choice "
                     "rows); invalid = gaze-invalid by cside rule b (|feature| > 8); not a gate")


def memory_plan(vela):
    """SRAM needs per graph beyond Vela's figure (ESTIMATES; measure arena_used_bytes on the board)."""
    tv = {"A": 2 * 4 * 41 * 32 * 2, "B": 2 * 4 * 64 * 32 * 2}
    out = {}
    for g in "AB":
        f, sr = vela[f"{g}_flash"], vela[f"{g}_sram"]
        out[g] = dict(vela_arena_kib_weights_in_flash=f["sram_kib"], weights_kib=f["flash_kib"],
                      sram_mode_total_kib=round(sr["sram_kib"] + f["flash_kib"], 2),
                      cpu_transposed_v_persistent_bytes=tv[g])
    out["note"] = ("Vela's sram_kib is the tensor arena only. In the 'sram' memory mode the weights (weights_kib, the flash-mode "
                   "flash size) must sit in SRAM as well, so that mode needs sram_mode_total_kib. TFLM's CMSIS-NN BATCH_MATMUL "
                   "(tflmtag2412 kernels/cmsis_nn/batch_matmul.cc, AllocInitTransposeTensorFromTfLiteTensor when adj_y is false) "
                   "allocates a persistent copy of the transposed right-hand side for each p.v product: 2 per graph, 4 x n x 32 int16 "
                   "(n = 41 in A, 64 in B), 20,992 B for A and 32,768 B for B, 53,760 B (52.5 KiB) in total, in each interpreter's "
                   "persistent arena, on top of the per-op data (not estimated here). The q.k products have adj_y true and need no copy.")
    out["arena_sharing"] = ("A and B run one after the other and never at the same time, so their non-persistent (activation) areas "
                            "share the one non-persistent arena of the WE2 app (dpv_config.h: one arena shared by every model, each "
                            "interpreter with its own persistent arena). Persistent arenas are separate per interpreter and hold the "
                            "transposed-v copies, so the gaze persistent budget must cover at least 52.5 KiB plus op data for both "
                            "graphs; dpv_config.h's DPV_PERSIST_GAZE_BYTES (64 KiB for both) is likely too small; measure it.")
    out["status"] = "ESTIMATE (no hardware)"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mg_r8v3")
    a = ap.parse_args()
    src = {g: BUILD / "quant" / f"gaze_{g}_{a.tag}.tflite" for g in "AB"}
    graphs, vela = {}, {}
    for g in "AB":
        dst = out_path(FW_MODELS / f"{NAMES[g]}.tflite")
        shutil.copyfile(src[g], dst)
        for mode, mm in (("flash", "My_Mem_Mode_Parent"), ("sram", "WE2_Sram_Only")):
            od = BUILD / "vela" / f"final_{g}_{mode}"
            subprocess.run([str(HERE / "vela" / "run_vela.sh"), str(dst), str(od), mm], check=True)
            vela[f"{g}_{mode}"] = gz_vela_summary.summary(str(od))
        vt = out_path(FW_MODELS / f"{NAMES[g]}_vela.tflite")
        shutil.copyfile(BUILD / "vela" / f"final_{g}_flash" / f"{NAMES[g]}_vela.tflite", vt)
        ins, outs = io(dst)
        graphs[g] = dict(file=dst.name, sha256=sha(dst), bytes=dst.stat().st_size, vela_file=vt.name, vela_sha256=sha(vt), vela_bytes=vt.stat().st_size,
                         inputs=ins, outputs=outs)
    graphs["A"]["role"] = "head stream: head tokens [40, 2] -> a6 [1, 6] (rot6d input)"
    graphs["B"]["role"] = "eye stream: eye tokens [62, 4] and R row-major [1, 9] -> e3 [1, 3] (eye-in-head direction before normalisation)"
    gold = FW_MODELS / "gaze_golden.json"
    subprocess.run([str(HERE.parents[2] / ".venv-models" / "bin" / "python"), str(HERE / "gz_golden.py"), "--a", str(FW_MODELS / f"{NAMES['A']}.tflite"),
                    "--b", str(FW_MODELS / f"{NAMES['B']}.tflite"), "--out", str(gold)], check=True, cwd=str(HERE))
    load = lambda p: json.loads(p.read_text()) if p.exists() else None  # noqa: E731
    diff = load(RESULTS / f"diff_{a.tag}.json")
    comp = load(RESULTS / f"compare_{a.tag}.json")
    man = dict(
        model=dict(name="gaze-deploy control_s0 (TwoStreamGazeTransformer, 810,377 parameters, d_model 128, 4 heads, depth 2 per stream, MLP 512)",
                   source_onnx=dict(path=str(GD_ONNX), sha256=sha(GD_ONNX)), source_checkpoint=dict(path=str(GD_CKPT), sha256=sha(GD_CKPT)),
                   rewrite="tools/models/gaze/gz_graphs.py: same weights and maths, split into graph A (head) and graph B (eye); exact rewrites only "
                           "(constant Linear as FULLY_CONNECTED, LayerNorm as MEAN/SUB/MUL/MEAN/ADD/RSQRT + 2 Newton steps, erf GELU as GELU, last "
                           "encoder layer computed for the CLS row only, constant first LayerNorm of the CLS row folded); float rewrite equals the "
                           "ONNX within 1e-5 (results/float_check.json)"),
        quantisation=dict(
            scheme="post-training, int16 activations / int8 per-channel weights (TFLite 16x8, int64 bias) everywhere, except GELU, which runs "
                   "in int8 islands (QUANTIZE int16->int8 before, int8->int16 after) because the Ethos-U55 runs GELU only in int8. The attention "
                   "BATCH_MATMULs stay int16 and run on the Cortex-M55 (the U55 runs BATCH_MATMUL only in int8; int8 attention failed gate 1).",
            calibration="real MediaPipe landmark frames: 6,000 drawn from MPIIFaceGaze, Gaze4HRI, RGBDGaze open rows and 100-Driver day and "
                        "night tune rows (tools/models/gaze/gz_extract.py calib); min/max ranges of the 5,940 frames left after dropping the 1 % "
                        "with the largest |feature| (gz_quant.py --calib-trim 0.99), then the range rule r8v3 (gz_quant.py --range-rule r8v3): "
                        "token inputs [-8, 8]; tensors before each LayerNorm normalisation (embeddings, residual stream, centring) widened to "
                        "the untrimmed range of all 6,000 frames, the variance-type tensors to at most 3 x their trimmed range; outputs a6 and "
                        "e3 at 1.5 x their calibrated range. This removes the input clipping of oblique and extreme-pose frames (review fix); "
                        "frames with any |feature| > 8 are gaze-invalid (cside rule b). GELU int8 island ranges: min/max of the 16x8 graph's "
                        "activations on 1,000 calibration frames (gz_mixed.py).",
            tools="TFLite converter (tensorflow 2.21) 16x8 mode with its calibrated ranges edited before its own quantiser "
                  "(gz_quant.py --mode tfc16 --calib-trim 0.99 --range-rule r8v3), then gz_mixed.py --island gelu",
            qat="not used (PTQ with mixed precision passed both gates; ARCHITECTURE section 5 allows QAT only if they fail)"),
        graphs=graphs,
        cside=dict(
            reference="tools/models/gaze/cside.py (numpy float32); the C code must match it",
            landmarks="478 MediaPipe landmarks in normalised form (x / W, y / H) of the full W x H frame; z is not used. Landmarks, W and H "
                      "are those of the virtual upright camera (ARCHITECTURE 3.3): after the mount quarter-turn k, so for k = 1 or 3 W and H "
                      "are swapped (a 640 x 480 sensor gives W = 480, H = 640); using the sensor's W and H there distorts the feature aspect. "
                      "The landmarks must come from the unmirrored image (as the camera sees the driver, the orientation gaze-deploy trained "
                      "on); the sensor is set unmirrored (dpv_config.h, FRAME bit 11 = 0). If a mirrored setting is ever used, un-mirror the "
                      "image before the landmark model; never mirror landmark coordinates (that would swap the token sides).",
            token_landmarks=MODEL_LANDMARKS,
            token_groups=dict(right_eye="tokens 0-15", right_iris="16-20", right_brow="21-30", left_eye="31-46", left_iris="47-51",
                              left_brow="52-61", rigid="62-97"),
            features=dict(
                formula=["p_i = (x_i * W, y_i * H) in pixels (float32; subtract before dividing)",
                         f"c = (p_{OUTER_CORNERS[0]} + p_{OUTER_CORNERS[1]}) / 2, s = |p_{OUTER_CORNERS[0]} - p_{OUTER_CORNERS[1]}|",
                         "f[k][0:2] = (p_tok(k) - c) / s for every token k",
                         f"tokens 0-30: f[k][2:4] = (p_tok(k) - c_R) / w_R with c_R = (p_{EYE_CORNERS['right'][0]} + p_{EYE_CORNERS['right'][1]}) / 2, "
                         f"w_R = |p_{EYE_CORNERS['right'][0]} - p_{EYE_CORNERS['right'][1]}|",
                         f"tokens 31-61: f[k][2:4] = (p_tok(k) - c_L) / w_L with c_L = (p_{EYE_CORNERS['left'][0]} + p_{EYE_CORNERS['left'][1]}) / 2, "
                         f"w_L = |p_{EYE_CORNERS['left'][0]} - p_{EYE_CORNERS['left'][1]}|",
                         "tokens 62-97: f[k][2:4] = f[k][0:2]"],
                invalid=f"rule a: if any used landmark is not finite, or s < {cside.S_MIN_PX} px, or w_R < {cside.W_MIN_PX} px, or "
                        f"w_L < {cside.W_MIN_PX} px (pixels of the virtual upright frame): no gaze this frame (FRAME flag bit 1 off)",
                source="gaze-deploy gaze2/landmarks.py landmarks_to_features"),
            gather=dict(head_tokens=cside.HEAD_TOKENS, head_features=[0, 1], eye_tokens=cside.EYE_TOKENS, eye_features=[0, 1, 2, 3],
                        layout="row-major [token][feature]"),
            validity=[f"a. landmarks: every used landmark finite, s >= {cside.S_MIN_PX} px, w_R >= {cside.W_MIN_PX} px, w_L >= {cside.W_MIN_PX} px",
                      f"b. features: every one of the 98 x 4 values finite and |value| <= {cside.FEATURE_LIMIT} (the graphs' int16 input "
                      "range); otherwise the inputs would saturate and the quantised model stops following the float model. Do not "
                      "run the graphs.",
                      f"c. after graph A: |a[0:3]| >= {cside.VEC_MIN} and |u| >= {cside.VEC_MIN} (u of rot6d)",
                      f"d. after graph B: |e3| >= {cside.VEC_MIN} and |R e| >= {cside.VEC_MIN}",
                      "any rule failing: gaze invalid this frame (FRAME flag bit 1 off, gaze = NaN); the engine falls back to head-only. "
                      "Bit 10 (gaze model ran) is set only when the graphs ran (rules a and b passed)."],
            input_quantisation="q = clamp(roundf(x / scale) + zero_point, -32768, 32767) as int16 (roundf: half away from zero)",
            output_dequantisation="x = (q - zero_point) * scale",
            rot6d=["b1 = a[0:3] / max(|a[0:3]|, 1e-12)", "u = a[3:6] - (b1 . a[3:6]) b1, b2 = u / max(|u|, 1e-12)", "b3 = b1 x b2",
                   "R = [b1 b2 b3] as columns; graph B's input is R row-major: R00 R01 R02 R10 R11 R12 R20 R21 R22, i.e. "
                   "(b1x b2x b3x b1y b2y b3y b1z b2z b3z)"],
            post=["e = e3 / max(|e3|, 1e-12)", "g_ray = R e", "g_ray = g_ray / max(|g_ray|, 1e-12)"],
            ray_to_cam=["ray = unit camera->face ray through the pixel midpoint of landmarks 33 and 263, through the lens model",
                        "a = ray, v = (a_y, -a_x, 0), [v]x = skew(v), Rn = I + [v]x + [v]x^2 / (1 + a_z)  (Rn a = (0, 0, 1))",
                        "g_cam = Rn^T g_ray, renormalised", "camera frame: x right, y down, z away from the camera; looking into the camera = (0, 0, -1)"],
            source="gaze-deploy gaze2/model.py (rot6d, forward_parts), gaze2/geometry.py ray_rotation, dms/system.py"),
        golden=dict(file=gold.name, sha256=sha(gold), frames=len(load(gold)["frames"])),
        gates=dict(
            float_rewrite=float_rewrite_entry(load(RESULTS / "float_check.json")),
            diff_2000=None if diff is None else {k: diff[k] for k in ("n", "median", "p99", "max", "mean", "gate")},
            scorecard=None if comp is None else comp["gate"],
            tags=dict(diff=f"results/diff_{a.tag}.json", preds=f"results/preds/diff2000_{a.tag}.npz", compare=f"results/compare_{a.tag}.json",
                      card=f"results/card_{a.tag}.json", stress=f"results/stress_{a.tag}.json", tag=a.tag),
            stress=stress_entry(load(RESULTS / f"stress_{a.tag}.json"))),
        vela=dict(version="ethos-u-vela 5.2.0", settings="ethos-u55-64, Himax himax_vela.ini (My_Sys_Cfg, 400 MHz, QSPI flash x0.015625), "
                  "--optimise Performance; 'flash' = weights in flash (My_Mem_Mode_Parent, the deployed layout), 'sram' = weights in SRAM too "
                  "(WE2_Sram_Only, lower bound)", status="ESTIMATE (Vela cost model; not measured on hardware)",
                  results={k: {kk: v[kk] for kk in ("time_ms", "cycles_total", "cycles_npu", "sram_kib", "flash_kib", "n_cpu_ops", "npu_ops", "cpu_ops")} for k, v in vela.items()}),
        cpu_cost_estimate=cpu_estimate(vela),
        memory=memory_plan(vela),
    )
    out_path(FW_MODELS / "gaze_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(dict(vela={k: (round(v["time_ms"], 2), v["sram_kib"], v["flash_kib"], v["n_cpu_ops"]) for k, v in vela.items()},
                          cpu=man["cpu_cost_estimate"]["total_cpu_ms"], frame=man["cpu_cost_estimate"]["frame_ms_npu_plus_cpu"])))


if __name__ == "__main__":
    main()
