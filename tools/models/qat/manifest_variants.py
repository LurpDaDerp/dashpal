#!/usr/bin/env python3
"""Copy the QAT landmark candidate into firmware/we2/models/ and list both landmark variants (a16w8 and qat8) in
models_manifest.json with their gate results, arenas and times (track T9). Runs with .venv-models.

The manifest's "models" list (what the firmware build reads: detector + landmarks) is not changed; the variants go into
a separate "landmark_variants" list and the int8-detector comparison into "detector_int8_comparison", so
tools/we2/gen_models_info.py and the firmware keep using the shipped a16w8 model until a decision moves them.

    manifest_variants.py --cand build_models/qat/runs/qat8_b/qat8.tflite --eval build_models/qat/eval_qat8_b.json \
        --export build_models/qat/runs/qat8_b/qat8_export.json --det build_models/qat/det_int8.json \
        --e2e build_models/qat/e2e_*.json --status failed
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
import build_final as B  # noqa: E402
import vela_run as V  # noqa: E402

QB = C.ROOT / "build_models" / "qat"
SUBSETS = ("all", "day_all", "d100_night", "lbw_day", "d100_day")


def gate_block(ev: dict) -> dict:
    out = {}
    for k in SUBSETS:
        f = ev[k]
        out[k] = {"n": f["n"], "all478_mean_px": round(f["all478_mean_px"], 4), "eye_iris_mean_px": round(f["eye_iris_mean_px"], 4),
                  "iris_rel_eye_p95_pct": round(f["iris_rel_eye_p95_pct"], 3), "ear_rel_p95_pct": round(f["ear_rel_p95_pct"], 2),
                  "gate_eye_iris_le_0.8px": f["eye_iris_mean_px"] <= 0.8, "gate_iris_rel_p95_le_2.7pct": f["iris_rel_eye_p95_pct"] <= 2.7}
    g = ev["gaze_deviation"]
    out["gaze_single_crop_check"] = {"max_gain_change_pct": round(g["max_gain_change_pct"], 2), "angle_diff_mean_deg": round(g["angle_diff_mean_deg"], 3),
                                     "gate_le_5pct_indicative": g["max_gain_change_pct"] <= 5.0,
                                     "per_direction_gain": {d: round(g[d]["gain"], 4) for d in ("right", "left", "up", "down")}}
    out["presence_decision_flips"] = ev["presence_decision_flips"]
    out["presence_logit_abs_diff_max"] = round(float(ev["presence_logit_abs_diff_max"]), 3)   # largest |logit - float logit| on the held-out crops
    out["passes_gates_1_2_day_and_night"] = all(out[k]["gate_eye_iris_le_0.8px"] and out[k]["gate_iris_rel_p95_le_2.7pct"] for k in ("day_all", "d100_night"))
    return out


def detector_block(d: dict, e2e_js: dict) -> dict:
    """One detector's comparison against float, with the ARCHITECTURE section 5 detector gate (same faces; ROI change < 2 % of
    face size on every frame). The unfiltered same-face count comes from the front-end run of this detector with the shipped
    a16w8 landmark model (e2e_check.py), matched by the detector file's sha256."""
    unf = None
    for j in e2e_js.values():
        if j.get("det_sha256") == d["sha256"] and Path(j["mesh"]).name == "face_landmarks_v2_dp_a16w8.tflite":
            unf = j["unfiltered_same_faces"]["d100"]
    same_kept = d["same_detections"] == d["frames"]
    same_unf = None if unf is None else unf["count_diff"] == 0
    roi_ok = d["roi_change_pct_face_max"] < 2.0
    return {"file": Path(d["file"]).name, "sha256": d["sha256"], "same_detections_of_552": d["same_detections"],
            "roi_change_pct_face_max": round(d["roi_change_pct_face_max"], 2), "roi_change_pct_face_p95": round(d["roi_change_pct_face_p95"], 2),
            "roi_change_pct_face_mean": round(d["roi_change_pct_face_mean"], 2),
            "unfiltered_d100_frames": None if unf is None else unf["frames"], "unfiltered_d100_face_count_differs": None if unf is None else unf["count_diff"],
            "gate_same_faces_kept_552": same_kept, "gate_same_faces_unfiltered_400": same_unf, "gate_roi_change_lt_2pct_every_frame": roi_ok,
            "passes_detector_gate": bool(same_kept and same_unf and roi_ok),
            "vela_time_ms": round(d["vela"]["time_ms"], 2) if d["vela"].get("time_ms") else None, "sram_kib": d["vela"].get("sram_kib"),
            "cpu_ops": d["vela"].get("cpu_ops")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--det", type=Path, required=True)
    ap.add_argument("--e2e", type=Path, nargs="*", default=[])
    ap.add_argument("--status", choices=["passes", "failed"], required=True)
    ap.add_argument("--recommendation", required=True)
    a = ap.parse_args()
    out_pre = C.OUT / "face_landmarks_v2_dp_qat8.tflite"
    shutil.copy(a.cand, out_pre)
    s = V.vela(out_pre, "landmarks_qat8", outroot=QB / "vela_final")
    if s["rc"] != 0:
        raise SystemExit("vela failed")
    vt = Path(s["compiled_tflite"])
    out_v = C.OUT / vt.name
    shutil.copy(vt, out_v)
    for csvf in (QB / "vela_final" / "landmarks_qat8").glob("*.csv"):
        shutil.copy(csvf, C.OUT / csvf.name)
    ev = json.loads(a.eval.read_text())
    ex = json.loads(a.export.read_text())
    man = json.loads((C.OUT / "models_manifest.json").read_text())
    lm = next(m for m in man["models"] if m["key"] == "landmarks")
    a16_ev = ev["models"][str(C.OUT / "face_landmarks_v2_dp_a16w8.tflite")] if str(C.OUT / "face_landmarks_v2_dp_a16w8.tflite") in ev["models"] else None
    q_ev = ev["models"][str(a.cand)]
    slot = B.firmware_flash_map()["landmarks"][1]
    variants = [
        {"key": "landmarks_a16w8", "status": "shipped: the firmware's landmark model (models[] entry 'landmarks')",
         "file": lm["file"], "sha256": lm["sha256"], "bytes": lm["bytes"], "pre_vela_file": lm["pre_vela_file"], "pre_vela_sha256": lm["pre_vela_sha256"],
         "precision": "int16 activations, GPTQ int8 weights (16x8), heads 16x8, int16 outputs; post-training only",
         "vela_time_ms": round(lm["vela"]["time_ms"], 2), "arena_estimate_bytes": lm["arena_estimate_bytes"], "sram_kib": lm["vela"]["sram_kib"],
         "cpu_ops": lm["vela"]["cpu_ops"], "heldout_gates": gate_block(a16_ev) if a16_ev else None},
        {"key": "landmarks_qat8", "status": ("passes T1's landmark gates 1 and 2" if a.status == "passes" else
                                              "failed candidate: does not pass T1's landmark gates; kept for the record, not used by the firmware"),
         "file": out_v.name, "sha256": C.sha256(out_v), "bytes": out_v.stat().st_size, "fits_landmark_flash_slot": out_v.stat().st_size <= slot,
         "pre_vela_file": out_pre.name, "pre_vela_sha256": C.sha256(out_pre), "pre_vela_bytes": out_pre.stat().st_size,
         **B.io_info(out_pre),
         "precision": "int8 activations (per-tensor asymmetric), int8 per-channel weights, heads 16x8, int16 outputs; quantisation-aware "
                      "fine-tuning of the same network against its own float outputs (tools/models/qat/)",
         "vela_time_ms": round(s["time_ms"], 2), "arena_estimate_bytes": int(round(s["sram_kib"] * 1024)), "sram_kib": s["sram_kib"],
         "flash_kib": s["flash_kib"], "cpu_ops": s["cpu_ops"], "cpu_op_list": s.get("cpu_op_list", []),
         "heldout_gates": gate_block(q_ev),
         "tflite_vs_pytorch_fakequant_val": ex["tflite_vs_fakequant"], "summary_csv": Path(s["summary_csv"]).name},
    ]
    man["landmark_variants"] = variants
    man["landmark_variants_note"] = ("Gates (ARCHITECTURE section 5, T1's measures) on T1's held-out crops against the float original: eye contour + iris "
                                     "mean <= 0.8 px at 256 px, iris-in-eye p95 <= 2.7 %, day and night separately; gate 3 (drive-level gaze scorecard) "
                                     "is open for both. All times and arenas are Vela 5.2 estimates (Himax settings); nothing ran on hardware.")
    det = json.loads(a.det.read_text())
    e2e_js = {p.stem: json.loads(p.read_text()) for p in a.e2e}
    man["detector_int8_comparison"] = {k: detector_block(det[k], e2e_js) for k in ("int16_shipped", "int8_h16_clean", "int8_old_repo_float_heads")}
    man["detector_gate_note"] = ("ARCHITECTURE section 5 detector gate: the same faces as the float detector, and an ROI change below 2 % of face size. "
                                 "It is checked here on every frame: same faces on all 552 kept held-out frames and on all 400 unfiltered held-out "
                                 "100-Driver frames (with the shipped a16w8 landmark model in the front end), and the largest ROI change below 2 %. "
                                 "All three detectors fail it, the shipped int16 detector included (T1 open issue 3); int16 is kept as the least bad.")
    e2e = {}
    for p in a.e2e:
        j = e2e_js[p.stem]
        e2e[p.stem] = {"det": Path(j["det"]).name, "mesh": Path(j["mesh"]).name,
                       "qdet_qmesh": {k: {m: round(v, 3) for m, v in j["e2e"]["qdet_qmesh"][k].items()} for k in ("lbw", "d100_day", "d100_night", "all")}}
    man["front_end_variants_e2e"] = e2e
    man["landmark_recommendation"] = a.recommendation
    C.write_json(C.OUT / "models_manifest.json", man)
    print(json.dumps({v["key"]: (v["file"], v["vela_time_ms"], v["arena_estimate_bytes"]) for v in variants}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
