#!/usr/bin/env python3
"""Build the final WE2 model artefacts of track T1 and firmware/we2/models/models_manifest.json.

  build_final.py --landmark-tag cleanaug --detector-tag fdc_q_int16_pctl99.99_gptq_cls100

  (first build, before the review fixes: --landmark-search build_models_probe/t1/mp_dmm_cle05.json
   --landmark-precision int16 --detector-tag fd_q_int16_pctl99.99_gptq; its calibration held 85 crops of
   held-out LBW people, see docs/rewrite/tracks/T1.md "Review fixes")

Steps (all reproducible from the stock models in models/face_landmarker.task and models/):
  1. landmark float graph: fp16 -> fp32 (exact), PReLU rewrite inner=dwmax, stream=minmax (exact),
     cross-layer equalisation power 0.5 (exact up to float32 rounding, max 1.7e-4 px on the landmark output);
     made by tools/models/lm_calib.py, which also caches the clean calibration statistics and GPTQ Hessians
     that are reused here (calibration people only, tools/models/calib_set.py);
  2. landmark quantisation: GPTQ int8 weights, activations int16 on every op, heads 16x8, landmark output
     range fixed at +-512 px (lm_calib.LM_OUT_RANGE);
  3. detector: the variant chosen in tools/models/detector.py (fd_eval.json);
  4. Vela 5.2 (Himax settings) on both; copy the pre-Vela and Vela .tflite files, the Vela summary
     CSVs and per-layer CSVs into firmware/we2/models/;
  5. manifest: sha256, sizes, I/O tensor names / shapes / dtypes / scales / zero points, Vela arena and
     time estimates, CPU ops, flash offsets = the firmware's (app/dashpal_vision/common_config.h,
     DPV_FLASH_OFF_* and DPV_FLASH_SLOT_*), checked for 4 KiB alignment and slot size.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import quant as Q  # noqa: E402
import prelu_rewrite as R  # noqa: E402
import vela_run as V  # noqa: E402

FLASH_BASE = 0x200000
ALIGN = 4096
COMMON_CONFIG = C.ROOT / "firmware" / "we2" / "app" / "dashpal_vision" / "common_config.h"


def firmware_flash_map() -> dict:
    """{'detector': (offset, slot), 'landmarks': (offset, slot)} from common_config.h (the firmware owns the map)."""
    import re
    txt = COMMON_CONFIG.read_text()
    v = {k: int(x, 16) for k, x in re.findall(r"#define\s+(DPV_FLASH_(?:OFF|SLOT)_\w+)\s+\(?(0x[0-9a-fA-F]+)u?", txt)}
    return {"detector": (v["DPV_FLASH_OFF_DET"], v["DPV_FLASH_SLOT_DET"]), "landmarks": (v["DPV_FLASH_OFF_LMK"], v["DPV_FLASH_SLOT_LMK"])}


def io_info(path: Path) -> dict:
    it = C.interpreter(path)

    def one(d):
        s, z = d["quantization"]
        qp = d.get("quantization_parameters", {})
        return {"name": d["name"], "shape": [int(v) for v in d["shape"]], "dtype": np.dtype(d["dtype"]).name,
                "scale": float(s), "zero_point": int(z)}
    return {"inputs": [one(d) for d in it.get_input_details()], "outputs": [one(d) for d in it.get_output_details()]}


T9_SECTIONS = ("landmark_variants", "landmark_variants_note", "detector_int8_comparison", "detector_gate_note", "front_end_variants_e2e",
               "landmark_recommendation")


def carry_t9_sections(prev: dict, man: dict) -> list[str]:
    """Copy track T9's manifest sections from the previous manifest into the rebuilt one. A variant whose file no longer
    matches the rebuilt models[] entry it describes (landmarks_a16w8 against models[] 'landmarks', by sha256 of the Vela
    file and of the pre-Vela file) is marked stale: its gate results, time and arena describe the old file, so they are
    removed and the status says to re-run tools/models/qat/eval_qat.py and manifest_variants.py. The same holds for the
    detector comparison's int16_shipped row against models[] 'detector'. Returns the keys that went stale."""
    stale = []
    for k in T9_SECTIONS:
        if k in prev:
            man[k] = json.loads(json.dumps(prev[k]))
    cur = {m["key"]: m for m in man.get("models", [])}
    lm = cur.get("landmarks")
    for v in man.get("landmark_variants", []):
        if v.get("key") != "landmarks_a16w8" or lm is None:
            continue
        if v.get("sha256") != lm.get("sha256") or v.get("pre_vela_sha256") != lm.get("pre_vela_sha256"):
            stale.append(v["key"])
            keep = {x: v[x] for x in ("key", "file", "sha256", "pre_vela_file", "pre_vela_sha256") if x in v}
            v.clear()
            v.update(keep, stale=True, heldout_gates=None, vela_time_ms=None, arena_estimate_bytes=None,
                     status="stale: the landmarks model was rebuilt (sha256 differs from models[] 'landmarks'); its gate results, "
                            "time and arena were removed. Re-run tools/models/qat/eval_qat.py and manifest_variants.py.")
    det = cur.get("detector")
    row = (man.get("detector_int8_comparison") or {}).get("int16_shipped")
    if det is not None and row is not None and row.get("sha256") not in (None, det.get("pre_vela_sha256"), det.get("sha256")):
        stale.append("detector_int8_comparison.int16_shipped")
        row.clear()
        row.update(stale=True, status="stale: the detector was rebuilt; re-run tools/models/qat/det_int8.py and manifest_variants.py.")
    if stale:
        man["landmark_recommendation_stale"] = f"Rebuilt models changed {stale}; the T9 recommendation refers to the old files."
        print(f"WARNING: T9 manifest sections are stale for {stale}; re-run tools/models/qat/eval_qat.py and manifest_variants.py",
              file=sys.stderr)
    return stale


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--landmark-tag", choices=["clean", "cleanaug"], help="lm_calib.py tag (clean calibration)")
    ap.add_argument("--landmark-search", type=Path, help="first build only: mixed.py search JSON")
    ap.add_argument("--detector-tag", required=True)
    ap.add_argument("--landmark-precision", choices=["int16", "mixed"], default="int16")
    ap.add_argument("--out", type=Path, default=C.OUT)
    a = ap.parse_args()
    W, OUT = C.WORK, a.out
    OUT.mkdir(parents=True, exist_ok=True)
    lm_int = OUT / "face_landmarks_v2_dp_a16w8.tflite"
    calib_info = {}
    if a.landmark_tag:
        import lm_calib
        fp = lm_calib.CLE_FLOAT
        st, hess = pickle.loads((W / f"cache_{fp.stem}_minmax_{a.landmark_tag}.pkl").read_bytes())
        lm_calib.build(fp, st, hess, lm_int)
        calib_info = json.loads((W / f"lmc_{a.landmark_tag}.json").read_text())
        mode = "minmax"
    else:
        search = json.loads(a.landmark_search.read_text())
        fp = Path(search["float"])
        mode = search["mode"]
        cache = W / f"cache_{fp.stem}_{search['mode'].replace(':', '')}.pkl"
        st, hess = pickle.loads(cache.read_bytes())
        n_ops = len(C.load(fp).subgraphs[0].operators)
        int16 = set(range(n_ops)) if a.landmark_precision == "int16" else set(search["int16_ops"])
        Q.quantize(fp, lm_int, st, mode=search["mode"], int16_ops=int16, head_ops=Q.head_ops_of(fp), hess=hess)
    # 3. detector
    fd_int = OUT / "face_detector_dp_a16w8.tflite"
    shutil.copy(W / f"{a.detector_tag}.tflite", fd_int)
    # 4. Vela
    man = {"generated_by": "tools/models/build_final.py", "vela": "ethos-u-vela 5.2.0", "accelerator": V.ACCEL,
           "vela_config": "build_models_probe/himax_vela.ini", "system_config": V.SYSCFG, "memory_mode": V.MEMMODE,
           "estimates_note": "All times, cycles and SRAM figures are Vela compiler estimates on a PC; nothing ran on hardware.",
           "models": []}
    fmap = firmware_flash_map()
    for key, src, role in (("detector", fd_int, "BlazeFace short range 128x128, int16 activations / int8 weights (16x8) incl. heads, all on the NPU; input = pixel - 128 at 2/255 (offset folded into the first bias)"),
                           ("landmarks", lm_int, "FaceLandmarker v2 mesh 256x256, PReLU rewritten (dwmax + minmax), CLE 0.5, int16 activations / GPTQ int8 weights (16x8), all on the NPU; input = pixel - 128 at 1/255")):
        s = V.vela(src, key, outroot=W / "vela_final")
        if s["rc"] != 0:
            raise SystemExit(f"vela failed on {src}")
        vt = Path(s["compiled_tflite"])
        dst = OUT / vt.name
        shutil.copy(vt, dst)
        for csvf in (W / "vela_final" / key).glob("*.csv"):
            shutil.copy(csvf, OUT / csvf.name)
        size = dst.stat().st_size
        offset, slot = fmap[key]
        if offset % ALIGN or size > slot:
            raise SystemExit(f"{key}: {size} B at {offset:#x} does not fit the firmware slot ({slot} B) or is not 4 KiB aligned")
        entry = {"key": key, "role": role,
                 "file": dst.name, "sha256": C.sha256(dst), "bytes": size,
                 "pre_vela_file": src.name, "pre_vela_sha256": C.sha256(src), "pre_vela_bytes": src.stat().st_size,
                 "flash_offset": hex(offset), "flash_addr": hex(offset), "flash_end": hex(offset + size), "flash_slot_bytes": slot,
                 **io_info(src),
                 "vela": {k: s.get(k) for k in ("time_ms", "cycles_total", "cycles_npu", "cycles_flash", "sram_kib", "flash_kib",
                                                "npu_ops", "cpu_ops", "ethosu_custom_ops", "cpu_op_list", "cycles_by_op")},
                 "arena_estimate_bytes": int(round((s.get("sram_kib") or 0) * 1024)),
                 "cpu_ops": s.get("cpu_op_list", []),
                 "summary_csv": Path(s["summary_csv"]).name}
        man["models"].append(entry)
    man["flash_layout_note"] = ("Offsets and slots are the firmware's (firmware/we2/app/dashpal_vision/common_config.h, DPV_FLASH_OFF_* / "
                                "DPV_FLASH_SLOT_*); this manifest copies them. Change them there first, then rebuild this manifest.")
    man["landmark_quant"] = {"activation_range": mode, "precision": "int16" if a.landmark_tag else a.landmark_precision,
                             "weights": "int8 per channel, GPTQ rounding",
                             "output_range": "Identity fixed at +-512 px (scale 512/32767)" if a.landmark_tag else "calibrated",
                             "calibration": calib_info.get("counts"), "calibration_dropped_heldout_subject_rows": calib_info.get("dropped_heldout_subject_rows"),
                             "calibration_people": "LBW subjects 01-20, 100-Driver P001-P070 (held-out: LBW 21-28, 100-Driver P071-P100)",
                             "float_graph": "face_landmarks_detector.tflite fp16->fp32, PReLU rewrite inner=dwmax stream=minmax, CLE power 0.5 "
                                            "(float32 rounding differences only: max 1.7e-4 px on Identity versus the original)"}
    man["detector_quant"] = {"variant": a.detector_tag, "activation_range": "pctl:99.99", "weights": "int8 per channel, GPTQ rounding",
                             "classifier_range": "classificators (and the head tensors tied to it) fixed at +-100 logits, MediaPipe's clip"
                             if "cls100" in a.detector_tag else "calibrated",
                             "score_threshold_note": "score >= 0.5 is logit >= 0, i.e. q >= 0 on the int16 classificators output; "
                                                     "q = 0 covers logits within +-0.0015 of 0" if "cls100" in a.detector_tag else ""}
    man["outputs_note"] = ("Landmark outputs: Identity (1434 = 478 x (x, y, z), 256-px crop units) int16, Identity_1 presence logit int16 "
                           "(apply the sigmoid on the CPU), Identity_2 tongue score (unused). Detector outputs: regressors [1,896,16] and "
                           "classificators [1,896,1] (logits) int16. Real value = scale * (q - zero_point).")
    old = OUT / "models_manifest.json"
    if old.is_file():   # keep track T9's variant listing (tools/models/qat/manifest_variants.py) across rebuilds
        carry_t9_sections(json.loads(old.read_text()), man)
    C.write_json(OUT / "models_manifest.json", man)
    print(json.dumps({m["key"]: (m["file"], m["vela"]["time_ms"], m["vela"]["sram_kib"], m["flash_offset"]) for m in man["models"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
