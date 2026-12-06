#!/usr/bin/env python3
"""Write firmware/we2/app/dashpal_vision/dpv_models_info.h and build/flash_plan.json from the model manifests.

For each of the four models (detector, landmarks, gaze graph A, gaze graph B) it records the Vela-compiled file, its size,
its SHA-256 and its flash offset. The firmware hashes the same number of bytes from flash at boot, sends the first 8 bytes
of each hash in HELLO and raises the "model hash" error flag on a mismatch. flash.sh reads the flash plan.

Sources, in order:
  firmware/we2/models/models_manifest.json   (track T1; detector and landmark model; schema read loosely, see _t1_entries)
  firmware/we2/models/gaze_manifest.json     (track T2; graphs A and B, keys vela_file / vela_sha256 / vela_bytes)
A model without a manifest entry or file gets size 0 (the firmware then only checks that a model is present in flash).

Flash offsets: one source, app/dashpal_vision/common_config.h (DPV_FLASH_OFF_* / DPV_FLASH_SLOT_*; the firmware track owns
the memory map). The manifests carry the same values (T1's models_manifest.json copies them: "flash_offset" / "flash_addr",
"flash_slot_bytes"); a manifest value that differs fails the build, so the two cannot drift apart. A manifest without an
offset (today: T2's gaze_manifest.json) is fine. The offsets go into dpv_models_info.h (the firmware reads them from there)
and build/flash_plan.json (flash.sh). The script also fails if a model is larger than its slot, an offset is not 4 KiB
aligned, lies below 0x200000 (the firmware image), runs past the 16 MiB flash, or two slots overlap.

Arena checks (estimates from the manifests against app/dashpal_vision/dpv_config.h): the build fails if a model's
arena estimate exceeds DPV_ARENA_BYTES, or if the detector's or a gaze graph's estimate exceeds DPV_ARENA_SHARED_LIMIT
(those run while a camera frame sits at the top of the arena). Estimates: T1 "arena_estimate_bytes"; T2 Vela "sram_kib"
of the deployed (flash) layout.

Landmark model variant (track T10): the build carries one of two landmark models, picked by the environment variable
DPV_LMK_VARIANT (default a16w8): "a16w8" (int16 activations, T1's shipped model) or "qat8" (int8 activations, track T9 may
add it to models_manifest.json; any manifest entry whose key, role or file name contains "qat8"). The choice goes into
dpv_build_cfg.h (DPV_LMK_VARIANT_QAT8, read by dpv_config.h for the memory plan) and into dpv_models_info.h (which landmark
file is hashed). A landmark entry that failed its gates (status starting with "failed", or heldout_gates.
passes_gates_1_2_day_and_night false; T9's qat8 is one) is refused: the generator exits 1 unless DPV_ALLOW_FAILED_LMK=1 is
set, and then it prints a warning and writes DPV_LMK_FAILS_GATES 1 into dpv_build_cfg.h (use: memory-plan builds only).
Without a qat8 entry a qat8 build still works for the memory plan: the landmark entry then has no file
(size 0: presence check only) and T1's estimate (768 KiB arena) is used, with a warning.

CPU operators: every CPU operator a manifest lists must be in the firmware's op resolver (dpv_tflm.cc: ETHOSU and the gaze
graphs' int16 BATCH_MATMUL by default; the legacy set of T6 with DPV_OPS_LEGACY=1). The build fails otherwise.

usage: gen_models_info.py [--check]   (--check: exit 1 if a generated header on disk is out of date, write nothing)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "firmware" / "we2" / "models"
APP = ROOT / "firmware" / "we2" / "app" / "dashpal_vision"
HEADER = APP / "dpv_models_info.h"
BUILD_CFG = APP / "dpv_build_cfg.h"
VARIANTS = ("a16w8", "qat8")
QAT8_ARENA_ESTIMATE = 768 * 1024      # track T1 section 9 (estimate for an int8-activation landmark model)
RESOLVER_CPU_OPS = {"BATCH_MATMUL"}   # dpv_tflm.cc default resolver besides ETHOSU
RESOLVER_CPU_OPS_LEGACY = RESOLVER_CPU_OPS | {"PAD", "CONV_2D", "DEPTHWISE_CONV_2D", "DEQUANTIZE", "QUANTIZE", "LOGISTIC",
                                              "RESHAPE", "CONCATENATION", "DP_PRELU"}
PLAN = ROOT / "firmware" / "we2" / "build" / "flash_plan.json"
ROLES = ["detector", "landmarks", "gaze_a", "gaze_b"]


def default_slots() -> dict[str, int]:
    """Space reserved for a model of unknown size (common_config.h DPV_FLASH_SLOT_*)."""
    txt = (APP / "common_config.h").read_text()
    get = lambda n: int(re.search(rf"#define {n} \((0x[0-9A-Fa-f]+)u\)", txt).group(1), 16)  # noqa: E731
    g = get("DPV_FLASH_SLOT_GAZE")
    return {"detector": get("DPV_FLASH_SLOT_DET"), "landmarks": get("DPV_FLASH_SLOT_LMK"), "gaze_a": g, "gaze_b": g}


def default_offsets() -> dict[str, int]:
    txt = (APP / "common_config.h").read_text()
    get = lambda n: int(re.search(rf"#define {n} (0x[0-9A-Fa-f]+)u", txt).group(1), 16)  # noqa: E731
    return {"detector": get("DPV_FLASH_OFF_DET"), "landmarks": get("DPV_FLASH_OFF_LMK"),
            "gaze_a": get("DPV_FLASH_OFF_GAZE_A"), "gaze_b": get("DPV_FLASH_OFF_GAZE_B")}


FLASH_MIN, FLASH_END = 0x200000, 0x1000000


def variant() -> str:
    v = os.environ.get("DPV_LMK_VARIANT", "a16w8").strip().lower() or "a16w8"
    if v not in VARIANTS:
        raise SystemExit(f"DPV_LMK_VARIANT must be one of {VARIANTS}, not {v!r}")
    return v


def config_values(var: str | None = None) -> dict[str, int]:
    """DPV_ARENA_BYTES and DPV_ARENA_SHARED_LIMIT as dpv_config.h computes them for the variant (default: the selected one)."""
    var = var or variant()
    txt = (APP / "dpv_config.h").read_text()

    def num(name: str) -> int:
        m = re.search(rf"#define {name} \(?([0-9u *+/()-]+?)\)?\s*(/\*|$)", txt, re.M)
        assert m, name
        return int(eval(m.group(1).replace("u", ""), {"__builtins__": {}}))  # simple integer expression

    arenas = re.findall(r"#define DPV_ARENA_BYTES_DEFAULT \(([0-9u *]+)\)", txt)
    stages = re.findall(r"#define DPV_LMK_STAGE_BYTES \(?([0-9u *]+)\)?", txt)
    # branches in order: DPV_FRAME_SPLIT (track L item 5, optional), qat8, a16w8
    assert len(arenas) == len(stages) and len(arenas) in (2, 3), "dpv_config.h: expected [split,] qat8, a16w8 branches"
    ev = lambda e: int(eval(e.replace("u", ""), {"__builtins__": {}}))  # noqa: E731
    split = len(arenas) == 3 and var != "qat8" and "-DDPV_FRAME_SPLIT=1" in os.environ.get("DPV_EXTRA_COPT", "")
    i = 0 if split else (len(arenas) - 2 if var == "qat8" else len(arenas) - 1)
    arena, stage = ev(arenas[i]), ev(stages[i])
    a32 = lambda x: (x + 31) & ~31  # noqa: E731
    frame = num("DPV_CAM_W") * num("DPV_CAM_H") * 3 // 2
    if split and "-DDPV_FRAME_Y_MAIN=1" in os.environ.get("DPV_EXTRA_COPT", ""):
        arena -= a32(num("DPV_CAM_W") * num("DPV_CAM_H"))   # F3 placement option: the Y plane in main SRAM
    shared = arena if (var == "qat8" or split) else arena - a32(frame) - a32(stage)
    return {"arena": arena, "shared": shared}


def _addr(v) -> int | None:
    if v is None:
        return None
    return int(v, 0) if isinstance(v, str) else int(v)


def _t1_entries(m: dict, var: str | None = None) -> dict[str, dict]:
    """Find detector / landmark entries in T1's manifest without assuming its exact layout: any dict (nested anywhere) with
    a file name ending in .tflite, classified by its key, role or name. Landmark entries are matched to the variant: "qat8"
    in the tag for qat8, otherwise the first landmark entry without "qat8"."""
    var = var or variant()
    out: dict[str, dict] = {}
    lmk: list[tuple[str, dict]] = []

    def visit(key: str, v):
        if isinstance(v, dict):
            f = v.get("vela_file") or v.get("file") or v.get("path")
            if isinstance(f, str) and f.endswith(".tflite"):
                tag = " ".join(str(x) for x in (key, v.get("key", ""), v.get("role", ""), v.get("name", ""), f)).lower()
                if re.search(r"landmark|lmk|mesh", tag):
                    lmk.append((tag, v))
                elif "det" in tag and "detector" not in out:
                    out["detector"] = v
            for k, x in v.items():
                visit(str(k), x)
        elif isinstance(v, list):
            for i, x in enumerate(v):
                visit(key, x)

    visit("", m)
    for tag, v in lmk:
        if (var == "qat8") == ("qat8" in tag):
            out["landmarks"] = v
            break
    return out


def manifest_cpu_ops() -> dict[str, list[str]]:
    """CPU operators each model leaves to the CPU, from the manifests (T1 cpu_op_list, T2 Vela cpu_ops)."""
    ops: dict[str, list[str]] = {}
    p = MODELS / "models_manifest.json"
    if p.exists():
        for role, e in _t1_entries(json.loads(p.read_text())).items():
            lst = (e.get("vela") or {}).get("cpu_op_list") or e.get("cpu_ops") or []
            ops[role] = [str(x).upper() for x in lst]
    p = MODELS / "gaze_manifest.json"
    if p.exists():
        res = json.loads(p.read_text()).get("vela", {}).get("results", {})
        for g in ("A", "B"):
            names = res.get(f"{g}_flash", {}).get("cpu_ops", [])
            ops[f"gaze_{g.lower()}"] = ["BATCH_MATMUL" if "matmul" in n.lower() else n.upper() for n in names]
    return ops


def failed_gates(e: dict) -> bool:
    """True if a manifest landmark entry is marked as failing its gates (T9's landmark_variants fields)."""
    st = str(e.get("status", "")).strip().lower()
    hg = e.get("heldout_gates")
    return st.startswith("failed") or st.startswith("stale") or (isinstance(hg, dict) and hg.get("passes_gates_1_2_day_and_night") is False)


def allow_failed() -> bool:
    return os.environ.get("DPV_ALLOW_FAILED_LMK", "0").strip() == "1"


def collect() -> dict[str, dict]:
    offs = default_offsets()
    slots = default_slots()
    entries: dict[str, dict] = {}
    p = MODELS / "models_manifest.json"
    if p.exists():
        entries.update(_t1_entries(json.loads(p.read_text())))
    p = MODELS / "gaze_manifest.json"
    gaze_vela = {}
    if p.exists():
        gm = json.loads(p.read_text())
        gaze_vela = gm.get("vela", {}).get("results", {})
        g = gm.get("graphs", {})
        if "A" in g:
            entries["gaze_a"] = g["A"]
        if "B" in g:
            entries["gaze_b"] = g["B"]
    var = variant()
    if var == "qat8" and "landmarks" not in entries:
        print("WARNING: DPV_LMK_VARIANT=qat8 but models_manifest.json has no qat8 landmark model: the build uses T1's arena "
              f"estimate ({QAT8_ARENA_ESTIMATE} B) and only checks that some landmark model is in flash", file=sys.stderr)
        entries["landmarks"] = {"arena_estimate_bytes": QAT8_ARENA_ESTIMATE}
    lmk_failed = failed_gates(entries.get("landmarks", {}))
    if lmk_failed:
        msg = (f"the selected landmark model (DPV_LMK_VARIANT={var}: {entries['landmarks'].get('file')}) is marked as failing its "
               f"gates in models_manifest.json (status: {entries['landmarks'].get('status')!r})")
        if not allow_failed():
            raise SystemExit(f"ERROR: {msg}. It is not a usable landmark model for this product. Set DPV_ALLOW_FAILED_LMK=1 only "
                             "for a memory-plan build.")
        print("WARNING " * 4 + f"\nWARNING: {msg}. DPV_ALLOW_FAILED_LMK=1: building anyway, with DPV_LMK_FAILS_GATES 1 in "
              "dpv_build_cfg.h. Do not ship this image.", file=sys.stderr)
    info = {}
    for role in ROLES:
        e = entries.get(role, {})
        f = e.get("vela_file") or e.get("file") or e.get("path")
        path = (MODELS / Path(f).name) if f else None
        size, sha = 0, ""
        if path is not None and path.exists():
            data = path.read_bytes()
            size, sha = len(data), hashlib.sha256(data).hexdigest()
        proposed = _addr(e.get("flash_offset", e.get("flash_addr")))
        proposed_slot = _addr(e.get("flash_slot_bytes"))
        arena_est = e.get("arena_estimate_bytes")
        if arena_est is None and role.startswith("gaze_") and gaze_vela:
            r = gaze_vela.get(role[-1].upper() + "_flash", {})
            arena_est = int(round(r["sram_kib"] * 1024)) if "sram_kib" in r else None
        info[role] = {"file": str(path.relative_to(ROOT)) if path is not None and path.exists() else None,
                      "bytes": size, "sha256": sha, "flash_off": offs[role], "flash_slot": slots[role],
                      "manifest_flash_off": proposed, "manifest_flash_slot": proposed_slot, "arena_estimate_bytes": arena_est}
    info["landmarks"]["fails_gates"] = lmk_failed
    return info


def check(info: dict[str, dict]) -> list[str]:
    """Flash layout and arena problems (empty = fine)."""
    errs = []
    spans = []
    for role in ROLES:
        i = info[role]
        off, slot = i["flash_off"], i["flash_slot"]
        if i["manifest_flash_off"] is not None and i["manifest_flash_off"] != off:
            errs.append(f"{role}: manifest flash offset 0x{i['manifest_flash_off']:x} differs from common_config.h 0x{off:x}")
        if i["manifest_flash_slot"] is not None and i["manifest_flash_slot"] != slot:
            errs.append(f"{role}: manifest flash slot 0x{i['manifest_flash_slot']:x} differs from common_config.h 0x{slot:x}")
        if i["bytes"] > slot:
            errs.append(f"{role}: {i['bytes']} B does not fit its flash slot ({slot} B)")
        n = slot
        if off % 0x1000:
            errs.append(f"{role}: flash offset 0x{off:x} is not 4 KiB aligned")
        if off < FLASH_MIN or off + n > FLASH_END:
            errs.append(f"{role}: 0x{off:x}..0x{off + n:x} is outside 0x{FLASH_MIN:x}..0x{FLASH_END:x}")
        spans.append((off, off + n, role))
    spans.sort()
    for (a0, a1, ra), (b0, b1, rb) in zip(spans, spans[1:]):
        if b0 < a1:
            errs.append(f"{ra} (0x{a0:x}..0x{a1:x}) overlaps {rb} (0x{b0:x}..0x{b1:x})")
    cfg = config_values()
    for role in ROLES:
        est = info[role]["arena_estimate_bytes"]
        if est is None:
            continue
        limit = cfg["arena"] if role == "landmarks" else cfg["shared"]
        name = "DPV_ARENA_BYTES" if role == "landmarks" else "DPV_ARENA_SHARED_LIMIT"
        if est > limit:
            errs.append(f"{role}: arena estimate {est} B exceeds {name} = {limit} B (dpv_config.h)")
    legacy = os.environ.get("DPV_OPS_LEGACY", "0") == "1"
    have = RESOLVER_CPU_OPS_LEGACY if legacy else RESOLVER_CPU_OPS
    for role, ops in manifest_cpu_ops().items():
        missing = sorted(set(ops) - have)
        if missing:
            errs.append(f"{role}: CPU operators {missing} are not in the firmware's op resolver (dpv_tflm.cc)")
    return errs


def build_cfg(info: dict[str, dict]) -> str:
    var = variant()
    est = lambda r: info[r]["arena_estimate_bytes"] or 0  # noqa: E731
    return "\n".join([
        "/* Generated by tools/we2/gen_models_info.py (DPV_LMK_VARIANT) from the model manifests. Do not edit. */",
        "#ifndef DPV_BUILD_CFG_H", "#define DPV_BUILD_CFG_H", "",
        f"#define DPV_LMK_VARIANT_QAT8 {1 if var == 'qat8' else 0}   /* landmark model: {var} */",
        f"#define DPV_LMK_VARIANT_NAME \"{var}\"",
        f"#define DPV_LMK_MODEL_IN_MANIFEST {1 if info['landmarks']['file'] else 0}",
        f"#define DPV_LMK_FAILS_GATES {1 if info['landmarks'].get('fails_gates') else 0}   /* 1: the landmark model failed its gates "
        "(models_manifest.json); memory-plan build only, do not ship */",
        "/* arena estimates from the manifests (Vela), bytes */",
        f"#define DPV_EST_ARENA_DET {est('detector')}u",
        f"#define DPV_EST_ARENA_LMK {est('landmarks')}u",
        f"#define DPV_EST_ARENA_GAZE_A {est('gaze_a')}u",
        f"#define DPV_EST_ARENA_GAZE_B {est('gaze_b')}u",
        "", "#endif /* DPV_BUILD_CFG_H */", ""])


def header(info: dict[str, dict]) -> str:
    lines = ["/* Generated by tools/we2/gen_models_info.py from the model manifests. Do not edit. */",
             "#ifndef DPV_MODELS_INFO_H", "#define DPV_MODELS_INFO_H", "", "#include <stdint.h>", "",
             "typedef struct {", "    uint32_t flash_off;   /* offset in the QSPI flash */",
             "    uint32_t bytes;       /* expected file size (0 = unknown: only presence is checked) */",
             "    uint8_t sha256[32];   /* expected SHA-256 of the file */", "} dpv_model_info_t;", "",
             "/* order: detector, landmarks, gaze graph A, gaze graph B (DPV_MODEL_* in dpv_tflm.h) */",
             "static const dpv_model_info_t DPV_MODEL_INFO[4] = {"]
    for role in ROLES:
        i = info[role]
        h = bytes.fromhex(i["sha256"]) if i["sha256"] else bytes(32)
        hs = ", ".join(f"0x{b:02x}" for b in h)
        lines.append(f"    {{0x{i['flash_off']:06x}u, {i['bytes']}u, {{{hs}}}}},   /* {role}: {i['file'] or 'no file yet'} */")
    lines += ["};", "", "#endif /* DPV_MODELS_INFO_H */", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    info = collect()
    errs = check(info)
    for e in errs:
        print(f"ERROR: {e}", file=sys.stderr)
    if errs:
        return 1
    text = header(info)
    cfg_text = build_cfg(info)
    if a.check:
        ok = HEADER.exists() and HEADER.read_text() == text and BUILD_CFG.exists() and BUILD_CFG.read_text() == cfg_text
        return 0 if ok else 1
    HEADER.write_text(text)
    BUILD_CFG.write_text(cfg_text)
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(info, indent=1) + "\n")
    cfg = config_values()
    for role in ROLES:
        i = info[role]
        est = i["arena_estimate_bytes"]
        est_s = f", arena est. {est} B" if est is not None else ""
        src = "manifest agrees" if i["manifest_flash_off"] is not None else "no manifest offset"
        print(f"{role:10s} 0x{i['flash_off']:06x} ({src}) {i['bytes']:8d} B  {i['file'] or '(no file yet)'}{est_s}")
    print(f"landmark variant {variant()}: arena {cfg['arena']} B, limit for the detector and gaze graphs {cfg['shared']} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
