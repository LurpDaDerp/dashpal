"""Sealed scoring #2 (PROTOCOL section 9 row 2, amendment 8 = section 17) of the fixed configuration E1, and its dry run on
validation subjects. A REPORT, not a choice (build_orch/REPORTS.md M7.27): no number written here feeds a fit, a threshold or a
choice.

E1 = V9_R192 all-tune ridge (build_models/gaze/rt3/W_ridge_v9r192.npz, key 'all') + bins_gate ship fit
(build_models/gaze/rt3/chead_bins_gate.npz), combined by the gz 3 rule (unit mean of the two heads' unit camera vectors; eye head
invalid -> the ridge alone; ridge invalid -> the frame invalid; host reference tools/gaze_eval/g5_combo.combine), on the F4 front
end (R192 parts a / b / h + E64m eye net), EAR source 2. Lines: V9_R192, bins_gate, E1 (E1 is the configuration; the two heads
are its parts, reported beside it; nothing is decided from any line).

Device path (host device-path): PROTOCOL 4 stills (tools/gaze_eval/devpath.py: one similarity, tracker reset per still, 3-8 feeds,
last FRAME kept, erratum 9a) through the pinned F4 E1 host twin (build_we2app_f4e1/libdpv_host.so sha256 a2d6b1a4..., copied to
build_models/gaze/devpath/sealed2_lib/) with the product switches of the board subset ('x lm 192', 'x gz 3', 'x gzr 1', 'x trk 1',
'x roi 0'; the 'cam' lines change only the sensor and have no host equivalent), mapped by tools/hw/inject_face.host_pre_plan.
Per still the cache keeps the FRAME, the merged landmarks (lm), the mesh's own landmarks (lm_mesh) and the eye-net ok flags, and
the gaze stage re-run on the frame's own inputs with head 1 (C head = V9_R192), 2 (eye head = bins_gate) and 3 (E1)
(dpvh_gaze_rerun).
Headline per head: G5's host chain (tools/gaze_eval/g5_devpath: v9_inputs + v9_predict with key 'all'; r192_features +
chead_predict on chead_bins_gate.npz; g5_combo.combine) on the cached device fields. Parity line: the twin's own C heads
(re-runs 1 / 2 / 3 and the FRAME gaze, which is E1 in gz 3) against the host chain, per still.
IVGaze (no intrinsics): every head's ray-frame output is taken to the camera with the annotated ray (PROTOCOL 3), E1 combined
in the device camera frame first, as the device does, then converted with the FRAME ray.
Float-only sets (MobilePoG, RGBDGaze, Gaze4HRI; no image adapter, "host float"): G5's float chain (g5_engine._frame_inputs on the
record's float MediaPipe landmarks: V9_R192 on the 98 float tokens with the record's face-matrix head; bins_gate on rt3 features
of the float landmarks in both slots, the eye-net slot and the mesh slot; ray from the float outer-corner midpoint with the
record's K, nominal K where missing); E1 combined from those.

Runs once: the PROTOCOL 9 row 2 is appended AND committed before any sealed row is rendered; the command refuses if row 2 exists
or the output exists. Dry run (dry): validation subjects only (LBW 10, MPIIFaceGaze p13, MobilePoG s01), its own cache and output,
no log row, with checks: host chain against the twin's C heads, against the pool_k_f4 caches of the same rows, and the board
subset code against build_hw/inject/val200_f4e1.npz (the E1 twin's earlier stills, bit for bit).

  .venv-models/bin/python -B -m tools.gaze_eval.sealed_e1 dry [--procs 8]
  .venv-models/bin/python -B -m tools.gaze_eval.sealed_e1 run [--procs 8]
  .venv-models/bin/python -B -m tools.gaze_eval.sealed_e1 board                    # build_hw/inject/sealed600_e1.npz
  .venv-models/bin/python -B -m tools.gaze_eval.sealed_e1 lbwseq                   # sealed LBW frame index for devseq (no engine)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol

WT = Path(__file__).resolve().parents[2]
RES = WT / "tools/models/gaze/results/rt3/sealed2"
OUT = RES / "sealed2_e1.json"
ROWS_OUT = RES / "sealed2_e1_valid_rows.json"
DRY_OUT = RES / "dryval_e1.json"
DRY_ROWS_OUT = RES / "dryval_e1_valid_rows.json"
LIB_SRC = WT / "build_we2app_f4e1/libdpv_host.so"
SHA_LIB = "a2d6b1a478cf231f57b5a6a37d926c51776e00fb3d2cee4b16fbfb0fff2556e5"
LIB = WT / "build_models/gaze/devpath/sealed2_lib/libdpv_host_f4e1_a2d6b1a478cf.so"
V9W = WT / "build_models/gaze/rt3/W_ridge_v9r192.npz"
SHA_V9W = "a37dace8c234bfd88856886fe5cf32ac4da487189b51419920a29e044a225432"
CHEAD = WT / "build_models/gaze/rt3/chead_bins_gate.npz"
SHA_CHEAD = "659a07074a7b4ee5bc5cff4c75272e6225529bec2ebd693bc7cb03ce3bb75adc"
PRE = ["x lm 192", "x gz 3", "x gzr 1", "x trk 1", "x roi 0", "cam vts 1312", "cam aec 1308"]
DEVICE_SETS = ("lbw", "mpiifacegaze", "sjtugaze", "ivgaze")
FLOAT_SETS = ("mobilepog", "rgbdgaze", "gaze4hri")
BOARD_SETS = ("lbw", "mpiifacegaze")
BOARD_OUT = WT / "build_hw/inject/sealed600_e1.npz"
DRY_BOARD_OUT = WT / "build_hw/inject/dryval_e1_board.npz"
BOARD_N = 40
SEED = 20261205
DRY_SUBJECTS = {"lbw": ["10"], "mpiifacegaze": ["p13"]}
DRY_FLOAT = {"mobilepog": ["s01"]}
HEADS = ("V9_R192", "bins_gate", "E1")
LOG_HEAD = "| # | Date | Commit of the scored configuration |"
PROTOCOL_MD = WT / "docs/gaze_eval/PROTOCOL.md"
SEALED_SEQ = WT / "build_engine/sealed"          # sealed LBW frame index (lbwseq); never in build_engine/streams


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pinned():
    """Pin the F4 E1 twin library (hash checked) and check the two weight files. Returns the pinned lib path."""
    if not LIB.exists():
        if sha256(LIB_SRC) != SHA_LIB:
            raise SystemExit(f"{LIB_SRC} does not hash to {SHA_LIB}")
        LIB.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(LIB_SRC, LIB)
    for p, h in ((LIB, SHA_LIB), (V9W, SHA_V9W), (CHEAD, SHA_CHEAD)):
        if sha256(p) != h:
            raise SystemExit(f"{p} does not hash to {h}")
    return LIB


def _ifmod():
    sys.path.insert(0, str(WT / "tools/hw"))
    import inject_face as IF
    return IF


def host_calls():
    """The product switches as host calls (inject_face.host_pre_plan, the same mapping the board subset's twin uses)."""
    return [[fn, list(args)] for fn, args in _ifmod().host_pre_plan(PRE) if fn != "skip"]


def f4_models():
    IF = _ifmod()
    return {k: (str(WT / p) if isinstance(p, str) else p) for k, p in IF.F4_PARTS.items()}


def variant(dry):
    from tools.gaze_eval import devpath as D
    lib = pinned()
    return dict(D.SHIPPED, name="dryval2_e1" if dry else "sealed2_e1", lib=str(lib), f4=f4_models(), host_calls=host_calls(),
                reruns=[1, 2, 3], lib_sha256=SHA_LIB, pre=PRE)


# ------------------------------------------------------------------------------------------------ protocol log (runs once)
def log_row(sets_dev, sets_float, scoring_commit, evidence, date):
    return (f"| 2 | {date} | E1 = V9_R192 all-tune ridge (`W_ridge_v9r192.npz` 'all', sha256 {SHA_V9W[:8]}) + bins_gate ship fit "
            f"(`chead_bins_gate.npz`, sha256 {SHA_CHEAD[:8]}), gz 3 unit-mean rule, F4 front end (R192 + E64m), EAR source 2; host "
            f"twin `build_we2app_f4e1/libdpv_host.so` sha256 {SHA_LIB[:12]} (pinned copy), switches {', '.join(PRE[:5])}; scoring "
            f"code {scoring_commit} | Sealed scoring #2, a REPORT, not a choice (REPORTS M7.27; amendment 8, section 17): lines "
            f"V9_R192, bins_gate and E1, host device-path (G5 host chain on the twin's cached fields; the twin's own C heads as a "
            f"parity line); host float only for {', '.join(sets_float)} (no image adapter). Nothing is decided from any line | "
            f"{', '.join(sets_dev + sets_float)} | `{evidence}` | dashpal-impl (sealed-scoring #2 agent) |")


def logged_row(text, k):
    lines = text.splitlines()
    if not any(ln.startswith(LOG_HEAD) for ln in lines):
        raise SystemExit("PROTOCOL.md section 9 table not found")
    i = next(j for j, ln in enumerate(lines) if ln.startswith(LOG_HEAD))
    j = i + 2
    while j < len(lines) and lines[j].startswith("|"):
        if lines[j].startswith(f"| {k} |"):
            return True
        j += 1
    return False


def append_row2(row):
    """Append row 2 after row 1 of the PROTOCOL 9 table (cli.append_sealed_log refuses once row 1 exists); refuse if row 2 exists
    or row 1 does not."""
    text = PROTOCOL_MD.read_text()
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(LOG_HEAD))
    j = i + 2
    seen1 = False
    while j < len(lines) and lines[j].startswith("|"):
        if lines[j].startswith("| 2 |"):
            raise SystemExit("PROTOCOL.md already logs sealed scoring #2; it may run only once")
        seen1 |= lines[j].startswith("| 1 |")
        j += 1
    if not seen1:
        raise SystemExit("PROTOCOL.md section 9 has no row 1")
    lines.insert(j, row)
    PROTOCOL_MD.write_text("\n".join(lines) + ("\n" if text.endswith("\n") else ""))


def commit_log_row(sets_dev, sets_float, evidence):
    commit = subprocess.run(["git", "-C", str(WT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    row = log_row(sets_dev, sets_float, commit, evidence, time.strftime("%Y-%m-%d"))
    append_row2(row)
    rel = str(PROTOCOL_MD.relative_to(WT))
    msg = ("Protocol: sealed scoring #2 (configuration E1; a report, not a choice) logged in section 9 before any sealed row is "
           "rendered")
    r = subprocess.run(["flock", str(WT / "build_orch/git.lock"), "git", "-C", str(WT), "commit", "-q", "-m", msg, "--", rel],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"log row appended but not committed: {r.stderr.strip()}; nothing was scored")
    if not logged_row(subprocess.run(["git", "-C", str(WT), "show", f"HEAD:{rel}"], capture_output=True, text=True).stdout, 2):
        raise SystemExit("the committed PROTOCOL.md has no row 2; nothing was scored")
    return commit, row


# ------------------------------------------------------------------------------------------------ heads (G5 host chain)
def _load_heads():
    with np.load(V9W, allow_pickle=False) as z:
        Wz = {k: z[k] for k in z.files}
    return Wz


def _reray(g_cam, ray_from, ray_to):
    """A camera vector computed with ray_from, re-expressed with ray_to (g_ray = Rn(ray_from) g; g' = Rn(ray_to)^T g_ray)."""
    out = np.full_like(g_cam, np.nan)
    ok = np.isfinite(g_cam).all(1) & np.isfinite(ray_from).all(1) & np.isfinite(ray_to).all(1)
    if ok.any():
        out[ok] = G.cam_from_ray(G.ray_from_cam(g_cam[ok], G.unit(ray_from[ok])), G.unit(ray_to[ok]))
    return out


def heads_device(c, ray_policy="device", procs=8):
    """V9_R192, bins_gate and E1 (camera frame, NaN where invalid) on a devpath cache dict, by G5's host chain (g5_devpath.predict
    with the ship fits). Also the head rotation each head used (ray frame) and its ray, for the head/eye split."""
    from tools.gaze_eval import g5_combo as GC
    from tools.gaze_eval import g5_devpath as GD
    from tools.gaze_eval.a1_ceiling import ray_rotation
    Wz = _load_heads()
    n = len(c["flags"])
    flags = c["flags"].astype(int)
    face = (flags & 1) > 0
    lm_e = np.where(face[:, None, None], c["lm"], np.nan).astype(np.float32)
    lm_r = np.where(face[:, None, None], c["lm_mesh"], np.nan).astype(np.float32)
    K = c["lens"][:, :4].astype(np.float64)
    X, V, Hr, ray_b, okb, _ = GD.r192_features(lm_e, lm_r, K, procs)
    Fv, iod, Hv, ray9, okv = GD.v9_inputs(lm_e, c["ray"], c["head_R"], c["flags"])
    gV = np.full((n, 3), np.nan)
    gB = np.full((n, 3), np.nan)
    i = np.flatnonzero(okv)
    if len(i):
        gV[i] = GD.v9_predict(Wz, "all", Fv[i], Hv[i], ray9[i])
    i = np.flatnonzero(okb)
    if len(i):
        gB[i] = GD.chead_predict("bins_gate", X[i], V[i], Hr[i], ray_b[i], CHEAD.name)
    e1, _, both = GC.combine(gV, gB)
    R9 = np.full((n, 3, 3), np.nan)
    hR = c["head_R"].astype(np.float64).reshape(-1, 3, 3)
    ok9 = np.isfinite(ray9).all(1) & np.isfinite(hR).all((1, 2))
    R9[ok9] = ray_rotation(G.unit(ray9[ok9])) @ hR[ok9]
    out = {"V9_R192": dict(g=gV, R=R9, ray=ray9), "bins_gate": dict(g=gB, R=Hr, ray=ray_b), "E1": dict(g=e1, R=R9, ray=ray9)}
    if ray_policy == "annot":
        ra = c["ray_annot"].astype(np.float64)
        for h in out.values():
            h["g"] = _reray(h["g"], h["ray"], ra)
    diag = dict(rows=int(n), face=int(face.sum()), v9_valid=int(np.isfinite(gV).all(1).sum()), bins_valid=int(np.isfinite(gB).all(1).sum()),
                e1_both_heads=int(both.sum()), e1_ridge_only=int((np.isfinite(gV).all(1) & ~both).sum()),
                bins_only_frame_invalid=int((np.isfinite(gB).all(1) & ~np.isfinite(gV).all(1)).sum()))
    return out, diag


def _angstats(a, b):
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if not ok.any():
        return dict(n=0)
    e = G.ang_err(G.unit(a[ok]), G.unit(b[ok]))
    return dict(n=int(ok.sum()), median=float(np.median(e)), p99=float(np.percentile(e, 99)), max=float(e.max()), mean=float(e.mean()))


def twin_parity(c, heads, ray_policy):
    """The twin's own C heads (dpvh_gaze_rerun 1 / 2 / 3, the FRAME gaze = E1 in gz 3) against the host chain, per still."""
    ra = c["ray_annot"].astype(np.float64)
    ray_fr = c["ray"].astype(np.float64)
    out = {}
    for hd, name in ((1, "V9_R192"), (2, "bins_gate"), (3, "E1")):
        g = c[f"rr{hd}_gaze"].astype(np.float64)
        if ray_policy == "annot":
            g = _reray(g, ray_fr, ra)
        h = heads[name]["g"]
        out[name] = dict(c_head=f"dpvh_gaze_rerun head {hd}", angle_deg=_angstats(g, h),
                         valid_host=int(np.isfinite(h).all(1).sum()), valid_twin=int(np.isfinite(g).all(1).sum()),
                         valid_both=int((np.isfinite(h).all(1) & np.isfinite(g).all(1)).sum()))
    fg = c["gaze"].astype(np.float64)
    fv = (c["flags"].astype(int) & 2) > 0
    fg = np.where(fv[:, None], fg, np.nan)
    if ray_policy == "annot":
        fg = _reray(fg, ray_fr, ra)
    out["E1_frame"] = dict(c_head="FRAME gaze (gz 3)", angle_deg=_angstats(fg, heads["E1"]["g"]), valid_twin=int(fv.sum()),
                           valid_host=int(np.isfinite(heads["E1"]["g"]).all(1).sum()))
    return out


def accessory(src):
    """IVGaze accessory from the session folder name (as sealed_c: scoring #1's rule)."""
    toks = Path(str(src)).parent.name.lower().split("_")
    return any(t in ("mask", "masked") for t in toks), any(t in ("sum", "sun", "sunglasses") for t in toks)


def _subset(sp):
    keep = ("labelled", "valid", "valid_share", "pitch_gain", "pitch_r", "yaw_bias", "pitch_bias")
    out = {k: sp[k] for k in keep if k in sp}
    out["valid_frames"], out["all_frames"] = sp["valid_frames"], sp["all_frames"]
    return out


def score_head(name, h, c, s, tpm, const):
    from tools.gaze_eval import score as S
    from tools.gaze_eval.arms.held_out import decompose
    g = h["g"]
    v = np.isfinite(g).all(1)
    lab = c["label"].astype(np.float64)
    sub = c["subject"].astype(str)
    labelled = np.isfinite(lab).all(1)
    res = S.score_path(g, v, lab, sub, const, camera=c["camera"], train_pitch_mean=tpm, per_camera=s == "sjtugaze")
    res["label"] = "host device-path"
    ok = v & labelled
    res["calibrated_no_labels"] = dict(
        label="host device-path after the device's own no-label calibration (per-driver median removed from prediction and from "
              "label), reported apart from the headline", **decompose(g[ok], lab[ok], sub[ok]))
    # head/eye split: each head with its own head rotation (ray frame) and ray; e = R^T g_ray
    R, ray = h["R"], h["ray"]
    okR = v & np.isfinite(R).all((1, 2)) & np.isfinite(ray).all(1)
    e = np.full((len(g), 3), np.nan)
    gd = g if s != "ivgaze" else _reray(g, c["ray_annot"].astype(np.float64), ray)   # back to the head's own ray
    if okR.any():
        e[okR] = np.einsum("nji,nj->ni", R[okR], G.ray_from_cam(gd[okR], G.unit(ray[okR])))
    hs = S.head_split(dict(head_R_truth=c["head_R_truth"], R=R.reshape(-1, 9), e=e), lab, c["subject"], okR, ray.astype(np.float64))
    res["head_eye_split"] = hs if hs is not None else "no ground-truth head in this set (the head/eye split is not measurable)"
    if hs is not None:
        res["head_eye_split"]["label"] = ("host device-path; head = " + ("the FRAME matrix head (the ridge's input)" if name != "bins_gate"
                                          else "bins_gate's rigid mesh fit (relief 0.9) on lm_mesh") + "; head truth: " + {
            "sjtugaze": "x_head_R_annot (image-based annotation)", "mpiifacegaze": "x_head_R_annot (noisy 6-point PnP)",
            "ivgaze": "x_head_R_annot (dataset face-model fit)"}.get(s, ""))
    if s == "ivgaze":
        acc = np.array([accessory(x) for x in c["src"]])
        lines = {"mask": acc[:, 0], "sunglasses": acc[:, 1], "neither": ~acc[:, 0] & ~acc[:, 1]}
        res["by_accessory"] = dict(
            rule="session folder name: mask = token 'mask'/'masked'; sunglasses = token 'sum' (scoring #1's rule)", label="host device-path",
            lines={k: dict(rows=int(m.sum()), subjects=int(len(set(sub[m].tolist()))),
                           **(_subset(S.score_path(g[m], v[m], lab[m], sub[m], const[m])) if m.any() else {})) for k, m in lines.items()})
        res["pitch_unreliable"] = True
    return res


def score_device_set(s, subs, vname, p, procs=8):
    from tools.gaze_eval import cli
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import score as S
    c = D.load_cache(vname, s, subs)
    pol = "annot" if s == "ivgaze" else "device"
    heads, diag = heads_device(c, pol, procs)
    const = S.constant_pred(c["ray_annot"], c["ray_float"])
    tpm = cli.train_pitch_mean(s, p)
    res = dict(subjects=list(subs), rows=int(len(c["subject"])), train_pitch_mean_deg=tpm, heads_diag=diag, heads={})
    for name in HEADS:
        res["heads"][name] = score_head(name, heads[name], c, s, tpm, const)
    res["twin_parity"] = twin_parity(c, heads, pol)
    flags = c["flags"].astype(int)
    res["device_diagnostics"] = dict(face_share=float(((flags & 1) > 0).mean()), frame_valid_share=float(((flags & 2) > 0).mean()),
                                     found_any_feed_share=float((c["face_feed"].astype(int) > 0).mean()),
                                     why_counts={str(k): int(v) for k, v in zip(*np.unique(c["why"], return_counts=True))},
                                     iod_px_median=float(np.nanmedian(np.where((flags & 1) > 0, c["iod_px"], np.nan))),
                                     feeds_mean=float(c["feeds"].mean()), shifted_share=float((np.abs(c["shift"]).sum(1) > 0).mean()),
                                     skipped_rows=int((c["frame_ok"] == 0).sum()))
    lab = c["label"].astype(np.float64)
    labelled = np.isfinite(lab).all(1)
    sub = c["subject"].astype(str)
    vr = {}
    for u in subs:
        m = (sub == str(u)) & ((flags & 2) > 0) & labelled
        vr[str(u)] = sorted(int(x) for x in c["row_index"][m])
    return res, vr


def board_subset(valid_rows):
    """PROTOCOL 14.2: 40 rows per subject of LBW and MPIIFaceGaze, default_rng([20261205, crc32(set), crc32(subject)])."""
    out = {}
    for s in BOARD_SETS:
        out[s] = {}
        for u, rows in valid_rows.get(s, {}).items():
            rows = np.asarray(rows, np.int64)
            if len(rows) <= BOARD_N:
                pick = rows
            else:
                rng = np.random.default_rng([SEED, zlib.crc32(s.encode()), zlib.crc32(str(u).encode())])
                pick = rng.choice(rows, BOARD_N, replace=False)
            out[s][str(u)] = sorted(int(x) for x in pick)
    return out


# ------------------------------------------------------------------------------------------------ float-only sets
def float_rows(s, subs, allow_sealed):
    """Record rows of these subjects with what G5's float chain needs (sealed_c.float_rows plus the face matrix)."""
    sys.path.insert(0, str(WT / "tools/models/gaze"))
    from gdref import records as R
    from gdref.splits import norm_id
    from tools.gaze_eval.arms import data as AD
    p = load_protocol()
    sealed = set(p["sets"][s]["subjects"]["sealed"])
    want = set(map(str, subs))
    if (want & sealed) and not allow_sealed:
        raise A.SealedRefused(f"{s}: sealed subjects {sorted(want & sealed)}")
    keys = ["subject", "lm", "w", "h", "detected", "K", "matrix"] + list(AD.LABEL_KEYS.get(s, ("gaze_cam",)))
    if want & sealed:
        z = np.load(AD.RECORDS[s], allow_pickle=False)
        subj = np.array([norm_id(s, x) for x in z["subject"].astype(str)])
        idx = np.flatnonzero(np.isin(subj, list(want)))
        rec = {}
        for k in keys:
            if k in z.files:
                a = z[k]                       # one decompression per key, then the rows
                rec[k] = a[idx]
                del a
        rec["row_index"] = idx
    else:
        rec, _ = R.load_record(AD.RECORDS[s], keys, roles=("open", "tune", "train"))
        subj = np.array([norm_id(s, x) for x in rec["subject"].astype(str)])
        keep = np.isin(subj, list(want))
        rec = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(keep) else v) for k, v in rec.items()}
    rec["subject"] = np.array([norm_id(s, x) for x in rec["subject"].astype(str)])
    return rec


def heads_float(rec, procs=8):
    """G5's float chain (g5_engine._frame_inputs + g5_devpath heads, ship fits) on the record's float landmarks."""
    sys.path.insert(0, str(WT / "tools/models/gaze"))
    from gdref import records as R
    from tools.gaze_eval import g5_combo as GC
    from tools.gaze_eval import g5_devpath as GD
    from tools.gaze_eval import g5_engine as GE
    Wz = _load_heads()
    n = len(rec["subject"])
    valid = R.valid_rows(rec)
    sel = np.flatnonzero(valid)
    gV = np.full((n, 3), np.nan)
    gB = np.full((n, 3), np.nan)
    ray_all = np.full((n, 3), np.nan)
    if len(sel):
        w, h = rec["w"][sel].astype(np.float64), rec["h"][sel].astype(np.float64)
        K = rec["K"][sel].astype(np.float64) if "K" in rec else np.full((len(sel), 4), np.nan)
        miss = ~np.isfinite(K).all(1)
        K[miss] = R.nominal_K(w[miss], h[miss])
        r = dict(lm=rec["lm"][sel].astype(np.float32), w=w, h=h, K=K, matrix=rec["matrix"][sel])
        inp = GE._frame_inputs(r, procs)
        okb = np.isfinite(inp["X"]).all((1, 2)) & np.isfinite(inp["V"]).all(1) & np.isfinite(inp["Hr"]).all((1, 2)) \
            & np.isfinite(inp["ray"]).all(1)
        okv = np.isfinite(inp["Fv"]).all((1, 2)) & np.isfinite(inp["Hv"]).all(1) & (inp["iod"] > 1) & np.isfinite(inp["ray"]).all(1)
        i = np.flatnonzero(okv)
        if len(i):
            gV[sel[i]] = GD.v9_predict(Wz, "all", inp["Fv"][i], inp["Hv"][i], inp["ray"][i])
        i = np.flatnonzero(okb)
        if len(i):
            gB[sel[i]] = GD.chead_predict("bins_gate", inp["X"][i], inp["V"][i], inp["Hr"][i], inp["ray"][i], CHEAD.name)
        ray_all[sel] = R.ray_from_landmarks(rec["lm"][sel], w, h, K)       # scoring #1's all-frames constant ray
        del inp, r
    e1, _, both = GC.combine(gV, gB)
    return {"V9_R192": gV, "bins_gate": gB, "E1": e1}, ray_all, dict(rows=int(n), face=int(valid.sum()), e1_both_heads=int(both.sum()))


FLOAT_MEANING = {
    "V9_R192": "ridge 'all' on the 98 tokens of the record's float MediaPipe landmarks, head = the record's MediaPipe face matrix "
               "(arms.data.head_ray_from_matrix), ray = float outer-corner midpoint with the record's K (nominal where missing)",
    "bins_gate": "chead_bins_gate.npz on rt3 features of the float landmarks in both slots (eye-net slot and mesh slot), rigid fit "
                 "relief 0.9 on the float landmarks, same ray",
    "E1": "unit mean of the two float heads (ridge invalid -> invalid; bins_gate invalid -> the ridge alone)"}


def score_float_set(s, subs, allow_sealed, procs=8):
    from tools.gaze_eval import score as S
    from tools.gaze_eval.arms import data as AD
    from tools.gaze_eval.arms.held_out import decompose
    rec = float_rows(s, subs, allow_sealed)
    lab = AD._labels(s, rec)
    gs, ray, diag = heads_float(rec, procs)
    const = S.constant_pred(ray)
    sub = rec["subject"].astype(str)
    out = dict(rows=int(len(lab)), subjects=sorted(set(sub.tolist())), diag=diag, heads={})
    for name in HEADS:
        g = gs[name]
        v = np.isfinite(g).all(1)
        r = S.score_path(g, v, lab, sub, const)
        r["label"] = f"host float ({FLOAT_MEANING[name]}; no device path: no image adapter)"
        ok = v & np.isfinite(lab).all(1)
        r["calibrated_no_labels"] = decompose(g[ok], lab[ok], sub[ok])
        out["heads"][name] = r
    return out, rec["row_index"], gs


# ------------------------------------------------------------------------------------------------ the run
def _write(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


VENV_SCORE = WT / ".venv/bin/python"          # torch (the ridge's g5_devpath.v9_predict); caches and twin: .venv-models (LiteRT 2.3.0)


def plan_sets(dry):
    p = load_protocol()
    if dry:
        dev = {s: list(x) for s, x in DRY_SUBJECTS.items()}
        flt = {s: list(x) for s, x in DRY_FLOAT.items()}
        for s, x in list(dev.items()) + list(flt.items()):
            assert not set(x) & set(p["sets"][s]["subjects"]["sealed"]), f"dry run would touch sealed {s}"
            assert set(x) <= set(p["sets"][s]["subjects"]["validation"]), f"dry run subjects must be validation: {s}"
        return dev, flt
    dev = {s: list(p["sets"][s]["subjects"]["sealed"]) for s in DEVICE_SETS if p["sets"][s]["subjects"]["sealed"]}
    flt = {s: list(p["sets"][s]["subjects"]["sealed"]) for s in FLOAT_SETS if p["sets"][s]["subjects"]["sealed"]}
    return dev, flt


def run(procs=8, dry=False, log=print):
    """(.venv-models) The once-only flow: checks, [sealed: PROTOCOL 9 row 2 appended and committed], then per device set the
    twin caches of every subject and the scoring of that set in a .venv child (score), then the float-only sets (score --float),
    then (dry) the checks."""
    from tools.gaze_eval import devpath as D
    dev, flt = plan_sets(dry)
    out_path = DRY_OUT if dry else OUT
    if not dry:
        if out_path.exists():
            raise SystemExit(f"{out_path} exists: sealed scoring #2 runs once")
        if logged_row(PROTOCOL_MD.read_text(), 2):
            raise SystemExit("PROTOCOL 9 row 2 exists already: sealed scoring #2 runs once (resume only under a written erratum)")
        if not DRY_OUT.exists() or "dry_checks" not in json.loads(DRY_OUT.read_text()):
            raise SystemExit("run the dry validation first")
    v = variant(dry)
    out = dict(what=("Sealed scoring #2 (PROTOCOL 9 row 2, amendment 8): configuration E1, a REPORT, not a choice" if not dry else
                     "DRY RUN on validation subjects (no sealed row): the sealed scoring #2 code path for E1"),
               configuration=dict(name="E1", v9_r192=dict(file=str(V9W.relative_to(WT)), key="all", sha256=SHA_V9W),
                                  bins_gate=dict(file=str(CHEAD.relative_to(WT)), sha256=SHA_CHEAD),
                                  rule="gz 3: unit mean of the two heads' unit camera vectors; eye head invalid -> ridge alone; ridge invalid -> invalid",
                                  front_end="F4 (R192 parts a / b / h + E64m), EAR source 2", lib=str(LIB.relative_to(WT)),
                                  lib_source=str(LIB_SRC.relative_to(WT)), lib_sha256=SHA_LIB, switches=PRE, host_calls=v["host_calls"],
                                  cache_variant=v["name"]),
               labels={"device": "host device-path", "float": "host float"}, procs=procs, sets={}, float_only_sets={},
               note="REPORT, not a choice (REPORTS M7.27): nothing is decided from any number here")
    if not dry:
        commit, row = commit_log_row(list(dev), list(flt), str(out_path.relative_to(WT)))
        out["protocol_row"] = row
        log(f"PROTOCOL 9 row 2 appended and committed (scoring code {commit}); scoring starts")
    out["git_commit"] = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write(out, out_path)
    t0 = time.time()
    for s in [x for x in ("lbw", "mpiifacegaze", "sjtugaze", "ivgaze") if x in dev]:
        for u in dev[s]:
            D.run_subject(s, u, v, procs=procs, allow_sealed=not dry, log=log)
        log(f"{s}: caches done ({time.time() - t0:.0f} s); scoring in .venv")
        _child(["score", "--set", s] + (["--dry"] if dry else []) + ["--procs", str(procs)])
    for s in flt:
        _child(["score", "--set", s, "--float"] + (["--dry"] if dry else []) + ["--procs", str(procs)])
        log(f"{s}: float scored ({time.time() - t0:.0f} s)")
    out = json.loads(out_path.read_text())
    out["seconds_total"] = round(time.time() - t0, 1)
    _write(out, out_path)
    if dry:
        _child(["checks", "--dry", "--procs", str(procs)])
        out = json.loads(out_path.read_text())
        out["dry_checks"]["board_code_vs_val200_f4e1"] = board_check()
        _write(out, out_path)
    return out


def _child(args):
    r = subprocess.run([str(VENV_SCORE), "-B", "-m", "tools.gaze_eval.sealed_e1"] + args, cwd=WT,
                       env=dict(os.environ, PYTHONPATH=str(WT), OMP_NUM_THREADS="1"))
    if r.returncode != 0:
        raise SystemExit(f"child {args} failed with {r.returncode}")


def score_stage(s, dry, is_float, procs=8):
    """(.venv) Score one set into the output JSON; refuses unless every subject's cache exists and was made by the pinned lib."""
    from tools.gaze_eval import devpath as D
    p = load_protocol()
    dev, flt = plan_sets(dry)
    out_path = DRY_OUT if dry else OUT
    rows_path = DRY_ROWS_OUT if dry else ROWS_OUT
    out = json.loads(out_path.read_text())
    if not dry and not logged_row(subprocess.run(["git", "-C", str(WT), "show", f"HEAD:{PROTOCOL_MD.relative_to(WT)}"],
                                                 capture_output=True, text=True).stdout, 2):
        raise SystemExit("sealed scoring #2 is not logged and committed")
    t0 = time.time()
    if is_float:
        out["float_only_sets"][s], _, _ = score_float_set(s, flt[s], allow_sealed=not dry, procs=procs)
        out["float_only_sets"][s]["seconds"] = round(time.time() - t0, 1)
    else:
        vname = out["configuration"]["cache_variant"]
        for u in dev[s]:
            path = D.cache_path(vname, s, u)
            if not path.exists():
                raise SystemExit(f"{path}: missing; never score from partial caches")
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
            if meta["variant"].get("lib_sha256") != SHA_LIB or Path(meta["variant"]["lib"]) != LIB:
                raise SystemExit(f"{path}: not made by the pinned lib")
        out["sets"][s], vr = score_device_set(s, dev[s], vname, p, procs)
        out["sets"][s]["seconds_scoring"] = round(time.time() - t0, 1)
        rows = json.loads(rows_path.read_text()) if rows_path.exists() else dict(valid_rows={})
        rows["valid_rows"][s] = vr
        rows["what"] = "per-subject valid labelled device rows (twin FRAME valid = E1 valid) and the PROTOCOL 14.2 board subset"
        rows["board_subset"] = board_subset(rows["valid_rows"])
        _write(rows, rows_path)
    _write(out, out_path)


def checks_stage(dry, procs=8):
    dev, _ = plan_sets(dry)
    out = json.loads(DRY_OUT.read_text())
    out["dry_checks"] = dry_checks(out, dev, out["configuration"]["cache_variant"], procs)
    _write(out, DRY_OUT)


def dry_checks(out, dev, vname, procs):
    """Dry run: (1) host chain against the twin's C heads (twin_parity, per set, already in out); (2) the same rows of the
    pool_k_f4 caches (lib 1ce85c30, default switches): face / valid agreement, V9_R192 'all' per-row angle and subject means on
    each; (3) the board subset code against build_hw/inject/val200_f4e1.npz (the E1 twin's earlier 200 stills): FRAME gaze, lid
    and flags bit for bit."""
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import g5_devpath as GD
    from tools.gaze_eval import score as S
    Wz = _load_heads()
    chk = {}
    for s, subs in dev.items():
        chk[f"{s}:twin_parity"] = out["sets"][s]["twin_parity"]
        a = D.load_cache(vname, s, subs)
        parts = [np.load(WT / f"build_models/gaze/devpath/pool_k_f4/{s}/{u}.npz", allow_pickle=False) for u in subs]
        b = {k: np.concatenate([q[k] for q in parts]) for k in ("row_index", "flags", "lm", "ray", "head_R", "label", "subject", "ray_annot", "ray_float")}
        pos = {int(r): i for i, r in enumerate(a["row_index"])}
        jb = np.array([k for k, r in enumerate(b["row_index"]) if int(r) in pos])
        ja = np.array([pos[int(b["row_index"][k])] for k in jb])
        res = {}
        for tag, c, j in (("dry", a, ja), ("pool_k_f4", b, jb)):
            Fv, _, Hv, ray9, okv = GD.v9_inputs(c["lm"][j], c["ray"][j], c["head_R"][j], c["flags"][j])
            g = np.full((len(j), 3), np.nan)
            i = np.flatnonzero(okv)
            g[i] = GD.v9_predict(Wz, "all", Fv[i], Hv[i], ray9[i])
            res[tag] = g
            sp = S.score_path(g, np.isfinite(g).all(1), c["label"][j].astype(np.float64), c["subject"][j].astype(str),
                              S.constant_pred(c["ray_annot"][j], c["ray_float"][j]))
            chk[f"{s}:v9_all_on_{tag}_rows"] = dict(rows=int(len(j)), valid_share=sp["valid_share"],
                                                     subject_mean=sp["valid_frames"].get("subject_mean"), pitch_gain=sp.get("pitch_gain"))
        fa, fb = a["flags"][ja].astype(int), b["flags"][jb].astype(int)
        chk[f"{s}:dry_vs_pool_k_f4"] = dict(common_rows=int(len(ja)), face_equal_share=float(((fa & 1) == (fb & 1)).mean()),
                                           valid_equal_share=float(((fa & 2) == (fb & 2)).mean()),
                                           v9_all_angle_deg=_angstats(res["dry"], res["pool_k_f4"]),
                                           note="pool_k_f4: lib 1ce85c30 (pre-E1 F4 twin) with default switches; dry: lib a2d6b1a4 with "
                                                "the product switches (trk 1, gz 3): not expected bit-equal")
    return chk


# ------------------------------------------------------------------------------------------------ board subset (PROTOCOL 14.2)
def _twin(lib):
    """The F4 E1 twin as inject_face prepare --f4 --half --lib <lib> --pre <PRE> sets it up. Returns (s, WL, L)."""
    IF = _ifmod()
    from tools.gaze_eval import devpath as D
    import ctypes as C
    v = dict(D.SHIPPED, lib=str(lib), f4=f4_models())
    plan = IF.host_pre_plan(PRE)
    D._init(v)
    s, WL, L = D._W["s"], D._W["WL"], D._W["L"]
    s._f4 = True
    s.lib.dpvh_track_only.argtypes = [C.c_int, C.c_int, C.c_float, C.c_int, C.c_float, C.c_float, C.c_float]
    s.lib.dpvh_track_roi_mode.argtypes = [C.c_int, C.c_void_p]
    for fn, args in plan:
        if fn == "skip":
            continue
        rc = getattr(s.lib, fn)(*args)
        if fn in ("dpvh_lm_mode", "dpvh_gaze_head") and rc != 0:
            raise RuntimeError(f"twin: {fn}{args} refused (rc {rc})")
    return s, WL, L, v


def _twin_run(frames, lenses, lib):
    IF = _ifmod()
    s, WL, L, v = _twin(lib)
    fid, res = 0, []
    for y, lens in zip(frames, lenses):
        r, fid = IF.twin_still(s, WL, L, y, lens, fid)
        res.append(r)
    return res, v


def _pack(res, frames, lenses, extra, v, lib):
    keys = ("flags", "why", "det", "pres", "iod", "n", "face_at", "face")
    out = dict(y=np.stack(frames), lens=np.stack(lenses), twin_lib=str(lib), pre=np.array(PRE, dtype=str), half=np.array(True),
               f4=np.array(json.dumps(v.get("f4", {}))), lm=np.stack([r["lm"] for r in res]).astype(np.float32),
               gaze=np.array([r.get("gaze", [np.nan] * 3) for r in res], np.float32),
               ypr=np.array([r.get("ypr", [np.nan] * 3) for r in res], np.float32),
               lid=np.array([r.get("lid", [np.nan] * 2) for r in res], np.float32),
               r_drowsy=np.array([r.get("r_drowsy", np.nan) for r in res], np.float32),
               mar=np.array([r.get("mar", np.nan) for r in res], np.float32),
               lm_mesh=np.stack([r["lm_mesh"] for r in res]).astype(np.float32), **extra)
    for k in keys:
        out[k] = np.array([r.get(k, -1 if k in ("flags", "why") else np.nan) for r in res])
    return out


def board_check():
    """The board-subset code path (half view, the PRE switches, twin_still) on val200_f4e1's own stills: FRAME gaze, lid and flags
    must equal that file bit for bit (same lib bytes, same switches). Runs in a child process (one host library per process)."""
    ref = WT / "build_hw/inject/val200_f4e1.npz"
    code = ("import json,sys; from tools.gaze_eval import sealed_e1 as E; print('@@'+json.dumps(E._board_check_child()))")
    r = subprocess.run([str(WT / ".venv-models/bin/python"), "-B", "-c", code], cwd=WT, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(WT)))
    line = [x for x in r.stdout.splitlines() if x.startswith("@@")]
    if r.returncode != 0 or not line:
        return dict(ok=False, error=r.stderr[-2000:], ref=str(ref))
    return json.loads(line[-1][2:])


def _board_check_child():
    ref = WT / "build_hw/inject/val200_f4e1.npz"
    with np.load(ref, allow_pickle=False) as z:
        y, lens, gz, lid, fl, pre, lib0 = z["y"], z["lens"], z["gaze"], z["lid"], z["flags"], list(z["pre"]), str(z["twin_lib"])
    res, _ = _twin_run(list(y), list(lens), pinned())
    g = np.array([r.get("gaze", [np.nan] * 3) for r in res], np.float32)
    ld = np.array([r.get("lid", [np.nan] * 2) for r in res], np.float32)
    f = np.array([r.get("flags", -1) for r in res])
    same = lambda a, b: bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))  # noqa: E731
    return dict(ok=bool(same(g, gz) and same(ld, lid) and np.array_equal(f, fl)), stills=int(len(y)), ref=str(ref.relative_to(WT)),
                ref_pre=pre, ref_lib=lib0, pre_equal=pre == PRE, gaze_bit_equal=same(g, gz), lid_bit_equal=same(ld, lid),
                flags_equal=bool(np.array_equal(f, fl)), ref_sha256=sha256(ref))


def board_stills(dry=False, log=print):
    """Render the board subset (40 rows per sealed LBW / MPIIFaceGaze subject from the valid-row lists) as grey stills (U = V = 128),
    the --half view, and the F4 E1 twin with PRE on exactly those stills: inject_face prepare's file format plus set / subject /
    row_index / label per still."""
    IF = _ifmod()
    import tests.we2app_lib as WL0
    from tools.gaze_eval import devpath as D
    rows_path = DRY_ROWS_OUT if dry else ROWS_OUT
    out_path = DRY_BOARD_OUT if dry else BOARD_OUT
    if not dry and not logged_row(PROTOCOL_MD.read_text(), 2):
        raise SystemExit("sealed scoring #2 is not logged: the board stills are drawn from its valid rows")
    if not rows_path.exists():
        raise SystemExit(f"{rows_path} missing: run the scoring first")
    if out_path.exists():
        raise SystemExit(f"{out_path} exists")
    subset = json.loads(rows_path.read_text())["board_subset"]
    frames, lenses, srcs, labels, sets, subjects, rix = [], [], [], [], [], [], []
    for s in BOARD_SETS:
        for u, rows in subset.get(s, {}).items():
            d = A.load(s, [u], allow_sealed=not dry)
            pos = {int(r): i for i, r in enumerate(d["row_index"])}
            ii = [pos[int(r)] for r in rows]
            jobs, _ = D.plan_rows(d, ii)
            for j, i, r in zip(jobs, ii, rows):
                if j.get("skip"):
                    continue
                img = A.read_src(j["set"], j["src"])
                frame = G.render(img, j["K"], j["dist"], G.Similarity(*j["sim"]))
                i420 = WL0.i420_from_rgb(frame)
                frames.append(IF.half_view(i420[:IF.Y_BYTES].reshape(IF.H, IF.W)))
                lenses.append(np.asarray(j["lens"], np.float32))
                srcs.append(f"{u}:{j['src']}")
                labels.append(np.asarray(d["label"][i], np.float64))
                sets.append(s)
                subjects.append(str(u))
                rix.append(int(r))
            del d
            log(f"{s} {u}: {len(frames)} stills so far")
    lib = pinned()
    res, v = _twin_run(frames, lenses, lib)
    out = _pack(res, frames, lenses, dict(src=np.array(srcs), label=np.stack(labels), set=np.array(sets), subject=np.array(subjects),
                                          row_index=np.array(rix, np.int64)), v, lib)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(out_path)
    log(f"{len(res)} stills, {int(out['face'].sum())} with a face (host twin) -> {out_path} sha256 {sha256(out_path)}")
    return out_path


# ------------------------------------------------------------------------------------------------ sealed LBW frame index (devseq)
def lbwseq(subjects=None, out_dir=SEALED_SEQ, name="lbw_sealed"):
    """The sealed LBW drives as devseq input (no engine is run): build_engine/sealed/lbw_sealed.npz (the 15 Hz frame index:
    stream = drive id, seg 0, t = order / 15, kind 1 face row / 0 labelled frame without a float face / -1 no observation) and
    rows_lbw_sealed.npz in engine_stream_rows_ref.dump's layout (record lbw__h_hyb.npz of the reference project, sealed
    drivers only: drives sorted by session, rows by the 15 Hz frame index). Refuses unless PROTOCOL 9 row 2 is committed."""
    p = load_protocol()
    sealed = sorted(p["sets"]["lbw"]["subjects"]["sealed"]) if subjects is None else sorted(subjects)
    if set(sealed) & set(p["sets"]["lbw"]["subjects"]["sealed"]) and not logged_row(subprocess.run(
            ["git", "-C", str(WT), "show", f"HEAD:{PROTOCOL_MD.relative_to(WT)}"], capture_output=True, text=True).stdout, 2):
        raise SystemExit("sealed scoring #2 is not logged and committed: the sealed LBW index is not built")
    rec_path = Path.home() / "DevelopmentWSL2/gaze-deploy/cache/records/lbw__h_hyb.npz"
    with np.load(rec_path, allow_pickle=False) as z:
        subj = z["subject"].astype(str)
        idx = np.flatnonzero(np.isin(subj, sealed))
        rec = {}
        for k in ("subject", "session", "order", "lm", "detected", "w", "h", "K", "matrix", "src"):
            a = z[k]
            rec[k] = a[idx]
            del a
    n = len(idx)
    face = np.asarray(rec["detected"], bool) & np.isfinite(rec["lm"][:, :, :2].reshape(n, -1)).all(1)
    K = rec["K"].astype(np.float64)
    miss = ~np.isfinite(K).all(1)
    K[miss] = np.stack([rec["w"], rec["w"], rec["w"] / 2, rec["h"] / 2], 1).astype(np.float64)[miss]
    sess = rec["session"].astype(str)
    allrows, drives, sid_a, t_a, kind_a = [], [], [], [], []
    for sid, s in enumerate(np.unique(sess)):
        rows = np.flatnonzero(sess == s)
        rows = rows[np.argsort(rec["order"][rows], kind="stable")]
        o = rec["order"][rows].astype(np.int64)
        if not (np.diff(o) > 0).all():
            raise SystemExit(f"LBW drive {s}: frame index must increase")
        slots = o - o[0]
        row_of = np.full(int(slots[-1]) + 1, -1, np.int64)
        row_of[slots] = rows
        allrows.append(row_of)
        sid_a.append(np.full(len(row_of), sid, np.int32))
        t_a.append((o[0] + np.arange(len(row_of))) / 15.0)
        kind_a.append(np.where(row_of < 0, -1, np.where(face[np.maximum(row_of, 0)], 1, 0)).astype(np.int8))
        drives.append([sid, str(s), str(rec["subject"][rows[0]]), int(len(row_of))])
    rows = np.concatenate(allrows)
    used = np.unique(rows[rows >= 0])
    used = used[face[used]]
    pos = np.full(n, -1, np.int64)
    pos[used] = np.arange(len(used))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = dict(set="lbw", roles=["sealed"] if subjects is None else ["given"], record=str(rec_path), drives=drives, subjects=sealed,
                note="sealed LBW frame index for devseq only; no reference engine was run on it (REPORTS M7.27: engine replay HELD)")
    src = rec["src"].astype(str)
    tmp = out_dir / f"rows_{name}.tmp.npz"
    np.savez(tmp, row=rows, face_pos=np.where(rows >= 0, pos[np.maximum(rows, 0)], -1), lm=rec["lm"][used].astype(np.float32),
             w=rec["w"][used].astype(np.float32), h=rec["h"][used].astype(np.float32), K=K[used], matrix=rec["matrix"][used].astype(np.float32),
             subject=rec["subject"][used].astype(str), src=src[used], src_frame=np.where(rows >= 0, src[np.maximum(rows, 0)], ""),
             w_frame=np.where(rows >= 0, rec["w"][np.maximum(rows, 0)], np.nan).astype(np.float32),
             h_frame=np.where(rows >= 0, rec["h"][np.maximum(rows, 0)], np.nan).astype(np.float32),
             K_frame=np.where((rows >= 0)[:, None], K[np.maximum(rows, 0)], np.nan), record_row=np.where(rows >= 0, idx[np.maximum(rows, 0)], -1),
             info=json.dumps(info))
    os.replace(tmp, out_dir / f"rows_{name}.npz")
    tmp = out_dir / f"{name}.tmp.npz"
    np.savez(tmp, stream=np.concatenate(sid_a), seg=np.zeros(len(rows), np.int16), t=np.concatenate(t_a), kind=np.concatenate(kind_a),
             meta=json.dumps(dict(info, n_frames=int(len(rows)))))
    os.replace(tmp, out_dir / f"{name}.npz")
    print(json.dumps(dict(frames=int(len(rows)), observed=int((rows >= 0).sum()), face_rows=int(len(used)), drives=len(drives))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dry", "run", "score", "checks", "board", "board_dry", "lbwseq"))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--set", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--float", action="store_true")
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    if a.cmd in ("dry", "run"):
        run(procs=a.procs, dry=a.cmd == "dry", log=log)
    elif a.cmd == "score":
        score_stage(a.set, a.dry, a.float, a.procs)
    elif a.cmd == "checks":
        checks_stage(a.dry, a.procs)
    elif a.cmd in ("board", "board_dry"):
        board_stills(dry=a.cmd == "board_dry", log=log)
    else:
        lbwseq()


if __name__ == "__main__":
    main()
