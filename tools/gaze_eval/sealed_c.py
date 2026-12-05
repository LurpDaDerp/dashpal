"""Sealed scoring #1 (PROTOCOL section 9) of configuration C, and its dry run on validation subjects.

C = the shipped gaze graphs (control_s0: firmware gaze_A / gaze_B int16, devpath.SHIPPED models) on the association +
refresh-fix front end, host library pinned as build_models/gaze/devpath/pool_k/lib/lib_assoc_rf_b49e5d4e1c41.so (same rows as
lib_c_e960939.so, sha256 184c236b..., per the firmware agent). Headline: host device path on every sealed set with an image
adapter (LBW, MPIIFaceGaze, SJTUgaze, IVGaze; IVGaze also split by accessory, PROTOCOL 8 extra lines). Sets without an adapter
(MobilePoG, RGBDGaze, Gaze4HRI): the shipped model's FLOAT path only (control_s0 float ONNX on the record's float MediaPipe
landmarks), labelled "host float". Reference lines, host only, nothing is decided from them:
  (a) the shipped graphs on the OLD front end (H_hyb, pinned copy of build_orch/scratch/firmware/front/lib_hhyb.so);
  (b) V9 (amendment 7 ship fit, build_models/gaze/arms/ridge_v9_c.npz) on C's own landmark features.
Also written: per-subject valid-row lists, and the board subset of PROTOCOL 14.2 (40 rows per sealed LBW / MPIIFaceGaze subject).

Runs once: the PROTOCOL 9 log row is appended AND committed before any sealed row is rendered; the command refuses if row #1
exists or the output file exists. Dry run (--dry-validation): the same code path on validation subjects only (LBW 10,
MPIIFaceGaze p13, MobilePoG float), separate cache names and output, no log row; it checks itself against the earlier caches.
"""
from __future__ import annotations

import hashlib
import json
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
M1 = WT / "tools/models/gaze/results/m1"
LIBDIR = WT / "build_models/gaze/devpath/pool_k/lib"
LIB_C = LIBDIR / "lib_assoc_rf_b49e5d4e1c41.so"
SHA_C = "b49e5d4e1c413ad1c5a4e575c7070307bb92520eb6623d24deb5838df8ada2e1"
C_COMMIT = "e960939"                       # firmware commit where association + refresh fix is the build default
SHA_C_E960939 = "184c236b03214f3ef2ed46a30236d4a593f7cb3228043d6bcb672f1635e3eb96"
LIB_H_SRC = WT / "build_orch/scratch/firmware/front/lib_hhyb.so"
SHA_H = "3eff811ac911207f08030290fe125dace6bfd79a337918bcea03fc7e1a1b24ea"
LIB_H = LIBDIR / "lib_hhyb_3eff811ac911.so"
RIDGE_V9 = WT / "build_models/gaze/arms/ridge_v9_c.npz"
DEVICE_SETS = ("lbw", "mpiifacegaze", "sjtugaze", "ivgaze")
FLOAT_SETS = ("mobilepog", "rgbdgaze", "gaze4hri")
BOARD_SETS = ("lbw", "mpiifacegaze")
BOARD_N = 40
SEED = 20261205
OUT = M1 / "sealed" / "sealed1_c.json"
ROWS_OUT = M1 / "sealed" / "sealed1_c_valid_rows.json"
DRY_OUT = M1 / "dryval" / "dryval_c.json"
DRY_ROWS_OUT = M1 / "dryval" / "dryval_c_valid_rows.json"
DRY_SUBJECTS = {"lbw": ["10"], "mpiifacegaze": ["p13"]}
DRY_FLOAT = {"mobilepog": None}           # None: the first validation subject
LOG_HEAD = "| # | Date | Commit of the scored configuration |"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pinned_libs():
    """Verify C's lib; pin a copy of the H_hyb lib beside it (hash checked). Returns (lib_c, lib_h)."""
    if sha256(LIB_C) != SHA_C:
        raise SystemExit(f"{LIB_C} does not hash to {SHA_C}")
    if not LIB_H.exists():
        if sha256(LIB_H_SRC) != SHA_H:
            raise SystemExit(f"{LIB_H_SRC} does not hash to {SHA_H}")
        shutil.copy2(LIB_H_SRC, LIB_H)
    if sha256(LIB_H) != SHA_H:
        raise SystemExit(f"{LIB_H} does not hash to {SHA_H}")
    return LIB_C, LIB_H


def variants(dry):
    from tools.gaze_eval import devpath as D
    lib_c, lib_h = pinned_libs()
    pre = "dryval" if dry else "sealed1"
    return (dict(D.SHIPPED, name=f"{pre}_c", lib=str(lib_c)), dict(D.SHIPPED, name=f"{pre}_ref_hhyb", lib=str(lib_h)))


# ------------------------------------------------------------------------------------------------ protocol log (runs once)
def log_row(sets_dev, sets_float, scoring_commit, evidence, date):
    return (f"| 1 | {date} | {C_COMMIT} (front end); scoring code {scoring_commit} | C: shipped gaze graphs control_s0 (firmware "
            f"gaze_A/gaze_B) on the association + refresh-fix front end, host lib `lib_assoc_rf_b49e5d4e1c41.so` (sha256 "
            f"{SHA_C[:12]}, same rows as `lib_c_e960939.so` sha256 {SHA_C_E960939[:12]}), host device path; shipped model float "
            f"path only for {', '.join(sets_float)} (no image adapter). Reference lines, host only, nothing decided from them: "
            f"(a) shipped graphs on the old H_hyb front end (`lib_hhyb.so` sha256 {SHA_H[:12]}); (b) V9 ship fit "
            f"(`ridge_v9_c.npz`) on C's features | {', '.join(sets_dev + sets_float)} | `{evidence}` | dashpal-impl |")


def logged_once(text):
    lines = text.splitlines()
    if not any(ln.startswith(LOG_HEAD) for ln in lines):
        raise SystemExit("PROTOCOL.md section 9 table not found")
    i = next(k for k, ln in enumerate(lines) if ln.startswith(LOG_HEAD))
    j = i + 2
    while j < len(lines) and lines[j].startswith("|"):
        if lines[j].startswith("| 1 |"):
            return True
        j += 1
    return False


def commit_log_row(path, sets_dev, sets_float, evidence):
    from tools.gaze_eval import cli
    commit = subprocess.run(["git", "-C", str(WT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    import datetime
    row = log_row(sets_dev, sets_float, commit, evidence, datetime.date.today().isoformat())
    cli.append_sealed_log(row, path)
    rel = str(path.relative_to(WT))
    for cmd in (["git", "-C", str(WT), "add", "--", rel],
                ["git", "-C", str(WT), "commit", "-q", "-m", "Protocol: sealed scoring #1 (configuration C) logged in section 9 "
                 "before any sealed number exists", "--", rel]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"log row appended but not committed ({' '.join(cmd[3:5])}): {r.stderr.strip()}; nothing was scored")
    return commit, row


# ------------------------------------------------------------------------------------------------ scoring
def accessory(src):
    """IVGaze accessory from the session folder name: mask ('mask' / 'masked', not 'nomask'); sunglasses (token 'sum', the
    dataset's sunglasses sessions); else neither."""
    toks = Path(str(src)).parent.name.lower().split("_")
    mask = any(t in ("mask", "masked") for t in toks)
    sun = any(t in ("sum", "sun", "sunglasses") for t in toks)
    return mask, sun


def v9_device(c, ray_policy):
    """V9 ship fit on the cache's own features: (g_cam, valid). The ray frame as in V9's training rows (device ray, head_R);
    the output is taken to the camera with the device path's ray policy (IVGaze: the annotated ray)."""
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import data as AD
    z = np.load(RIDGE_V9)
    mu, sd, W = z["mu"].astype(np.float64), z["sd"].astype(np.float64), z["W"].astype(np.float64)
    n = len(c["flags"])
    feat = c["feat"].reshape(n, 98, 4).astype(np.float64)
    ray = c["ray"].astype(np.float64)
    hR = c["head_R"].reshape(n, 3, 3).astype(np.float64)
    ok = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(feat).all((1, 2)) & np.isfinite(ray).all(1) & np.isfinite(hR).all((1, 2))
    g = np.full((n, 3), np.nan)
    if not ok.any():
        return g, ok
    H = ray_rotation(ray[ok]) @ hR[ok]
    f = AD.features_from_F(feat[ok][..., :2]).reshape(-1, 392)
    x = np.concatenate([(f - mu) / sd, H.reshape(-1, 9), np.ones((len(f), 1))], 1)
    gr = G.unit(x @ W)
    if ray_policy == "annot":
        ra = c["ray_annot"].astype(np.float64)[ok]
        good = np.isfinite(ra).all(1)
        gc = np.full_like(gr, np.nan)
        gc[good] = G.cam_from_ray(gr[good], G.unit(ra[good]))
        ok2 = ok.copy()
        ok2[np.flatnonzero(ok)[~good]] = False
        g[ok] = gc
        return g, ok2
    r = np.concatenate([ray[ok][:, :2] / ray[ok][:, 2:3], np.ones((ok.sum(), 1))], 1)
    g[ok] = G.cam_from_ray(gr, G.unit(r))
    return g, ok


def _subset(res_path):
    keep = ("labelled", "valid", "valid_share", "pitch_gain", "pitch_r", "yaw_bias", "pitch_bias")
    out = {k: res_path[k] for k in keep if k in res_path}
    out["valid_frames"] = res_path["valid_frames"]
    out["all_frames"] = res_path["all_frames"]
    return out


def score_device_set(s, subs, vname, p, v9=False):
    """cli.score_set_cache (subject mean + bootstrap CI, valid share, all frames, pitch gain and r, head/eye split, stage checks)
    plus the calibrated line (device's own no-label calibration), IVGaze by accessory, V9 on these features, valid rows."""
    from tools.gaze_eval import cli
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import score as S
    from tools.gaze_eval.arms.held_out import decompose
    res = cli.score_set_cache(s, subs, variant=vname, p=p)
    if "float" in res["paths"] and res["paths"]["float"]["valid"] == 0:
        res["paths"].pop("float")
        res["float_note"] = "no float-path cache exists for these rows (float caches hold non-sealed rows only)"
    c = D.load_cache(vname, s, subs)
    pol = "annot" if s == "ivgaze" else "device"
    paths = S.paths_from_cache(c, None, ray_policy=pol)
    g, v = paths["device"]
    lab = c["label"].astype(np.float64)
    sub = c["subject"].astype(str)
    labelled = np.isfinite(lab).all(1)
    ok = v & labelled & np.isfinite(g).all(1)
    res["calibrated_no_labels"] = dict(
        label="host device-path after the device's own no-label calibration (per-driver median removed from prediction and from "
              "label), reported apart from the headline; decomposition lines use labels",
        **decompose(g[ok], lab[ok], sub[ok]))
    const = S.constant_pred(c["ray_annot"], c["ray_float"])
    if s == "ivgaze":
        acc = np.array([accessory(x) for x in c["src"]])
        lines = {"mask": acc[:, 0], "sunglasses": acc[:, 1], "neither": ~acc[:, 0] & ~acc[:, 1]}
        res["by_accessory"] = dict(
            rule="session folder name: mask = token 'mask'/'masked'; sunglasses = token 'sum' (the dataset's sunglasses sessions, "
                 "read from the folder names, not confirmed from images); neither = the rest", label="host device-path",
            lines={k: dict(rows=int(m.sum()), subjects=int(len(set(sub[m].tolist()))),
                           **(_subset(S.score_path(g[m], v[m], lab[m], sub[m], const[m])) if m.any() else {}))
                   for k, m in lines.items()})
    if v9:
        g9, v9ok = v9_device(c, pol)
        sp = S.score_path(g9, v9ok, lab, sub, const)
        res["reference_v9"] = dict(label="host device-path; V9 (amendment 7) ship fit on C's landmark features; reference only, "
                                         "nothing is decided from it", **_subset(sp),
                                   calibrated_no_labels=decompose(g9[v9ok & labelled], lab[v9ok & labelled], sub[v9ok & labelled]))
    vr = {}
    for u in subs:
        m = (sub == str(u)) & ((c["flags"].astype(int) & 2) > 0) & labelled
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
    """Record rows of these subjects with what the shipped float path needs; sealed rows read directly only when allowed."""
    sys.path.insert(0, str(WT / "tools/models/gaze"))
    from gdref import records as R
    from gdref.splits import norm_id
    from tools.gaze_eval.arms import data as AD
    p = load_protocol()
    sealed = set(p["sets"][s]["subjects"]["sealed"])
    want = set(map(str, subs))
    if (want & sealed) and not allow_sealed:
        raise A.SealedRefused(f"{s}: sealed subjects {sorted(want & sealed)}")
    keys = ["subject", "lm", "w", "h", "detected", "K"] + list(AD.LABEL_KEYS.get(s, ("gaze_cam",)))
    if want & sealed:
        z = np.load(AD.RECORDS[s], allow_pickle=False)
        subj = np.array([norm_id(s, x) for x in z["subject"].astype(str)])
        idx = np.flatnonzero(np.isin(subj, list(want)))
        rec = {k: z[k][idx] for k in keys if k in z.files}
        rec["row_index"] = idx
    else:
        rec, _ = R.load_record(AD.RECORDS[s], keys, roles=("open", "tune", "train"))
        subj = np.array([norm_id(s, x) for x in rec["subject"].astype(str)])
        keep = np.isin(subj, list(want))
        rec = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(keep) else v) for k, v in rec.items()}
    rec["subject"] = np.array([norm_id(s, x) for x in rec["subject"].astype(str)])
    return rec


def float_shipped(rec):
    """control_s0 float ONNX on gdref features of the float landmarks, as tools/models/gaze/gz_scorecard.py predict."""
    sys.path.insert(0, str(WT / "tools/models/gaze"))
    import onnxruntime as ort
    import cside
    from gdref import records as R
    from gz_extract import features
    from paths import GD_ONNX
    valid = R.valid_rows(rec)
    sel = np.flatnonzero(valid)
    n = len(rec["subject"])
    g_cam = np.full((n, 3), np.nan)
    ray_all = np.full((n, 3), np.nan)
    if len(sel):
        lm, w, h = rec["lm"][sel], rec["w"][sel].astype(np.float64), rec["h"][sel].astype(np.float64)
        K = rec["K"][sel].astype(np.float64) if "K" in rec else np.full((len(sel), 4), np.nan)
        miss = ~np.isfinite(K).all(1)
        K[miss] = R.nominal_K(w[miss], h[miss])
        ray = R.ray_from_landmarks(lm, w, h, K)
        x = features(lm, w, h)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(GD_ONNX), so, providers=["CPUExecutionProvider"])
        i, o = sess.get_inputs()[0].name, sess.get_outputs()[0].name
        g = np.concatenate([sess.run([o], {i: x[j:j + 4096]})[0] for j in range(0, len(x), 4096)]).astype(np.float64)
        g = g / np.linalg.norm(g, axis=1, keepdims=True)
        good = np.isfinite(ray).all(1)
        gc = np.full((len(g), 3), np.nan)
        gc[good] = cside.ray_to_cam(g[good], ray[good])
        g_cam[sel] = gc
        ray_all[sel] = ray
    return g_cam, valid & np.isfinite(g_cam).all(1), ray_all


def score_float_set(s, subs, allow_sealed):
    from tools.gaze_eval import score as S
    from tools.gaze_eval.arms import data as AD
    rec = float_rows(s, subs, allow_sealed)
    lab = AD._labels(s, rec)
    g, v, ray = float_shipped(rec)
    const = S.constant_pred(ray)
    out = S.score_path(g, v, lab, rec["subject"].astype(str), const)
    out["label"] = "host float (shipped model control_s0 float ONNX on the record's float MediaPipe landmarks; no device path: no image adapter)"
    out["rows"] = int(len(lab))
    out["subjects"] = sorted(set(rec["subject"].tolist()))
    return out, rec["row_index"], g


# ------------------------------------------------------------------------------------------------ the run
def run(procs=8, dry=False, log=print):
    from tools.gaze_eval import devpath as D
    p = load_protocol()
    if dry:
        dev = {s: list(x) for s, x in DRY_SUBJECTS.items()}
        flt = {s: (x or [p["sets"][s]["subjects"]["validation"][0]]) for s, x in DRY_FLOAT.items()}
        for s, x in list(dev.items()) + list(flt.items()):
            assert not set(x) & set(p["sets"][s]["subjects"]["sealed"]), f"dry run would touch sealed {s}"
            assert set(x) <= set(p["sets"][s]["subjects"]["validation"]), f"dry run subjects must be validation: {s}"
        out_path, rows_path = DRY_OUT, DRY_ROWS_OUT
    else:
        dev = {s: list(p["sets"][s]["subjects"]["sealed"]) for s in DEVICE_SETS if p["sets"][s]["subjects"]["sealed"]}
        flt = {s: list(p["sets"][s]["subjects"]["sealed"]) for s in FLOAT_SETS if p["sets"][s]["subjects"]["sealed"]}
        out_path, rows_path = OUT, ROWS_OUT
        if out_path.exists():
            raise SystemExit(f"{out_path} exists: sealed scoring #1 runs once")
    vc, vh = variants(dry)
    out = dict(what="Sealed scoring #1 (PROTOCOL 9): configuration C" if not dry else
               "DRY RUN on validation subjects (no sealed row): the sealed scoring #1 code path for configuration C",
               configuration=dict(name="C", graphs="shipped control_s0 (firmware gaze_A / gaze_B int16)",
                                  front_end="association + refresh fix", lib=str(LIB_C.relative_to(WT)), lib_sha256=SHA_C,
                                  same_rows_as=dict(lib="build_orch/scratch/firmware/front/lib_c_e960939.so", sha256=SHA_C_E960939,
                                                    commit=C_COMMIT, by="firmware agent")),
               reference_lines=dict(a_old_front_end=dict(lib=str(LIB_H.relative_to(WT)), sha256=SHA_H, source=str(LIB_H_SRC.relative_to(WT)),
                                                         note="shipped graphs on the H_hyb front end; host only; nothing decided"),
                                    b_v9=dict(weights=str(RIDGE_V9.relative_to(WT)), sha256=sha256(RIDGE_V9),
                                              note="V9 ship fit on C's features; host only; nothing decided")),
               labels={"device": "host device-path", "float": "host float"}, procs=procs, sets={}, float_only_sets={},
               reference_a_old_front_end={})
    if not dry:
        commit, row = commit_log_row(WT / "docs/gaze_eval/PROTOCOL.md", list(dev), list(flt), str(out_path.relative_to(WT)))
        out["protocol_row"] = row
        log(f"PROTOCOL 9 row appended and committed (scoring code {commit}); scoring starts")
    out["git_commit"] = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    valid_rows = {}
    for s, subs in dev.items():                                  # 1. headline C
        for u in subs:
            D.run_subject(s, u, vc, procs=procs, allow_sealed=not dry, log=lambda m: log(m))
        out["sets"][s], valid_rows[s] = score_device_set(s, subs, vc["name"], p, v9=True)
        _write(out, out_path)
    rows = dict(what="per-subject valid labelled device rows (record row_index) of configuration C, and the PROTOCOL 14.2 board "
                     "subset", valid_rows=valid_rows, board_subset=board_subset(valid_rows))
    _write(rows, rows_path)
    for s, subs in flt.items():                                  # float-only sets
        out["float_only_sets"][s], _, _ = score_float_set(s, subs, allow_sealed=not dry)
        _write(out, out_path)
    out["seconds_headline"] = round(time.time() - t0, 1)
    for s, subs in dev.items():                                  # 2a. reference: old front end
        for u in subs:
            D.run_subject(s, u, vh, procs=procs, allow_sealed=not dry, log=lambda m: log(m))
        r, _ = score_device_set(s, subs, vh["name"], p, v9=False)
        r["label"] = "REFERENCE (host only, nothing decided): shipped graphs on the old H_hyb front end"
        out["reference_a_old_front_end"][s] = r
        _write(out, out_path)
    out["seconds_total"] = round(time.time() - t0, 1)
    if dry:
        out["dry_checks"] = dry_checks(out, dev, flt, vc["name"], vh["name"])
    _write(out, out_path)
    return out


RESUME_ORDER = ("mpiifacegaze", "sjtugaze", "ivgaze")      # MPIIFaceGaze first: the board subset needs LBW + MPIIFaceGaze


def resume(procs=8, log=print, references=True):
    """Resume sealed scoring #1 after the crash (PROTOCOL 9a erratum): the sets already written in OUT stand exactly as written;
    the remaining device sets are scored in RESUME_ORDER, the valid-row list and board subset are written as soon as every
    BOARD_SETS set exists, then the float-only sets, then (optionally) the old-front-end reference. Never reruns a written set."""
    from tools.gaze_eval import devpath as D
    if not OUT.exists():
        raise SystemExit(f"{OUT} missing: nothing to resume")
    if not logged_once((WT / "docs/gaze_eval/PROTOCOL.md").read_text()):
        raise SystemExit("sealed scoring #1 is not logged: nothing to resume")
    p = load_protocol()
    out = json.loads(OUT.read_text())
    done = set(out.get("sets", {}))
    if not done:
        raise SystemExit("no set was written before the crash: nothing to resume")
    vc, vh = variants(False)
    dev = {s: list(p["sets"][s]["subjects"]["sealed"]) for s in DEVICE_SETS if p["sets"][s]["subjects"]["sealed"]}
    flt = {s: list(p["sets"][s]["subjects"]["sealed"]) for s in FLOAT_SETS if p["sets"][s]["subjects"]["sealed"]}
    out.setdefault("resumed", []).append(dict(after_sets=sorted(done), erratum="PROTOCOL 9a (row with no placeable landmark point "
                                              "counted as no face)", git_commit=subprocess.run(
                                                  ["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()))
    _write(out, OUT)
    t0 = time.time()
    valid_rows = {}
    for s in [x for x in DEVICE_SETS if x in done]:           # valid rows of the written sets, from their caches; numbers untouched
        chk, valid_rows[s] = score_device_set(s, dev[s], vc["name"], p, v9=True)
        same = chk["paths"]["device"] == out["sets"][s]["paths"]["device"]
        out["resumed"][-1][f"{s}_recomputed_equals_written"] = bool(same)
        log(f"{s}: written figures kept; recomputed from the caches equal: {same}")
    rows_written = False
    order = [x for x in RESUME_ORDER if x in dev and x not in done] + [x for x in DEVICE_SETS if x in dev and x not in done
                                                                       and x not in RESUME_ORDER]
    for s in order:
        for u in dev[s]:
            D.run_subject(s, u, vc, procs=procs, allow_sealed=True, log=lambda m: log(m))
        out["sets"][s], valid_rows[s] = score_device_set(s, dev[s], vc["name"], p, v9=True)
        _write(out, OUT)
        if not rows_written and all(b in valid_rows for b in BOARD_SETS):
            _write(dict(what="per-subject valid labelled device rows (record row_index) of configuration C, and the PROTOCOL 14.2 "
                             "board subset (written when the board sets were scored)", valid_rows=valid_rows,
                        board_subset=board_subset(valid_rows)), ROWS_OUT)
            rows_written = True
            log(f"board subset written: {ROWS_OUT.relative_to(WT)}")
    _write(dict(what="per-subject valid labelled device rows (record row_index) of configuration C, and the PROTOCOL 14.2 board "
                     "subset", valid_rows=valid_rows, board_subset=board_subset(valid_rows)), ROWS_OUT)
    for s, subs in flt.items():
        if s not in out.get("float_only_sets", {}):
            out.setdefault("float_only_sets", {})[s], _, _ = score_float_set(s, subs, allow_sealed=True)
            _write(out, OUT)
    out["seconds_headline_resumed"] = round(time.time() - t0, 1)
    _write(out, OUT)
    if references:
        for s, subs in dev.items():
            if s in out.get("reference_a_old_front_end", {}):
                continue
            for u in subs:
                D.run_subject(s, u, vh, procs=procs, allow_sealed=True, log=lambda m: log(m))
            r, _ = score_device_set(s, subs, vh["name"], p, v9=False)
            r["label"] = "REFERENCE (host only, nothing decided): shipped graphs on the old H_hyb front end"
            out.setdefault("reference_a_old_front_end", {})[s] = r
            _write(out, OUT)
    out["seconds_total_resumed"] = round(time.time() - t0, 1)
    _write(out, OUT)
    return out


def _write(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def dry_checks(out, dev, flt, vc_name, vh_name):
    """Dry run against the earlier caches: C vs shipped_assoc_rf (lib_assoc_rf, the same bytes), H_hyb ref vs shipped (the old
    validation caches), V9 on both C caches, float path vs results/preds/score_float."""
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval.arms import data as AD
    base_new = json.loads((M1 / "baseline_dev_assoc_rf.json").read_text())
    base_old = json.loads((M1 / "baseline_dev.json").read_text())
    chk = {}
    for s, subs in dev.items():
        for name, ref_var, base in ((vc_name, "shipped_assoc_rf", base_new), (vh_name, "shipped", base_old)):
            a, b = D.load_cache(name, s, subs), D.load_cache(ref_var, s, subs)
            fa, fb = a["flags"].astype(int), b["flags"].astype(int)
            both = ((fa & 2) > 0) & ((fb & 2) > 0)
            dg = G.ang_err(a["gaze"][both].astype(np.float64), b["gaze"][both].astype(np.float64)) if both.any() else np.array([np.nan])
            new = out["sets"][s] if name == vc_name else out["reference_a_old_front_end"][s]
            ps = new["paths"]["device"]["valid_frames"]["per_subject"]
            bs = base["sets"][s]["paths"]["device"]["valid_frames"]["per_subject"]
            chk[f"{s}:{name}_vs_{ref_var}"] = dict(rows=int(len(fa)), same_row_index=bool(np.array_equal(a["row_index"], b["row_index"])),
                                                   flags_equal_share=float((fa == fb).mean()), max_gaze_angle_deg=float(np.nanmax(dg)),
                                                   per_subject_new={u: ps.get(str(u)) for u in subs},
                                                   per_subject_earlier={u: bs.get(str(u)) for u in subs})
        g1, v1 = v9_device(D.load_cache(vc_name, s, subs), "device")
        g2, v2 = v9_device(D.load_cache("shipped_assoc_rf", s, subs), "device")
        m = v1 & v2
        chk[f"{s}:v9_on_c_vs_on_shipped_assoc_rf"] = dict(rows=int(m.sum()), valid_equal=bool(np.array_equal(v1, v2)),
                                                         max_angle_deg=float(np.nanmax(G.ang_err(g1[m], g2[m]))) if m.any() else None)
    for s, subs in flt.items():
        rec = float_rows(s, subs, allow_sealed=False)
        g, v, _ = float_shipped(rec)
        ref = AD.shipped_float(s, rec["row_index"])
        m = v & np.isfinite(ref).all(1)
        chk[f"{s}:float_vs_score_float"] = dict(rows=int(len(v)), compared=int(m.sum()), valid_here=int(v.sum()),
                                                valid_in_score_float=int(np.isfinite(ref).all(1).sum()),
                                                max_angle_deg=float(np.max(G.ang_err(g[m], ref[m]))) if m.any() else None)
    return chk


# ------------------------------------------------------------------------------------------------ board stills (PROTOCOL 14.2)
def board_stills(out_path, dry=False, limit=None, log=print):
    """Render the board subset as grey stills (U = V = 128) in the build_hw/inject/val200_rg.npz format, plus the twin (C's
    pinned lib) per still on exactly those stills, and set / subject / row_index per still."""
    sys.path.insert(0, str(WT / "tools/hw"))
    import inject_face as IF
    import tests.we2app_lib as WL0
    from tools.gaze_eval import devpath as D
    rows_path = DRY_ROWS_OUT if dry else ROWS_OUT
    if not dry:
        if not logged_once((WT / "docs/gaze_eval/PROTOCOL.md").read_text()):
            raise SystemExit("sealed scoring #1 is not logged yet: the board stills are drawn from its valid rows")
    if not rows_path.exists():
        raise SystemExit(f"{rows_path} missing: run the scoring first")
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
                frames.append(i420[:IF.Y_BYTES].reshape(IF.H, IF.W))
                lenses.append(np.asarray(j["lens"], np.float32))
                srcs.append(f"{u}:{j['src']}")
                labels.append(np.asarray(d["label"][i], np.float64))
                sets.append(s)
                subjects.append(str(u))
                rix.append(int(r))
                if limit and len(frames) >= limit:
                    break
            log(f"{s} {u}: {len(frames)} stills so far")
            if limit and len(frames) >= limit:
                break
        if limit and len(frames) >= limit:
            break
    lib_c, _ = pinned_libs()
    D._init(dict(D.SHIPPED, lib=str(lib_c)))
    s_, WL, L = D._W["s"], D._W["WL"], D._W["L"]
    fid, res = 0, []
    for y, lens in zip(frames, lenses):
        r, fid = IF.twin_still(s_, WL, L, y, lens, fid)
        res.append(r)
    keys = ("flags", "why", "det", "pres", "iod", "n", "face_at", "face")
    out = dict(y=np.stack(frames), lens=np.stack(lenses), src=np.array(srcs), label=np.stack(labels), twin_lib=str(lib_c),
               lm=np.stack([r["lm"] for r in res]).astype(np.float32),
               gaze=np.array([r.get("gaze", [np.nan] * 3) for r in res], np.float32),
               ypr=np.array([r.get("ypr", [np.nan] * 3) for r in res], np.float32),
               set=np.array(sets), subject=np.array(subjects), row_index=np.array(rix, np.int64))
    for k in keys:
        out[k] = np.array([r.get(k, -1 if k in ("flags", "why") else np.nan) for r in res])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)
    log(f"{len(res)} stills, {int(out['face'].sum())} with a face (host twin) -> {out_path}")
    return out
