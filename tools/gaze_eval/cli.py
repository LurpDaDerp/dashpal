"""Command line of the gaze evaluation harness.

  lbw-refit                       PROTOCOL 3.2: K refit on the 18 tune drivers, eye-midpoint labels; writes results/m1/lbw_refit.json
  throughput [--n 200]            device-path frames/s per process on LBW rows; writes results/m1/throughput.json
  devpath --set S --part P        device-path caches for the subjects of part P (validation / train_fit / train_pool) of set S
  baseline                        results/m1/baseline_dev.json: shipped model, device path and float path, validation subjects
  sealed [--dry-validation]       sealed scoring #1 of configuration C (sealed_c.py); refuses unless --i-am-dashpal-impl-sealed-run-1
                                  is given; appends and commits the protocol log row (PROTOCOL 9) before rendering any sealed row;
                                  --dry-validation runs the same path on validation subjects only
  sealed-board-stills --out F     PROTOCOL 14.2 board subset (grey stills + twin per still) from sealed scoring #1's valid rows

Run: PYTHONPATH=$WT $WT/.venv-models/bin/python -B -m tools.gaze_eval.cli <command> ...
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools.gaze_eval import load_protocol
from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G

WT = Path(__file__).resolve().parents[2]
M1 = WT / "tools/models/gaze/results/m1"
PROTOCOL_MD = WT / "docs/gaze_eval/PROTOCOL.md"
SEALED_FLAG = "--i-am-dashpal-impl-sealed-run-1"


def _stats(e):
    e = np.asarray(e, np.float64)
    e = e[np.isfinite(e)]
    return dict(n=int(len(e)), mean=float(e.mean()), median=float(np.median(e)), p90=float(np.percentile(e, 90)),
                p99=float(np.percentile(e, 99)), max=float(e.max()))


def cmd_lbw_refit(args):
    p = load_protocol()
    tune = p["sets"]["lbw"]["subjects"]["train_pool"]
    raw = A.lbw_raw(tune)
    K, fit = A.lbw_fit_intrinsics(raw)
    main, pub, eye, n_eyes = A.lbw_labels(raw)
    out = dict(what="PROTOCOL 3.2 LBW camera matrix refit on the 18 tune drivers, and the eye-midpoint line-of-sight labels",
               label="host float (annotation geometry only)", drivers=tune,
               raw_frames=int(len(main)), raw_frames_no_valid_eye=int((n_eyes == 0).sum()),
               K_refit=dict(K=K.tolist(), fx=K[0], fy=K[1], cx=K[2], cy=K[3], **fit))
    # compare with the cache K (fitted on all 28 drivers, sealed included) and the cache label, on the tune record rows
    d = A.load("lbw", tune)
    Kc = d["K_cache"][0]
    out["K_cache"] = dict(K=Kc.tolist(), source="GD lbw__g2rec.npz K (all 28 drivers, stride 5)")
    has = np.isfinite(d["lm"][:, [33, 263], :2]).all((1, 2))
    lm = d["lm"][has].astype(np.float64)
    px = 0.5 * (lm[:, 33, :2] + lm[:, 263, :2]) * 800.0
    r_new = G.pixel_ray(px, K)
    r_old = G.pixel_ray(px, Kc)
    out["K_change_landmark_ray_deg"] = dict(rows=int(has.sum()), **_stats(G.ang_err(r_new, r_old)))
    # the same eye pixel through both lenses also moves the float-path g_cam by the same rotation: report that too
    pr = np.load(WT / "build_models/gaze/rows/score_lbw__g2rec.npz")
    pf = np.load(WT / "tools/models/gaze/results/preds/score_float/lbw__g2rec.npz")
    rix = pr["row_index"][pr["pred_rows"]]
    pos = {r: i for i, r in enumerate(d["row_index"])}
    j = np.array([pos.get(r, -1) for r in rix])
    okj = j >= 0
    lmj = d["lm"][j[okj]].astype(np.float64)
    ray_new = G.unit(np.array([G.landmark_ray(l, 800, 800, K) for l in lmj]))
    g_old = G.cam_from_ray(pf["g_ray"][okj].astype(np.float64), pr["ray"][okj].astype(np.float64))
    g_new = G.cam_from_ray(pf["g_ray"][okj].astype(np.float64), ray_new)
    out["K_change_float_gcam_deg"] = dict(rows=int(okj.sum()), **_stats(G.ang_err(g_new, g_old)))
    ok = np.isfinite(d["label"]).all(1) & np.isfinite(d["label_pub"]).all(1)
    out["label_change_deg"] = dict(rows=int(ok.sum()), rows_without_label=int((~ok).sum()),
                                   main_vs_cache=_stats(G.ang_err(d["label"][ok], d["label_pub"][ok])),
                                   raw_mean_dir_vs_cache=_stats(G.ang_err(d["label_pub_raw"][ok], d["label_pub"][ok])))
    ly, lp = G.yaw_pitch_deg(d["label"][ok])
    cy, cp = G.yaw_pitch_deg(d["label_pub"][ok])
    out["label_change_signed_deg"] = dict(yaw_main_minus_cache=float(np.mean(ly - cy)), pitch_main_minus_cache=float(np.mean(lp - cp)))
    out["eye_depth_mm"] = _stats(d["eye_mm"][ok][:, 2])
    M1.mkdir(parents=True, exist_ok=True)
    A.LBW_REFIT_JSON.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("K_refit", "K_change_landmark_ray_deg", "K_change_float_gcam_deg", "label_change_deg")},
                     indent=1))


def cmd_throughput(args):
    import time
    from tools.gaze_eval import devpath as D
    p = load_protocol()
    d = A.load("lbw", [args.subject])
    idx = np.linspace(0, len(d["subject"]) - 1, args.n).astype(int)
    jobs, _ = D.plan_rows(d, idx)
    out = dict(what="host device-path throughput on LBW stills (render + I420 + 3..8 feeds + float-landmark gaze stage)",
               label="host device-path (timing of the host harness, not the board)", subject=args.subject, n=args.n, runs={})
    for procs in args.procs:
        t0 = time.time()
        res = D.run_jobs(jobs, D.SHIPPED, procs=procs)
        dt = time.time() - t0
        feeds = int(sum(r["feeds"] for r in res))
        out["runs"][str(procs)] = dict(procs=procs, seconds=round(dt, 2), stills_per_s_total=len(jobs) / dt,
                                       stills_per_s_per_process=len(jobs) / dt / procs, pipeline_frames=feeds,
                                       pipeline_frames_per_s_per_process=feeds / dt / procs,
                                       mean_still_s_in_worker=float(np.mean([r["t_total"] for r in res])),
                                       mean_render_s=float(np.mean([r["t_render"] for r in res])))
        print(procs, out["runs"][str(procs)], flush=True)
    rows = {}
    for s in ("lbw", "mpiifacegaze"):
        subs = p["sets"][s]["subjects"]
        dd = {part: len(A._record_rows(s, subs[part], ("subject",), False)["subject"]) for part in ("validation", "train_fit")}
        rows[s] = dd
    total = sum(sum(v.values()) for v in rows.values())
    best = max(out["runs"].values(), key=lambda r: r["stills_per_s_total"])
    out["rows"] = rows
    out["rows_total"] = total
    out["projection"] = dict(procs=best["procs"], stills_per_s_total=best["stills_per_s_total"],
                             hours_lbw_mpii_train_and_validation=total / best["stills_per_s_total"] / 3600,
                             hours_validation_only=sum(v["validation"] for v in rows.values()) / best["stills_per_s_total"] / 3600)
    M1.mkdir(parents=True, exist_ok=True)
    (M1 / "throughput.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["rows"]), json.dumps(out["projection"]))


def tagged_variant(tag="", lib=""):
    """The shipped front end, or a firmware change (tag) through its own host library (a copy) with its own caches."""
    from tools.gaze_eval import devpath as D
    v = dict(D.SHIPPED, name="shipped" + (f"_{tag}" if tag else ""))
    if lib:
        v["lib"] = str(Path(lib).resolve())
    return v


def cmd_devpath(args):
    from tools.gaze_eval import devpath as D
    p = load_protocol()
    variant = tagged_variant(args.tag, args.lib)
    for set_name in args.set:
        part = args.part
        if part == "sealed":
            raise SystemExit("devpath never runs sealed subjects; use the `sealed` command")
        subs = args.subjects or p["sets"][set_name]["subjects"][part]
        for sub in subs:
            D.run_subject(set_name, sub, variant, procs=args.procs, overwrite=args.overwrite,
                          log=lambda m: print(m, flush=True))


def train_pitch_mean(set_name, p=None):
    """Mean label pitch (main label) over the train_fit subjects' rows (PROTOCOL 6, 'pitch replaced by the training mean')."""
    p = p or load_protocol()
    subs = p["sets"][set_name]["subjects"]["train_fit"]
    if set_name == "lbw":
        main, _, _, n = A.lbw_labels(A.lbw_raw(subs))
        g = main[n > 0]
    elif set_name == "mpiifacegaze":
        r = A._record_rows(set_name, subs, ("x_target3d", "x_eye3d", "x_label_ok"), False)
        g = G.unit(r["x_target3d"] - r["x_eye3d"])[r["x_label_ok"].astype(bool)]
    elif set_name == "sjtugaze":
        r = A._record_rows(set_name, subs, ("x_gaze_left", "x_gaze_right"), False)
        g = G.unit(G.unit(r["x_gaze_left"]) + G.unit(r["x_gaze_right"]))
    else:
        r = A._record_rows(set_name, subs, ("gaze_cam",), False)
        g = G.unit(r["gaze_cam"])
    g = g[np.isfinite(g).all(1)]
    return float(np.mean(G.yaw_pitch_deg(g)[1]))


def float_g_ray_for(set_name, row_index):
    """control_s0 float predictions (results/preds/score_float, g_ray) joined to record rows; NaN where the float cache had no face."""
    stem = A.RECORD[set_name]
    r = np.load(WT / f"build_models/gaze/rows/score_{stem}.npz")
    pf = np.load(WT / f"tools/models/gaze/results/preds/score_float/{stem}.npz")
    pos = {int(ri): k for k, ri in enumerate(r["row_index"][r["pred_rows"]])}
    out = np.full((len(row_index), 3), np.nan)
    for i, ri in enumerate(row_index):
        k = pos.get(int(ri))
        if k is not None:
            out[i] = pf["g_ray"][k]
    return out


def score_set_cache(set_name, subjects, variant="shipped", p=None):
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import score as S
    c = D.load_cache(variant, set_name, subjects)
    fg = float_g_ray_for(set_name, c["row_index"])
    paths = S.paths_from_cache(c, fg, ray_policy="annot" if set_name == "ivgaze" else "device")
    const = S.constant_pred(c["ray_annot"], c["ray_float"])
    tpm = train_pitch_mean(set_name, p)
    pitch_unreliable = set_name == "ivgaze"
    res = dict(subjects=list(subjects), rows=int(len(c["subject"])), train_pitch_mean_deg=tpm, paths={})
    for k, (g, v) in paths.items():
        res["paths"][k] = S.score_path(g, v, c["label"].astype(np.float64), c["subject"], const, camera=c["camera"],
                                       train_pitch_mean=tpm, per_camera=set_name == "sjtugaze")
    res["paths"]["device"]["label"] = "host device-path"
    res["paths"]["device_annot"]["label"] = "host device-path (stage swap: annotated ray)"
    res["paths"]["quant_float"]["label"] = "host device-path gaze stage on float landmarks (stage swap)"
    if "float" in res["paths"]:
        res["paths"]["float"]["label"] = "host float"
    res["loss_decomposition_common_rows"] = S.common_rows_block(paths, c["label"].astype(np.float64), c["subject"])
    res["stage_bias_check"] = S.stage_bias_check(res["paths"])
    hs = S.head_split(c, c["label"].astype(np.float64), c["subject"], paths["device"][1], c["ray"].astype(np.float64))
    res["head_eye_split"] = hs if hs is not None else "no ground-truth head in this set (the head/eye split is not measurable)"
    if hs is not None:
        for ax in ("yaw", "pitch"):
            a, b = hs[f"head_{ax}_bias"], hs[f"eye_in_head_{ax}_bias"]
            res["stage_bias_check"][f"{ax}_bias"]["head"] = a
            res["stage_bias_check"][f"{ax}_bias"]["eye_in_head"] = b
            if abs(a) > S.STAGE_BIAS_CANCEL_DEG and abs(b) > S.STAGE_BIAS_CANCEL_DEG and a * b < 0:
                res["stage_bias_check"]["cancelling_axes"].append(f"{ax}_bias (head vs eye-in-head)")
                res["stage_bias_check"]["headline_invalid"] = True
        res["head_eye_split"]["label"] = "host device-path; head truth: " + {
            "sjtugaze": "x_head_R_annot (image-based annotation)", "mpiifacegaze": "x_head_R_annot (noisy 6-point PnP)",
            "ivgaze": "x_head_R_annot (dataset face-model fit)", "columbia": "nominal P (head yaw relative to the ray)"}.get(set_name, "")
    lp = S.score_path(paths["device"][0], paths["device"][1], c["label_pub"].astype(np.float64), c["subject"], const)
    res["device_vs_published_label"] = dict(subject_mean=lp["valid_frames"].get("subject_mean"),
                                            all_frames_subject_mean=lp["all_frames"].get("subject_mean"))
    flags = c["flags"].astype(int)
    found = c["face_feed"].astype(int) > 0
    res["device_diagnostics"] = dict(face_share=float(((flags & 1) > 0).mean()),
                                     track_drop_share=float((found & ((flags & 1) == 0)).mean()),   # found at a feed, lost by the last
                                     found_any_feed_share=float(found.mean()), gaze_ran_share=float(((flags & 0x400) > 0).mean()),
                                     why_counts={str(k): int(v) for k, v in zip(*np.unique(c["why"], return_counts=True))},
                                     iod_px_median=float(np.nanmedian(np.where((flags & 1) > 0, c["iod_px"], np.nan))),
                                     feeds_mean=float(c["feeds"].mean()), shifted_share=float((np.abs(c["shift"]).sum(1) > 0).mean()),
                                     box_src={str(k): int(v) for k, v in zip(*np.unique(c["box_src"], return_counts=True))})
    if pitch_unreliable:
        res["pitch_unreliable"] = True
    return res


def cmd_baseline(args):
    from tools.gaze_eval import devpath as D
    p = load_protocol()
    vname = tagged_variant(args.tag)["name"]
    out = dict(what="Baseline: the shipped model (control_s0, firmware gaze_A/gaze_B int16 graphs on the device path; float ONNX on the "
                    "float path) on the VALIDATION subjects of every set processed. Absolute error, no offsets (PROTOCOL 5, 6).",
               labels={"device": "host device-path", "float": "host float"}, protocol="docs/gaze_eval/PROTOCOL.md (A0 + amendments 1, 2)",
               git_commit=subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               lbw_K=A.lbw_K(p).tolist(), sets={}, missing={})
    for set_name in args.set:
        subs = p["sets"][set_name]["subjects"]["validation"]
        miss = [s for s in subs if not D.cache_path(vname, set_name, s).exists()]
        if miss:
            out["missing"][set_name] = miss
            continue
        out["sets"][set_name] = score_set_cache(set_name, subs, variant=vname, p=p)
        r = out["sets"][set_name]["paths"]
        print(set_name, {k: (round(v["valid_frames"].get("subject_mean", float("nan")), 3), round(v["valid_share"], 3),
                             round(v["all_frames"].get("subject_mean", float("nan")), 3)) for k, v in r.items()}, flush=True)
    if "lbw" in out["sets"] and "mpiifacegaze" in out["sets"]:
        from tools.gaze_eval import score as S
        out["validation_mean_device"] = S.validation_mean(out["sets"]["lbw"]["paths"]["device"]["valid_frames"]["subject_mean"],
                                                          out["sets"]["mpiifacegaze"]["paths"]["device"]["valid_frames"]["subject_mean"])
    M1.mkdir(parents=True, exist_ok=True)
    if args.tag:
        out["front_end"] = args.tag
    (M1 / ("baseline_dev" + (f"_{args.tag}" if args.tag else "") + ".json")).write_text(json.dumps(out, indent=1) + "\n")


def sealed_log_row(sets, commit, evidence, date=None):
    """The PROTOCOL 9 row of sealed scoring #1 (configuration C; tools/gaze_eval/sealed_c.py)."""
    from tools.gaze_eval import sealed_c as SC
    date = date or datetime.date.today().isoformat()
    dev = [s for s in sets if s not in SC.FLOAT_SETS]
    return SC.log_row(dev, [s for s in sets if s in SC.FLOAT_SETS], commit, evidence, date)


def append_sealed_log(row, path=PROTOCOL_MD):
    """Append the row to the PROTOCOL 9 table before any sealed number exists; refuse if a baseline row (#1) is already logged."""
    text = path.read_text()
    head = "| # | Date | Commit of the scored configuration |"
    if head not in text:
        raise SystemExit("PROTOCOL.md section 9 table not found")
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(head))
    j = i + 2
    while j < len(lines) and lines[j].startswith("|"):
        if lines[j].startswith("| 1 |"):
            raise SystemExit("PROTOCOL.md already logs sealed scoring #1 (the baseline); it may run only once")
        j += 1
    k = j
    if lines[k - 1].replace("|", "").strip() == "":      # the empty template row is replaced
        lines[k - 1] = row
    else:
        lines.insert(k, row)
    path.write_text("\n".join(lines) + ("\n" if text.endswith("\n") else ""))


def cmd_sealed(args):
    """Sealed scoring #1 of configuration C (tools/gaze_eval/sealed_c.py). --dry-validation: the same path on validation
    subjects only (no flag needed, no log row, separate caches and output)."""
    from tools.gaze_eval import sealed_c as SC
    if args.dry_validation:
        SC.run(procs=args.procs, dry=True, log=lambda m: print(m, flush=True))
        print(f"wrote {SC.DRY_OUT.relative_to(WT)}")
        return
    if not args.i_am_dashpal_impl_sealed_run_1:
        raise SystemExit(f"refused: the single sealed scoring #1 needs {SEALED_FLAG} (dashpal-impl decides when it runs)")
    if args.resume:
        SC.resume(procs=args.procs, log=lambda m: print(m, flush=True), references=not args.no_references)
    else:
        SC.run(procs=args.procs, dry=False, log=lambda m: print(m, flush=True))
    print(f"wrote {SC.OUT.relative_to(WT)}")


def cmd_sealed_board_stills(args):
    """PROTOCOL 14.2 board subset as grey stills plus the twin per still (after sealed scoring #1; or --dry-validation)."""
    from tools.gaze_eval import sealed_c as SC
    if not args.dry_validation and not args.i_am_dashpal_impl_sealed_run_1:
        raise SystemExit(f"refused: the sealed board stills need {SEALED_FLAG}")
    SC.board_stills(Path(args.out), dry=args.dry_validation, limit=args.limit, log=lambda m: print(m, flush=True))


# ------------------------------------------------------------------------------------------------ face-size sweep (PROTOCOL 10.5)
SWEEP_IODS = (45, 60, 90, 120)
SWEEP_DIR = WT / "build_models/gaze/sweep"
SWEEP_TRAIN_STRIDE = 3     # design choice (cost): every 3rd train_fit row is landmarked per scale for the ridge fit
FACE_TASK = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/face_landmarker.task")   # stock MediaPipe model of the float caches
_MP = {}


def _mp_init():
    import cv2
    cv2.setNumThreads(1)
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opt = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(FACE_TASK)), running_mode=vision.RunningMode.IMAGE,
                                       num_faces=1, min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
                                       output_face_blendshapes=False, output_facial_transformation_matrixes=True)
    _MP.update(mp=mp, lmk=vision.FaceLandmarker.create_from_options(opt))


def _mp_job(job):
    """Render the still at one face size (one similarity, face centre on the frame centre) and run float MediaPipe on it."""
    img = A.read_src(job["set"], job["src"])
    frame = G.render(img, job["K"], job["dist"], G.Similarity(*job["sim"]))
    mp = _MP["mp"]
    r = _MP["lmk"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame)))
    if not r.face_landmarks:
        return None, None
    lm = np.array([[q.x, q.y, q.z] for q in r.face_landmarks[0]], np.float32)
    return lm, np.asarray(r.facial_transformation_matrixes[0], np.float32)


def sweep_plan(d, iod):
    """Similarity per row: s = iod / (undistorted float-cache outer-corner distance), face-box centre -> device principal point.
    Rows without a float-cache face cannot be placed and are skipped (counted)."""
    jobs, keep = [], []
    for i in range(len(d["subject"])):
        lm = d["lm"][i]
        if not np.isfinite(lm[:, :2]).all():
            continue
        w, h = int(d["w"][i]), int(d["h"][i])
        px = G.undistort_px(lm[:, :2].astype(np.float64) * [w, h], d["K"][i], d["dist"][i])
        s = iod / float(np.linalg.norm(px[33] - px[263]))
        c = 0.5 * (px.min(0) + px.max(0))
        sim = G.Similarity(s, G.DEV_C_CV[0] - s * c[0], G.DEV_C_CV[1] - s * c[1])
        jobs.append(dict(set=d["set"], src=str(d["src"][i]), K=d["K"][i], dist=d["dist"][i], sim=sim.as_tuple(),
                         Kd=sim.device_K(d["K"][i])))
        keep.append(i)
    return jobs, np.array(keep, int)


def sweep_cache(set_name, subjects, iod, stride=1, procs=8):
    """Float MediaPipe landmarks at one face size, cached per (iod, set, subject): reusable (render parameters stored, so patches
    can be cut at the same scale)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    out = {}
    todo = [s for s in subjects if not (SWEEP_DIR / f"iod{iod}" / set_name / f"{s}_stride{stride}.npz").exists()]
    if todo:
        with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=_mp_init) as ex:
            for sub in todo:
                d = A.load(set_name, [sub])
                rows = np.arange(0, len(d["subject"]), stride)
                dd = {k: (v[rows] if isinstance(v, np.ndarray) and len(v) == len(d["subject"]) else v) for k, v in d.items()}
                jobs, keep = sweep_plan(dd, iod)
                res = list(ex.map(_mp_job, jobs, chunksize=16))
                n = len(jobs)
                lm = np.full((n, 478, 3), np.nan, np.float32)
                mat = np.full((n, 4, 4), np.nan, np.float32)
                for k, (l, m) in enumerate(res):
                    if l is not None:
                        lm[k], mat[k] = l, m
                path = SWEEP_DIR / f"iod{iod}" / set_name / f"{sub}_stride{stride}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, lm=lm, matrix=mat, row_index=dd["row_index"][keep], subject=dd["subject"][keep],
                                    label=dd["label"][keep], K_dev=np.array([j["Kd"] for j in jobs]), sim=np.array([j["sim"] for j in jobs]),
                                    src=dd["src"][keep], rows_total=len(rows), rows_no_float_face=len(rows) - len(keep),
                                    meta=np.array(json.dumps(dict(set=set_name, subject=sub, iod_px=iod, stride=stride, frame="640x480",
                                                                  detector="MediaPipe FaceLandmarker IMAGE, stock face_landmarker.task",
                                                                  label="host float"))))
                print(f"sweep iod {iod} {set_name} {sub}: {n} rows, face {np.isfinite(lm[:, 0, 0]).mean():.3f}", flush=True)
    for sub in subjects:
        z = np.load(SWEEP_DIR / f"iod{iod}" / set_name / f"{sub}_stride{stride}.npz")
        for k in ("lm", "row_index", "subject", "label", "K_dev"):
            out.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def cmd_sweep(args):
    sys.path.insert(0, str(WT / "tools/models/gaze"))
    import onnxruntime as ort
    from gdref.landmarks import landmarks_to_features
    from paths import GD_ONNX
    from tools.gaze_eval import a1_ceiling as A1
    from tools.gaze_eval import score as S
    p = load_protocol()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(GD_ONNX), so, providers=["CPUExecutionProvider"])
    io = (sess.get_inputs()[0].name, sess.get_outputs()[0].name)

    def feats(c):
        ok = np.isfinite(c["lm"].reshape(len(c["lm"]), -1)).all(1) & np.isfinite(c["label"]).all(1)
        X = landmarks_to_features(c["lm"][ok], 640, 480).astype(np.float32)
        mid = 0.5 * (c["lm"][ok][:, 33, :2] + c["lm"][ok][:, 263, :2]).astype(np.float64) * [640, 480]
        Kd = c["K_dev"][ok]
        ray = G.unit(np.stack([(mid[:, 0] - Kd[:, 2]) / Kd[:, 0], (mid[:, 1] - Kd[:, 3]) / Kd[:, 1], np.ones(len(mid))], 1))
        return ok, X, ray

    out = dict(what="PROTOCOL 10.5 face-size sweep (sensitivity only; nothing is chosen from it): float MediaPipe on stills resampled "
                    "by one similarity to outer-corner IOD 45/60/90/120 px in a 640x480 frame; shipped control_s0 float ONNX and a ridge "
                    "model (a1_ceiling.ridge_cv) fitted on train_fit rows at the same scale; validation subjects scored",
               label="host float", train_stride=SWEEP_TRAIN_STRIDE, sets={})
    for set_name in args.set:
        subs = p["sets"][set_name]["subjects"]
        out["sets"][set_name] = {}
        for iod in args.iods:
            va = sweep_cache(set_name, subs["validation"], iod, 1, args.procs)
            tr = sweep_cache(set_name, subs["train_fit"], iod, SWEEP_TRAIN_STRIDE, args.procs)
            okv, Xv, rayv = feats(va)
            okt, Xt, rayt = feats(tr)
            g = np.concatenate([sess.run([io[1]], {io[0]: Xv[j:j + 4096]})[0] for j in range(0, len(Xv), 4096)]).astype(np.float64)
            g_ship = G.cam_from_ray(G.unit(g), rayv)
            yt = G.ray_from_cam(G.unit(tr["label"][okt].astype(np.float64)), rayt)
            pr, lam = A1.ridge_cv(Xt.reshape(len(Xt), -1).astype(np.float64), yt, tr["subject"][okt], Xv.reshape(len(Xv), -1).astype(np.float64))
            g_ridge = G.cam_from_ray(G.unit(pr), rayv)
            lab = va["label"][okv].astype(np.float64)
            sub_v = va["subject"][okv]
            const = -rayv
            r = dict(rows_validation=int(len(okv)), face_found_validation=float(okv.mean()), rows_train=int(len(okt)),
                     face_found_train=float(okt.mean()), ridge_lambda=lam)
            for name, gg in (("shipped_control_s0_float", g_ship), ("ridge_same_scale", g_ridge)):
                sc = S.score_path(gg, np.ones(len(gg), bool), lab, sub_v, const)
                r[name] = dict(subject_mean=sc["valid_frames"]["subject_mean"], frame_mean=sc["valid_frames"]["frame_mean"],
                               median=sc["valid_frames"]["median"], p90=sc["valid_frames"]["p90"],
                               ci95=sc["valid_frames"]["ci95_subject_bootstrap"], yaw_bias=sc["yaw_bias"], pitch_bias=sc["pitch_bias"],
                               pitch_gain=sc["pitch_gain"], pitch_r=sc["pitch_r"])
            out["sets"][set_name][str(iod)] = r
            print(set_name, iod, {k: round(r[k]["subject_mean"], 3) for k in ("shipped_control_s0_float", "ridge_same_scale")},
                  round(r["face_found_validation"], 3), flush=True)
    M1.mkdir(parents=True, exist_ok=True)
    (M1 / "face_size_sweep.json").write_text(json.dumps(out, indent=1) + "\n")


def cmd_crop_side(args):
    """Landmark crop side in sensor pixels (k = 0: the 640 x 480 device frame is the sensor frame) on the validation device-path
    caches: mpg_roi_from_landmarks (host build, the tracker's crop: box of the 478 landmarks, square on the long side, x1.5) on each
    still's final landmarks. For a still the crop of the last feed was set from the previous feed's landmarks, which agree closely."""
    import ctypes as C
    from tools.gaze_eval import devpath as D

    class Roi(C.Structure):
        _fields_ = [("cx", C.c_float), ("cy", C.c_float), ("w", C.c_float), ("h", C.c_float), ("rotation", C.c_float)]
    lib = C.CDLL(D.SHIPPED["lib"])
    lib.mpg_roi_from_landmarks.restype = Roi
    lib.mpg_roi_from_landmarks.argtypes = [C.POINTER(C.c_float), C.c_int, C.c_int]
    p = load_protocol()
    q = [5, 25, 50, 75, 95]
    out = dict(what="landmark crop side (sensor px, ROI before the resample to 256) and outer-corner IOD on validation stills, "
                    "current front end", label="host device-path", method=cmd_crop_side.__doc__.strip(), sets={})
    for set_name in args.set:
        subs = p["sets"][set_name]["subjects"]["validation"]
        if not all(D.cache_path("shipped", set_name, s).exists() for s in subs):
            continue
        c = D.load_cache("shipped", set_name, subs)
        face = (c["flags"].astype(int) & 1) > 0
        lm = c["lm"][face].astype(np.float32)
        side = np.array([max(r.w, r.h) for r in (lib.mpg_roi_from_landmarks(np.ascontiguousarray(l).ctypes.data_as(C.POINTER(C.c_float)),
                                                                             640, 480) for l in lm)])
        iod = np.linalg.norm((lm[:, 33, :2] - lm[:, 263, :2]) * [640, 480], axis=1)
        pct = lambda v: {f"p{k}": float(x) for k, x in zip(q, np.percentile(v, q))}  # noqa: E731
        out["sets"][set_name] = dict(stills=int(len(face)), with_face=int(face.sum()), crop_side_px=pct(side),
                                     share_under_192=float((side < 192).mean()), share_under_200=float((side < 200).mean()),
                                     share_under_256=float((side < 256).mean()), outer_corner_iod_px=pct(iod),
                                     frame_iod_px_p50=float(np.median(c["iod_px"][face])))
        r = out["sets"][set_name]
        print(set_name, {k: round(v) for k, v in r["crop_side_px"].items()}, round(r["share_under_192"], 3), round(r["share_under_200"], 3),
              {k: round(v) for k, v in r["outer_corner_iod_px"].items()}, flush=True)
    M1.mkdir(parents=True, exist_ok=True)
    (M1 / "crop_side.json").write_text(json.dumps(out, indent=1) + "\n")


FARSEAT_STRIDE = {"f3": {"lbw": 4, "mpiifacegaze": 1}, "f8": {"lbw": 8, "mpiifacegaze": 2}}   # design choice (cost); f8 rows are a subset of f3 rows
FARSEAT_FEEDS = {"f3": (3, 8), "f8": (8, 8)}


def farseat_variant(set_name, iod, recipe, tag="", lib="", extra=None):
    """tag: a firmware change measured against the same rows (its own caches); lib: that build's host library (default: the
    tree's build_we2app/libdpv_host.so)."""
    from tools.gaze_eval import devpath as D
    st = FARSEAT_STRIDE[recipe][set_name]
    f, fm = FARSEAT_FEEDS[recipe]
    v = dict(D.SHIPPED, name=f"shipped_iod{iod}_{recipe}_s{st}" + (f"_{tag}" if tag else ""), iod=iod, stride=st, feeds=f,
             feeds_max=fm)
    if lib:
        v["lib"] = str(Path(lib).resolve())
    v.update(extra or {})     # e.g. the F4 landmark stage: {"f4": {...}} (devpath._init)
    return v


def cmd_farseat(args):
    """PROTOCOL 12.4 far-seat lines on the host device path: validation stills rendered at outer-corner IOD 45 / 60 px (one
    similarity, face centred), the board's detector with acquisition tiles and the tracker; recipe f3 = 3 feeds (up to 8 while no
    face), f8 = the still repeated 8 times. Face-found share, valid share and absolute error (host device-path)."""
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import score as S
    p = load_protocol()
    extra = json.loads(args.variant_json) if args.variant_json else None
    only = set(args.subjects.split(",")) if args.subjects else None
    vsubs = lambda s: [x for x in p["sets"][s]["subjects"]["validation"] if only is None or x in only]  # noqa: E731
    if args.run:
        for recipe in args.recipes:
            for iod in args.iods:
                for set_name in args.set:
                    v = farseat_variant(set_name, iod, recipe, args.tag, args.lib, extra)
                    for sub in vsubs(set_name):
                        D.run_subject(set_name, sub, v, procs=args.procs, log=lambda m: print(v["name"], m, flush=True))
    out = dict(what=cmd_farseat.__doc__.strip(), label="host device-path", strides=FARSEAT_STRIDE, sets={})
    if args.tag:
        out["tag"] = args.tag
    for set_name in args.set:
        subs = vsubs(set_name)
        out["sets"][set_name] = {}
        for iod in args.iods:
            r_iod, caches = {}, {}
            for recipe in args.recipes:
                v = farseat_variant(set_name, iod, recipe, args.tag, args.lib, extra)
                if not all(D.cache_path(v["name"], set_name, s).exists() for s in subs):
                    continue
                c = D.load_cache(v["name"], set_name, subs)
                caches[recipe] = c
                flags = c["flags"].astype(int)
                face = (flags & 1) > 0
                const = S.constant_pred(c["ray_annot"], c["ray_float"])
                sc = S.score_path(c["gaze"].astype(np.float64), (flags & 2) > 0, c["label"].astype(np.float64), c["subject"], const)
                ff = c["face_feed"][face]
                r_iod[recipe] = dict(stills=int(len(face)), face_found_share=float(face.mean()), valid_share=sc["valid_share"],
                                     face_found_per_subject={s: float(face[c["subject"] == s].mean()) for s in subs},
                                     error_valid_subject_mean=sc["valid_frames"].get("subject_mean"),
                                     error_valid_frame_mean=sc["valid_frames"].get("frame_mean"),
                                     error_all_frames_subject_mean=sc["all_frames"].get("subject_mean"),
                                     ci95=sc["valid_frames"].get("ci95_subject_bootstrap"), pitch_gain=sc.get("pitch_gain"),
                                     frames_to_first_face={str(k): int(n) for k, n in zip(*np.unique(ff, return_counts=True))},
                                     iod_px_median=float(np.median(c["iod_px"][face])) if face.any() else None,
                                     no_render_rows=int((c["frame_ok"] == 0).sum()))
            if "f3" in caches and "f8" in caches:
                a, b = caches["f3"], caches["f8"]
                pos = {int(x): k for k, x in enumerate(a["row_index"])}
                ia = np.array([pos[int(x)] for x in b["row_index"]])
                fa, fb = (a["flags"][ia].astype(int) & 1) > 0, (b["flags"].astype(int) & 1) > 0
                both = fa & fb & ((a["flags"][ia].astype(int) & 2) > 0) & ((b["flags"].astype(int) & 2) > 0)
                ea = G.ang_err(a["gaze"][ia][both].astype(np.float64), a["label"][ia][both])
                eb = G.ang_err(b["gaze"][both].astype(np.float64), b["label"][both])
                r_iod["paired_f3_vs_f8"] = dict(rows=int(len(ia)), face_f3=float(fa.mean()), face_f8=float(fb.mean()),
                                                f3_only=int((fa & ~fb).sum()), f8_only=int((fb & ~fa).sum()),
                                                both_valid=int(both.sum()), frame_mean_f3=float(ea.mean()), frame_mean_f8=float(eb.mean()))
            out["sets"][set_name][str(iod)] = r_iod
            print(set_name, iod, {k: (round(v.get("face_found_share", 0), 3), round(v.get("error_valid_subject_mean") or float("nan"), 2))
                                  for k, v in r_iod.items() if k in ("f3", "f8")}, flush=True)
    M1.mkdir(parents=True, exist_ok=True)
    (Path(args.out) if args.out else M1 / (f"farseat_{args.tag}.json" if args.tag else "farseat.json")).write_text(json.dumps(out, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lbw-refit")
    t = sub.add_parser("throughput")
    t.add_argument("--n", type=int, default=200)
    t.add_argument("--subject", default="02")
    t.add_argument("--procs", type=int, nargs="+", default=[1, 8])
    dv = sub.add_parser("devpath")
    dv.add_argument("--set", nargs="+", required=True)
    dv.add_argument("--part", default="validation", choices=["validation", "train_fit", "train_pool"])
    dv.add_argument("--subjects", nargs="*")
    dv.add_argument("--procs", type=int, default=8)
    dv.add_argument("--overwrite", action="store_true")
    dv.add_argument("--tag", default="", help="front-end change: caches shipped_<tag> (results: baseline --tag)")
    dv.add_argument("--lib", default="", help="that build's host library (a copy)")
    b = sub.add_parser("baseline")
    b.add_argument("--set", nargs="+", default=["lbw", "mpiifacegaze", "sjtugaze", "columbia", "ivgaze"])
    b.add_argument("--tag", default="", help="score the shipped_<tag> caches into results/m1/baseline_dev_<tag>.json")
    se = sub.add_parser("sealed")
    se.add_argument("--procs", type=int, default=8)
    se.add_argument("--dry-validation", action="store_true", help="validation subjects only (LBW 10, MPIIFaceGaze p13, MobilePoG)")
    se.add_argument(SEALED_FLAG, dest="i_am_dashpal_impl_sealed_run_1", action="store_true")
    se.add_argument("--resume", action="store_true", help="after a crash (PROTOCOL 9a): keep the written sets, score the rest")
    se.add_argument("--no-references", action="store_true", help="with --resume: skip the old-front-end reference line")
    sb = sub.add_parser("sealed-board-stills")
    sb.add_argument("--out", required=True)
    sb.add_argument("--limit", type=int)
    sb.add_argument("--dry-validation", action="store_true")
    sb.add_argument(SEALED_FLAG, dest="i_am_dashpal_impl_sealed_run_1", action="store_true")
    sw = sub.add_parser("sweep")
    sw.add_argument("--set", nargs="+", default=["lbw", "mpiifacegaze"])
    sw.add_argument("--iods", type=int, nargs="+", default=list(SWEEP_IODS))
    sw.add_argument("--procs", type=int, default=8)
    cs = sub.add_parser("crop-side")
    cs.add_argument("--set", nargs="+", default=["lbw", "mpiifacegaze", "sjtugaze", "columbia", "ivgaze"])
    fs = sub.add_parser("farseat")
    fs.add_argument("--set", nargs="+", default=["lbw", "mpiifacegaze"])
    fs.add_argument("--iods", type=int, nargs="+", default=[45, 60])
    fs.add_argument("--recipes", nargs="+", default=["f3", "f8"])
    fs.add_argument("--procs", type=int, default=8)
    fs.add_argument("--run", action="store_true")
    fs.add_argument("--tag", default="", help="firmware change name: separate caches and results/m1/farseat_<tag>.json")
    fs.add_argument("--lib", default="", help="host library of that build (a copy, so rebuilding the tree does not change it)")
    fs.add_argument("--subjects", default="", help="only these validation subjects (comma list)")
    fs.add_argument("--variant-json", default="", help="devpath variant additions, e.g. the F4 landmark stage")
    fs.add_argument("--out", default="", help="result file (default results/m1/farseat[_<tag>].json)")
    args = ap.parse_args(argv)
    {"farseat": cmd_farseat, "crop-side": cmd_crop_side, "sweep": cmd_sweep, "lbw-refit": cmd_lbw_refit, "throughput": cmd_throughput, "devpath": cmd_devpath, "baseline": cmd_baseline,
     "sealed": cmd_sealed, "sealed-board-stills": cmd_sealed_board_stills}[args.cmd](args)


if __name__ == "__main__":
    main()
