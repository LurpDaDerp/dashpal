"""Command line of the gaze evaluation harness.

  lbw-refit                       PROTOCOL 3.2: K refit on the 18 tune drivers, eye-midpoint labels; writes results/m1/lbw_refit.json
  throughput [--n 200]            device-path frames/s per process on LBW rows; writes results/m1/throughput.json
  devpath --set S --part P        device-path caches for the subjects of part P (validation / train_fit / train_pool) of set S
  baseline                        results/m1/baseline_dev.json: shipped model, device path and float path, validation subjects
  sealed --set S ...              the single baseline sealed scoring; refuses unless --i-am-dashpal-impl-sealed-run-1 is given;
                                  appends the protocol log row (PROTOCOL 9) before computing anything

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


def cmd_devpath(args):
    from tools.gaze_eval import devpath as D
    p = load_protocol()
    for set_name in args.set:
        part = args.part
        if part == "sealed":
            raise SystemExit("devpath never runs sealed subjects; use the `sealed` command")
        subs = args.subjects or p["sets"][set_name]["subjects"][part]
        for sub in subs:
            D.run_subject(set_name, sub, D.SHIPPED, procs=args.procs, overwrite=args.overwrite,
                          log=lambda m: print(m, flush=True))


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
    args = ap.parse_args(argv)
    {"lbw-refit": cmd_lbw_refit, "throughput": cmd_throughput, "devpath": cmd_devpath}[args.cmd](args)


if __name__ == "__main__":
    main()
