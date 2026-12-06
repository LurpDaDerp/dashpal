"""F1 (tracker-only front end) host gates that the still caches cannot give. Label: host device-path.

occlusion: a hand passing over the face. Per still (validation subjects, protocol render as devpath.plan_rows), frames at
100 ms: CLEAN clean frames, then a skin-coloured hand (an ellipse 1.3 x the face box wide and 2.5 x as tall, with pixel noise)
sweeping across the face from left to right over HAND frames, then POST clean frames. Reported per front end (host library):
the share of sequences whose face (FF_FACE) and valid gaze (FF_GAZE) are back within 1 s (10 frames) of the first clean frame
after the hand, the recovery frame counts, gaze error on the last clean frame, false-face frames while the face is fully
covered, and the tracker's re-detect causes (dpvh_track_stats, tracker-only builds only).

Usage: python -m tools.gaze_eval.f1_track occlusion --lib NAME=path [--lib NAME=path ...] [--per-subject 30] [--procs 8]
Writes tools/models/gaze/results/m1/f1_occlusion.json.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import devpath as DP
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval.cli import M1

CLEAN, POST, DT_MS = 10, 20, 100.0
HANDS = {"fast": 4, "slow": 10}          # frames the hand takes to cross (0.4 s, 1.0 s)
SETS = ("lbw", "mpiifacegaze")


def _hand_frames(frame, box, n, rng):
    """n frames of a hand ellipse moving across box (x0, y0, x1, y1 px) left to right; returns the frames and, per frame,
    whether the hand covers the whole face box."""
    x0, y0, x1, y1 = box
    fw, fh = x1 - x0, y1 - y0
    hw, hh = 1.3 * fw, 2.5 * fh
    cy = 0.5 * (y0 + y1) + 0.4 * fh
    yy, xx = np.mgrid[0:G.DEV_H, 0:G.DEV_W]
    out, full = [], []
    for k in range(n):
        cx = x0 - 0.5 * hw + (fw + hw) * (k + 0.5) / n
        m = ((xx - cx) / (0.5 * hw)) ** 2 + ((yy - cy) / (0.5 * hh)) ** 2 <= 1.0
        f = frame.copy()
        skin = np.array([196, 148, 120], np.float32) + rng.normal(0, 8, (int(m.sum()), 3))
        f[m] = np.clip(skin, 0, 255).astype(np.uint8)
        out.append(f)
        full.append(bool(cx - 0.5 * hw <= x0 and cx + 0.5 * hw >= x1))
    return out, full


def _seq(job):
    s, WL, L = DP._W["s"], DP._W["WL"], DP._W["L"]
    if job.get("skip") or job.get("lm_dev") is None:
        return None
    img = A.read_src(job["set"], job["src"])
    frame = G.render(img, job["K"], job["dist"], G.Similarity(*job["sim"]))
    pts = np.asarray(job["lm_dev"])[:, :2] * [G.DEV_W, G.DEV_H]
    box = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    rng = np.random.default_rng(job["seed"])
    hand, full = _hand_frames(frame, box, job["hand_n"], rng)
    seq = [frame] * CLEAN + hand + [frame] * POST
    s.send(L.Control(L.OP_RESET_TRACKER))
    s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
    s.send(L.Control(L.OP_SET_LENS, lens=tuple(float(x) for x in job["lens"])))
    s.poll()
    s.take()
    s.lib.dpvh_orient_flags(0, 0)
    s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)
    st0 = np.zeros(8, np.uint32)
    have_stats = hasattr(s.lib, "dpvh_track_stats")
    if have_stats:
        s.lib.dpvh_track_stats(st0.ctypes.data_as(C.POINTER(C.c_uint32)), 8)
    flags, gaze, det = [], [], []
    for f in seq:
        s.frame(WL.i420_from_rgb(f), G.DEV_W, G.DEV_H, DP._W["fid"], 1)
        DP._W["fid"] += 1
        fr = [m for t, _, m in s.take() if t == L.T_FRAME]
        s.advance(DT_MS)
        s.poll()
        if fr:
            flags.append(int(fr[-1].flags))
            gaze.append(np.asarray(fr[-1].gaze, np.float64))
        else:
            flags.append(0)
            gaze.append(np.full(3, np.nan))
        det.append(bool(flags[-1] & L.FF_DET_RAN))
    st1 = np.zeros(8, np.uint32)
    if have_stats:
        s.lib.dpvh_track_stats(st1.ctypes.data_as(C.POINTER(C.c_uint32)), 8)
    return dict(flags=flags, gaze=np.array(gaze), det=det, full=full, stats=(st1 - st0).tolist(), label=job["label"],
                subject=job["subject"])


def _jobs(per_subject, hand_n):
    p = load_protocol()
    jobs = []
    for set_name in SETS:
        for sub in p["sets"][set_name]["subjects"]["validation"]:
            d = A.load(set_name, [sub])
            n0 = len(d["subject"])
            rows = np.unique(np.linspace(0, n0 - 1, per_subject).round().astype(int))
            js, _ = DP.plan_rows(d, rows)
            for j, i in zip(js, rows):
                j.update(hand_n=hand_n, seed=int(i), label=np.asarray(d["label"][i], np.float64), subject=f"{set_name}/{sub}")
                jobs.append(j)
    return jobs


def _summary(res):
    res = [r for r in res if r is not None]
    n_h = len(res[0]["full"])
    t0 = CLEAN + n_h
    rec_face, rec_gaze, err_last, false_face, det_post, face_before = [], [], [], 0, [], 0
    stats = np.zeros(8, np.int64)
    for r in res:
        fl = np.array(r["flags"])
        face, gv = (fl & 1) > 0, (fl & 2) > 0
        face_before += int(face[CLEAN - 1])
        post_f, post_g = np.nonzero(face[t0:])[0], np.nonzero(gv[t0:])[0]
        rec_face.append(int(post_f[0]) + 1 if len(post_f) else 99)
        rec_gaze.append(int(post_g[0]) + 1 if len(post_g) else 99)
        false_face += int(sum(face[CLEAN + k] for k in range(n_h) if r["full"][k]))
        det_post.append(int(np.sum(r["det"][t0:])))
        if gv[-1]:
            err_last.append(float(G.ang_err(r["gaze"][-1][None], r["label"][None])[0]))
        stats += np.array(r["stats"], np.int64)
    rf, rg = np.array(rec_face), np.array(rec_gaze)
    full_frames = sum(int(np.sum(r["full"])) for r in res)
    return dict(sequences=len(res), face_before_hand=face_before, recovered_face_1s=float((rf <= 10).mean()),
                recovered_gaze_1s=float((rg <= 10).mean()), recovery_gaze_frames_p50=float(np.median(rg)),
                recovery_gaze_frames_max=int(rg.max()), never_recovered=int((rg == 99).sum()),
                false_face_frames_fully_covered=false_face, fully_covered_frames=full_frames,
                detector_runs_in_post_mean=float(np.mean(det_post)), last_frame_error_mean_deg=float(np.mean(err_last)) if err_last else None,
                track_stats=dict(zip(["periodic", "conf", "size", "pos", "drift", "lost", "track_frames", "det_runs"], stats.tolist())))


def cmd_occlusion(a):
    out = dict(what=__doc__.split("\n")[0], label="host device-path", clean=CLEAN, post=POST, dt_ms=DT_MS, hands=HANDS,
               per_subject=a.per_subject, libs={}, results={})
    for spec in a.lib:
        name, path = spec.split("=", 1)
        out["libs"][name] = path
        v = dict(DP.SHIPPED, name=name, lib=path)
        for hname, hn in HANDS.items():
            jobs = _jobs(a.per_subject, hn)
            with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn"), initializer=DP._init, initargs=(v,)) as ex:
                res = list(ex.map(_seq, jobs, chunksize=4))
            out["results"].setdefault(name, {})[hname] = _summary(res)
            print(name, hname, json.dumps(out["results"][name][hname]), flush=True)
    (M1 / "f1_occlusion.json").write_text(json.dumps(out, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("occlusion")
    o.add_argument("--lib", action="append", required=True)
    o.add_argument("--per-subject", type=int, default=30)
    o.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    {"occlusion": cmd_occlusion}[a.cmd](a)


if __name__ == "__main__":
    main()
