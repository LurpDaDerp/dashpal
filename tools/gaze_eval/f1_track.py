"""F1 (tracker-only front end) host gates that the still caches cannot give. Label: host device-path.

occlusion: a hand passing over the face. Per still (validation subjects, protocol render as devpath.plan_rows), frames at
100 ms: CLEAN clean frames, then a skin-coloured hand (an ellipse 1.3 x the face box wide and 2.5 x as tall, with pixel noise)
sweeping across the face from left to right over HAND frames, then POST clean frames. Reported per front end (host library):
the share of sequences whose face (FF_FACE) and valid gaze (FF_GAZE) are back within 1 s (10 frames) of the first clean frame
after the hand, the recovery frame counts, gaze error on the last clean frame, false-face frames while the face is fully
covered, and the tracker's re-detect causes (dpvh_track_stats, tracker-only builds only).

Usage: python -m tools.gaze_eval.f1_track occlusion --lib NAME=path [--lib NAME=path ...] [--per-subject 30] [--procs 8]
Writes tools/models/gaze/results/m1/f1_occlusion.json.

gate: the shipped gaze model on the pool_k rows (non-sealed train-pool subjects, devcache subsample) through front ends given
as cache names (pool_k = C; pool_k_f1 = tracker-only; pool_k_hhyb = H_hyb): face-found share, valid share, track drop, and the
device-path subject-mean absolute error on each front end's own valid rows and on the rows valid under all of them (common);
SJTUgaze also per camera. Gate (ADDENDUM_3 F1): F1 own and common error at most 0.2 deg above C, face share not below C.
Usage: python -m tools.gaze_eval.f1_track gate [--caches pool_k pool_k_f1 pool_k_hhyb] [--sets lbw mpiifacegaze sjtugaze]
Writes tools/models/gaze/results/m1/f1_gate.json.

fitroi: the detector-equivalent tracking ROI (mpgraph.h roi_mode 1). Train-fit subjects of LBW and MPIIFaceGaze (never
validation or sealed), rows of the pool_k subsample, through the device path with the detector's ROI on every frame
(association off): per still, the final frame's detection ROI against the box of its 478 landmarks; deq = medians of
width / box width / 1.5, height / box height / 1.5, centre offset / box width, / box height.
Usage: python -m tools.gaze_eval.f1_track fitroi --lib <host lib> [--per-subject 40]. Writes results/m1/f1_roi_fit.json.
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


def _gate_set(set_name, caches):
    from tools.gaze_eval import score as S
    p = load_protocol()
    subs = [x for x in p["sets"][set_name]["subjects"]["train_pool"] if all(DP.cache_path(c, set_name, x).exists() for c in caches)]
    if not subs:
        return None
    c = {k: DP.load_cache(k, set_name, subs) for k in caches}
    ref = c[caches[0]]
    for k in caches[1:]:
        assert np.array_equal(ref["row_index"], c[k]["row_index"]) and np.array_equal(ref["subject"], c[k]["subject"]), k
    lab, sub, cam = ref["label"].astype(np.float64), ref["subject"], ref["camera"]
    g, v = {}, {}
    for k in caches:
        gk, vk = S.paths_from_cache(c[k], None, ray_policy="device")["device"]
        g[k], v[k] = np.asarray(gk, np.float64), np.asarray(vk, bool) & np.isfinite(lab).all(1)
    common = np.logical_and.reduce([v[k] for k in caches])

    def err(k, m):
        if not m.any():
            return None
        b = S.error_block(G.ang_err(g[k][m], lab[m]), sub[m])
        return dict(subject_mean=b["subject_mean"], frame_mean=b["frame_mean"], frames=int(m.sum()))
    out = dict(subjects=subs, rows=int(len(lab)), common_rows=int(common.sum()), fronts={})
    for k in caches:
        fl = c[k]["flags"].astype(int)
        found = c[k]["face_feed"].astype(int) > 0
        out["fronts"][k] = dict(face_share=float(((fl & 1) > 0).mean()), valid_share=float(v[k].mean()),
                                track_drop_share=float((found & ((fl & 1) == 0)).mean()), error_own=err(k, v[k]),
                                error_common=err(k, common))
        if set_name == "sjtugaze":
            out["fronts"][k]["per_camera"] = {str(cc): dict(face_share=float(((fl[cam == cc] & 1) > 0).mean()),
                                                            error_common=err(k, common & (cam == cc)),
                                                            error_own=err(k, v[k] & (cam == cc)))
                                              for cc in sorted(set(cam.tolist()))}
    if len(caches) > 1:
        a, b = caches[0], caches[1]
        diff = np.zeros(len(lab), bool)
        for key in ("gaze",):
            ga, gb = c[a][key], c[b][key]
            diff |= ~np.all((ga == gb) | (np.isnan(ga) & np.isnan(gb)), 1)
        out[f"rows_differing_{b}_vs_{a}"] = int(diff.sum())
    return out


def _init_hyb(variant):
    DP._init(variant)
    DP._W["s"].lib.dpvh_track_assoc.argtypes = [C.c_float]
    DP._W["s"].lib.dpvh_track_assoc(0.0)


def _still_det(job):
    r = DP._still(job)
    o = np.zeros(5, np.float32)
    have = DP._W["s"].lib.dpvh_track_last_det(o.ctypes.data_as(C.POINTER(C.c_float)))
    return dict(lm=r.get("lm"), det=o if have else None, face=int(r.get("flags", 0)) & 1)


def cmd_fitroi(a):
    from tools.gaze_eval.arms import devcache as DC
    p = load_protocol()
    jobs = []
    for set_name in ("lbw", "mpiifacegaze"):
        val = set(p["sets"][set_name]["subjects"]["validation"]) | set(p["sets"][set_name]["subjects"]["sealed"])
        for sub in p["sets"][set_name]["subjects"]["train_fit"]:
            assert sub not in val
            d = A.load(set_name, [sub])
            keep = DC.pick(len(d["subject"]), set_name, sub)
            sel = keep[np.linspace(0, len(keep) - 1, min(a.per_subject, len(keep))).round().astype(int)]
            js, _ = DP.plan_rows(d, sel)
            jobs += js
    v = dict(DP.SHIPPED, name="fitroi", lib=a.lib)
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn"), initializer=_init_hyb, initargs=(v,)) as ex:
        res = list(ex.map(_still_det, jobs, chunksize=4))
    rows = []
    for r in res:
        if not r.get("face") or r["det"] is None or r["lm"] is None or not np.isfinite(r["lm"]).all():
            continue
        px = r["lm"][:, :2].astype(np.float64) * [G.DEV_W, G.DEV_H]
        x0, y0 = px.min(0)
        x1, y1 = px.max(0)
        bw, bh = x1 - x0, y1 - y0
        cx, cy, w, h, _ = r["det"].astype(np.float64)
        rows.append((w / 1.5 / bw, h / 1.5 / bh, (cx - 0.5 * (x0 + x1)) / bw, (cy - 0.5 * (y0 + y1)) / bh))
    R = np.array(rows)
    deq = np.median(R, 0)
    out = dict(what="detector-equivalent tracking ROI fit (tools/gaze_eval/f1_track.py fitroi)", label="host device-path",
               subjects="LBW and MPIIFaceGaze train_fit", stills=len(jobs), pairs=len(R), deq=deq.tolist(),
               p10=np.percentile(R, 10, 0).tolist(), p90=np.percentile(R, 90, 0).tolist(), lib=a.lib)
    print(json.dumps(out), flush=True)
    (M1 / "f1_roi_fit.json").write_text(json.dumps(out, indent=1) + "\n")


def cmd_gate(a):
    out = dict(what="F1 host gate (tools/gaze_eval/f1_track.py gate)", label="host device-path", caches=a.caches, sets={})
    for set_name in a.sets:
        r = _gate_set(set_name, a.caches)
        if r is None:
            continue
        out["sets"][set_name] = r
        line = {k: (round(f["face_share"], 4), round((f["error_own"] or {}).get("subject_mean", np.nan), 3),
                    round((f["error_common"] or {}).get("subject_mean", np.nan), 3)) for k, f in r["fronts"].items()}
        print(set_name, len(r["subjects"]), "subjects", r["rows"], "rows", json.dumps(line), flush=True)
    (M1 / a.out).write_text(json.dumps(out, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("occlusion")
    o.add_argument("--lib", action="append", required=True)
    o.add_argument("--per-subject", type=int, default=30)
    o.add_argument("--procs", type=int, default=8)
    gt = sub.add_parser("gate")
    gt.add_argument("--caches", nargs="+", default=["pool_k", "pool_k_f1", "pool_k_hhyb"])
    gt.add_argument("--sets", nargs="+", default=["lbw", "mpiifacegaze", "sjtugaze"])
    gt.add_argument("--out", default="f1_gate.json")
    fr = sub.add_parser("fitroi")
    fr.add_argument("--lib", required=True)
    fr.add_argument("--per-subject", type=int, default=40)
    fr.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    {"occlusion": cmd_occlusion, "gate": cmd_gate, "fitroi": cmd_fitroi}[a.cmd](a)


if __name__ == "__main__":
    main()
