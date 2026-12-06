"""Run-through 3, Track S step 1: where the device's weak vertical iris response comes from. Per-eye iris and lid response per degree
of eye-in-head rotation, against the eye corners (rt3_synth.eye_response: within subject-eye OLS, set-equal weights, regressors
u(yaw), u(pitch)+, u(pitch)-, u = degrees(sin)), eye-in-head = label in the head frame of each landmark source's own rigid fit
(relief 0.9). Non-sealed subjects only (rt3_feats rows).

Landmark sources:
  a_float_src   float FaceLandmarker on the dataset image (gdref records: Columbia at quarter resolution 1296 px, MPIIFaceGaze 1280 x
                720, LBW frames, SJTUgaze 224 px crops), host float; (i) rt3_feats float rows (<= 400 per subject) and (ii) the same
                landmarks of the device rows mapped into the device frame (rt3_feats 'pair' block)
  b_float_dev   float FaceLandmarker run on the protocol render itself (geometry.render, 640 x 480 at the device face size; RGB),
                device rows of Columbia and MPIIFaceGaze (at most PER_SUB per subject), host float at device scale; head fit on
                these landmarks with the device lens
  c_mesh        shipped 256 mesh, host device-path (rt3_feats device rows)
  d_eyenet      E64m a16w8 (rt3_eyenet), host device-path; also restricted to eye-net-unseen subjects
Geometric reference: iris centre 10.5 mm from the eye's rotation centre (gaze-deploy synth_views R_RATIO note), eye width
(outer-inner corner) 30 mm -> 0.0061 eye widths per degree (design reference, estimate).
Writes tools/models/gaze/results/rt3/s_irisresp.json (and build_models/gaze/rt3/s_float_dev.npz, the b landmarks).

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_irisresp [--procs 12]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import rt3_eyenet as EN
from tools.gaze_eval.arms import rt3_feats as F
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_synth as R

OUT = D.WT / "tools/models/gaze/results/rt3/s_irisresp.json"
BDEV = D.WT / "build_models/gaze/rt3/s_float_dev.npz"
TASK = D.WT / "models/face_landmarker.task"
PER_SUB = 300
GEOM = 10.5 / 30.0 * np.pi / 180
B_SETS = ("columbia", "mpiifacegaze")
NAMES = ("iris_plane_x|yaw", "iris_plane_y|pitch_up", "iris_plane_y|pitch_down", "upper_lid_mean|pitch_up", "upper_lid_mean|pitch_down",
         "lower_lid_mean|pitch_up", "lower_lid_mean|pitch_down")


def work(job):
    s, sub = job
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(TASK)), running_mode=vision.RunningMode.IMAGE, num_faces=1))
    c = np.load(DC.path(s, sub), allow_pickle=False)
    idx = EN.valid_rows(c)
    if len(idx) > PER_SUB:
        idx = idx[np.linspace(0, len(idx) - 1, PER_SUB).astype(int)]
    a = A.load(s, [sub])
    pos = {int(r): j for j, r in enumerate(a["row_index"])}
    out = np.full((len(idx), 478, 3), np.nan)
    for k, ii in enumerate(idx):
        j = pos.get(int(c["row_index"][ii]))
        if j is None:
            continue
        img = A.read_src(a["set"], str(a["src"][j]))
        fr = G.render(img, np.asarray(a["K"][j], np.float64), np.asarray(a["dist"][j], np.float64), G.Similarity(*c["sim"][ii]))
        res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr[..., :3].astype(np.uint8))))
        if res.face_landmarks:
            out[k] = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]])[:478]
    print("float_dev", s, sub, len(idx), int(np.isfinite(out).all((1, 2)).sum()), flush=True)
    return dict(s=s, sub=str(sub), lm=out, row_index=c["row_index"][idx].astype(np.int64), K=c["lens"][idx][:, :4].astype(np.float64),
                label=c["label"][idx].astype(np.float64))


def float_dev(procs):
    p = load_protocol()
    jobs = [(s, str(sub)) for s, sub, _ in DC.plan(p) if s in B_SETS]
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(work, jobs))
    lm = np.concatenate([r["lm"] for r in res])
    d = dict(lm=lm, row_index=np.concatenate([r["row_index"] for r in res]), K=np.concatenate([r["K"] for r in res]),
             label=np.concatenate([r["label"] for r in res]), set=np.concatenate([np.full(len(r["lm"]), r["s"]) for r in res]),
             subject=np.concatenate([np.full(len(r["lm"]), r["sub"]) for r in res]))
    np.savez(BDEV, **d)
    return d


def feats_of(lm, K, label):
    """Head fit (relief 0.9, device lens) + rt3_feats features on 640 x 480 landmarks -> raw, eng, target e."""
    n = len(lm)
    ok = np.isfinite(lm).all((1, 2))
    W, H = np.full(n, 640.0), np.full(n, 480.0)
    ray = np.full((n, 3), np.nan)
    ray[ok] = R.ray_of(lm[ok], K[ok])
    Rf = np.full((n, 3, 3), np.nan)
    Rf[ok] = F.fits(lm[ok], W[ok], H[ok], K[ok] - np.array([0, 0, 0.5, 0.5]), ray[ok])
    g = ok & np.isfinite(Rf).all((1, 2))
    raw = np.full((n, 2, 58), np.nan)
    eng = np.full((n, 2, 15), np.nan)
    e = np.full((n, 3), np.nan)
    en, rw, _, geo = F.features(lm[g], W[g], H[g], K[g], ray[g], Rf[g])
    raw[g], eng[g] = rw, en
    e[g] = R.eye_target(geo["Hr"], ray[g], label[g])
    return raw, eng, e


def resp(raw, eng, e, sets, subs, rows=None):
    Am, _, n = R.eye_response(raw.astype(np.float64), eng.astype(np.float64), e, sets, subs, rows=rows)
    k = R.key_slopes(Am)
    out = {"rows": n}
    for name in NAMES:
        out[name] = k[name]
        if name.startswith("iris"):
            out[name + "|frac_geom"] = round(abs(k[name]) / GEOM, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    R.set_points("single")
    p = load_protocol()
    blk = G1.load("mesh")
    en = np.load(G1.EYENET, allow_pickle=False)
    dv, pr, fl = blk["device"], blk["pair"], blk["float"]
    unseen = np.zeros(len(dv["label"]), bool)
    for s in G1.DEVSETS:
        unseen |= (dv["set"] == s) & np.isin(dv["subject"].astype(str), p["sets"][s]["subjects"]["validation"])
    e_dev = R.eye_target(dv["Hr_fit"], dv["ray_used"], dv["label"])
    e_pair = R.eye_target(pr["Hr_fit"], pr["ray_used"], dv["label"])
    e_fl = R.eye_target(fl["Hr_fit"], fl["ray_used"], fl["label"])
    b = dict(np.load(BDEV, allow_pickle=False)) if a.reuse and BDEV.exists() else float_dev(a.procs)
    braw, beng, be = feats_of(b["lm"], b["K"], b["label"])
    res = dict(what="Track S step 1: iris / lid response per degree of eye-in-head rotation by landmark source (rt3_irisresp.py)",
               doc=__doc__, geometric_eye_widths_per_deg=round(GEOM, 5), sets={})
    for s in G1.DEVSETS:
        md, mf = dv["set"] == s, fl["set"] == s
        r = {"a_float_src_float_rows (host float)": resp(fl["raw_fit"], fl["eng_fit"], e_fl, fl["set"], fl["subject"], rows=mf),
             "a_float_src_device_rows (host float, mapped)": resp(pr["raw_fit"], pr["eng_fit"], e_pair, dv["set"], dv["subject"], rows=md),
             "c_mesh (host device-path)": resp(dv["raw_fit"], dv["eng_fit"], e_dev, dv["set"], dv["subject"], rows=md),
             "d_eyenet (host device-path)": resp(en["device__raw_fit"], en["device__eng_fit"], e_dev, dv["set"], dv["subject"], rows=md),
             "d_eyenet_unseen_subjects (host device-path)": resp(en["device__raw_fit"], en["device__eng_fit"], e_dev, dv["set"], dv["subject"],
                                                                 rows=md & unseen),
             "a_float_src_device_rows_unseen (host float, mapped)": resp(pr["raw_fit"], pr["eng_fit"], e_pair, dv["set"], dv["subject"],
                                                                         rows=md & unseen)}
        if s in B_SETS:
            r["b_float_at_device_scale (host float)"] = resp(braw, beng, be, b["set"], b["subject"], rows=b["set"] == s)
            # the a-landmarks of exactly the b rows
            key = {(x, int(y)): i for i, (x, y) in enumerate(zip(dv["subject"].astype(str), dv["row_index"]))}
            j = np.array([key.get((x, int(y)), -1) for x, y in zip(b["subject"].astype(str), b["row_index"])])
            sel = np.zeros(len(dv["label"]), bool)
            sel[j[(j >= 0) & (b["set"] == s)]] = True
            r["a_float_src_same_rows_as_b (host float, mapped)"] = resp(pr["raw_fit"], pr["eng_fit"], e_pair, dv["set"], dv["subject"], rows=sel)
            r["c_mesh_same_rows_as_b (host device-path)"] = resp(dv["raw_fit"], dv["eng_fit"], e_dev, dv["set"], dv["subject"], rows=sel)
        res["sets"][s] = r
    for s in ("mobilepog", "gaze4hri", "rgbdgaze"):
        res["sets"][s] = {"a_float_src_float_rows (host float)": resp(fl["raw_fit"], fl["eng_fit"], e_fl, fl["set"], fl["subject"],
                                                                      rows=fl["set"] == s)}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    for s, r in res["sets"].items():
        for k, v in r.items():
            print(s, k, v["rows"], {n: v[n] for n in ("iris_plane_x|yaw|frac_geom", "iris_plane_y|pitch_up|frac_geom",
                                                      "iris_plane_y|pitch_down|frac_geom", "upper_lid_mean|pitch_up",
                                                      "upper_lid_mean|pitch_down")})


if __name__ == "__main__":
    main()
