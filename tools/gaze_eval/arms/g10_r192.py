"""G1.0 addition: head rotation of the R192 192 px student mesh next to the shipped 256 px mesh, on the same head-truth rows and
the same crops. Host device-path (the firmware's own C for frame, detector decode, ROI, warp, landmark decode and geometry;
the networks in LiteRT).

Rows (non-sealed only): SJTUgaze train_pool subjects (adapter rows, all four cameras, 30 rows per subject and camera, evenly
spaced); Gaze4HRI non-sealed subjects (record rows of the head_pose_left / middle / right tasks, 12 subjects, 25 rows per
task, evenly spaced; truth = record head_R, mocap, zero per subject); BIWI open / tune / train rows (60 per person). Sealed
subjects are refused by the adapter / sources.rows and asserted here.
Per row: protocol-scale similarity onto the device lens (frontend.plan_similarity), I420 colour frame, the SHIPPED detector
(largest detection, score >= 0.5; on a miss, as gate_eval, the tracking ROI of the float-cache landmarks mapped into the
device frame: the faces of SJTUgaze and Gaze4HRI at protocol scale are mostly too small for the full-frame detector here), then
on the same ROI the shipped mesh
(face_landmarks_v2_dp_a16w8, 256 px crop) and R192 (build_models/student/export/R192_float_a16w8.tflite, 192 px crop),
each decoded by the firmware decoder; head from each mesh's landmarks: 'matrix' = mpg_face_geometry + mpg_matrix_head (what the
firmware uses now), 'meshfit' = mpg_mesh_fit with the device lens (rigid points). Statistics as g10_head.stats.
Writes tools/models/gaze/results/rt3/g10_r192.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import g10_head as H

sys.path.insert(0, str(D.WT / "tools/models/student"))
sys.path.insert(0, str(D.WT / "tools/models"))
from tools.models.student import frontend as FE  # noqa: E402
from tools.models.student import sources as SRC  # noqa: E402

OUT = D.WT / "tools/models/gaze/results/rt3/g10_r192.json"
R192 = D.WT / "build_models/student/export/R192_float_a16w8.tflite"
SEED = 20261205


def even(idx, n, seed):
    if len(idx) <= n:
        return idx
    step = len(idx) / n
    off = np.random.default_rng(seed).random() * step
    return idx[np.floor(off + np.arange(n) * step).astype(int).clip(0, len(idx) - 1)]


def read_zip_png(src):
    import cv2
    zp, member = src[len("zip:"):].split("::")
    bgr = cv2.imdecode(np.frombuffer(SRC._zip(zp).read(member), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def sjtu_rows(p):
    from tools.gaze_eval import adapters as A
    subs = sorted(p["sets"]["sjtugaze"]["subjects"]["train_pool"])
    assert not set(subs) & set(p["sets"]["sjtugaze"]["subjects"]["sealed"])
    out = []
    for s in subs:
        d = A.load("sjtugaze", [s])
        for cam in sorted(set(d["camera"].astype(str).tolist())):
            idx = np.flatnonzero((d["camera"].astype(str) == cam) & np.isfinite(d["head_R"]).all((1, 2)))
            for i in even(idx, 30, SEED + len(out)):
                out.append(dict(set="sjtugaze", sub=s, cam=cam, src=str(d["src"][i]), K=d["K"][i], dist=d["dist"][i], w=d["w"][i],
                                h=d["h"][i], lm=d["lm"][i], Rt=d["head_R"][i].astype(np.float64)))
    return out


def g4h_rows(p):
    sealed = set(p["sets"]["gaze4hri"]["subjects"]["sealed"])
    subs = [s for s in sorted(p["sets"]["gaze4hri"]["subjects"]["train_pool"]) if s not in sealed][::3][:12]
    out = []
    for s in subs:
        z = np.load(SRC.DEPLOY_REC / f"gaze4hri__mp122_vid__{s}.npz", allow_pickle=False)
        assert str(z["subject"][0]) not in sealed
        task = z["x_task"].astype(str)
        ok = z["detected"].astype(bool) & np.isfinite(z["head_R"]).all((1, 2))
        for t in ("head_pose_left", "head_pose_middle", "head_pose_right"):
            idx = np.flatnonzero(ok & (task == t))
            for i in even(idx, 25, SEED + len(out)):
                out.append(dict(set="gaze4hri", sub=s, cam=t, src=str(z["src"][i]), K=z["K"][i].astype(np.float64),
                                dist=z["x_dist"][i].astype(np.float64), w=int(z["w"][i]), h=int(z["h"][i]),
                                lm=z["lm"][i].astype(np.float32), Rt=z["head_R"][i].astype(np.float64)))
    return out


def biwi_rows():
    rec, _ = D.R.load_record(H.FLOAT_SETS["biwi"][0], ["lm", "w", "h", "detected", "K", "head_R", "src"], roles=("open", "tune", "train"))
    sub = rec["subject"].astype(str)
    ok = rec["detected"].astype(bool) & np.isfinite(rec["head_R"]).all((1, 2))
    out = []
    for s in np.unique(sub[ok]):
        for i in even(np.flatnonzero(ok & (sub == s)), 60, SEED + len(out)):
            out.append(dict(set="biwi", sub=s, cam="kinect", src=str(rec["src"][i]), K=rec["K"][i].astype(np.float64), dist=np.zeros(5),
                            w=int(rec["w"][i]), h=int(rec["h"][i]), lm=rec["lm"][i].astype(np.float32), Rt=rec["head_R"][i].astype(np.float64)))
    return out


def heads(lm, K_dev):
    Mx, _ = FE.M.face_geometry(lm, G.DEV_W, G.DEV_H)
    lens = G.mpg_lens(np.asarray(K_dev, np.float64))
    ln = FE.M.lens(FE.M.LENS_PINHOLE, G.DEV_W, G.DEV_H, *[float(v) for v in lens[:4]])
    m, rc = FE.M.measure(lm, G.DEV_W, G.DEV_H, Mx, ln, compute_resid=True)
    nan = np.full((3, 3), np.nan)
    Rm = m["head_R"] if (Mx is not None and rc >= 0 and np.isfinite(m["head_R"]).all()) else nan
    Rf = m["R_fit"] if np.isfinite(m["R_fit"]).all() else nan
    return Rm, Rf


def run_rows(rows, det, meshes):
    res = []
    for k, r in enumerate(rows):
        try:
            img = read_zip_png(r["src"]) if r["set"] == "biwi" else SRC.read_image(r["set"], r["src"])
        except Exception as e:  # noqa: BLE001  (a missing frame drops the row for every mesh)
            print("read fail", r["src"], e, flush=True)
            continue
        pl = FE.plan_similarity(r)
        if pl[0] is None:
            continue
        sim, K_dev, K, dist = pl
        frame = FE.device_frame(img, K, dist, sim)
        im = FE.i420_image(frame)
        roi, _ = FE.detect(im, det)
        fallback = roi is None
        if fallback:      # as gate_eval: the tracking ROI of the float-cache landmarks mapped into the device frame
            lmd = G.device_landmarks(r["lm"], r["w"], r["h"], K, dist, sim)
            if not np.isfinite(lmd[:, :2]).all():
                continue
            roi = FE.track_roi(lmd)
        out = dict(set=r["set"], sub=r["sub"], cam=r["cam"], Rt=r["Rt"], fallback=fallback)
        for name, net in meshes.items():
            lm256, logit = net.lm(FE.crop(im, roi, net.px))
            lmn, pres = FE.decode(lm256, logit, roi)
            out[name] = heads(lmn, K_dev) if pres >= FE.MIN_PRESENCE else (np.full((3, 3), np.nan),) * 2
        res.append(out)
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(rows)}", flush=True)
    return res


def summarise(res, set_name):
    rr = [x for x in res if x["set"] == set_name]
    Rt = np.stack([x["Rt"] for x in rr])
    C, conv = S.head_convention(Rt)
    Rt = Rt @ C
    sub = np.array([x["sub"] for x in rr])
    cam = np.array([x["cam"] for x in rr])
    pos = H.camera_positions() if set_name == "sjtugaze" else {}
    blk = dict(convention=conv, rows=len(rr), detector_roi_share=float(np.mean([not x["fallback"] for x in rr])))
    for mesh in ("shipped256", "r192"):
        for j, kind in enumerate(("matrix", "meshfit")):
            Rk = np.stack([x[mesh][j] for x in rr])
            b = dict(all=H.stats(Rk, Rt, sub))
            b["per_camera"] = {f"{u} ({pos.get(u, '')})": H.stats(Rk[cam == u], Rt[cam == u], sub[cam == u]) for u in np.unique(cam)}
            blk[f"{mesh}_{kind}"] = b
    Ra = np.stack([x["shipped256"][0] for x in rr])
    Rb = np.stack([x["r192"][0] for x in rr])
    a = H.rot_angle(Ra, Rb)
    blk["r192_vs_shipped_matrix_angle"] = dict(median=float(np.nanmedian(a)), p95=float(np.nanpercentile(a, 95)))
    return blk


def main():
    p = load_protocol()
    det = FE.Detector(FE.DET_SHIPPED)
    meshes = {"shipped256": FE.Mesh(FE.LMK_SHIPPED), "r192": FE.Mesh(R192)}
    out = dict(what=__doc__.split("\n")[0], doc=__doc__, label="host device-path", r192_graph=str(R192.relative_to(D.WT)), sets={})
    for name, fn in (("sjtugaze", lambda: sjtu_rows(p)), ("biwi", biwi_rows), ("gaze4hri", lambda: g4h_rows(p))):
        rows = fn()
        print(name, len(rows), "rows", flush=True)
        res = run_rows(rows, det, meshes)
        out["sets"][name] = summarise(res, name)
        out["sets"][name]["rows_planned"] = len(rows)
        s = out["sets"][name]
        print(name, json.dumps({k: (s[k]["all"] or {}).get("pitch", {}).get("gain") for k in s if isinstance(s[k], dict) and "all" in s[k]}), flush=True)
        OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
