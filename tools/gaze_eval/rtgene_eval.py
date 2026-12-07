"""Addendum 4B track B, use 1 (evaluation only, no fit): E1 as shipped on the host device path over RT-GENE (Fischer et al.,
ECCV 2018; Zenodo 2529036; CC BY-NC-SA 4.0, NON-COMMERCIAL: build_orch/DATA_REGISTER.md). RT-GENE is an unseen camera (Kinect v2
colour, f 1055 px) with subjects physically 0.5-2.9 m away; it ships only 224 x 224 MTCNN face crops, each in two versions of the
same frame: original/face (eye-tracking glasses visible) and inpainted/face (glasses painted out by a per-subject GAN).

Placement (native pixel scale): each crop is put on the 640 x 480 device canvas at the size the face had on the Kinect sensor:
outer-corner IOD (points 33-263, G.EYE_SPAN_MM = 90 mm) = 1055 * 0.090 / z, z = the subject's distance (label_headpose_detailed.txt
translation, "further" positive, metres), area-averaged down from the crop (devpath.iod_similarity), never up: a row whose native
IOD exceeds its crop IOD keeps the crop IOD ("capped"). The crop's K is set so the device focal length is the Kinect's (1055 px),
not the product's. The face's off-axis position in the 1920 x 1080 frame is not in the record: the crop is rendered on the
principal point, so the camera-frame gaze carries a per-session viewing-direction offset; errors are also given with each
session's median offset removed.

Stages (rows: every --stride-th frame present in both versions with a label; sessions on disk):
  extract                     (any)        the needed PNGs from the tars -> Datasets/RT-GENE/x/
  float  [--procs 8]          (.venv)      float FaceLandmarker on each 224 crop -> build_models/gaze/rtgene/float_<s>_<ver>.npz
  device [--procs 12] [--measure] (.venv-models) pinned F4 E1 twin (sealed_e1.variant), ideal arm -> build_models/gaze/rtgene/dev_<s>_<ver>.npz
  score [--signs SY SP] [--relative]  (.venv)  convention check per session (our head / gaze yaw, pitch against theirs: slope, r);
                                           with --signs, error by distance bin, both versions, face found and eye_ok
                                           -> tools/models/gaze/results/a4/rtgene_use1.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[2]
DS = Path("/home/lurpd/DevelopmentWSL2/Datasets/RT-GENE")
OUTD = WT / "build_models/gaze/rtgene"
RES = WT / "tools/models/gaze/results/a4/rtgene_use1.json"
F_KINECT = 1055.5
VERS = ("original", "inpainted")
STRIDE = 4
DIST_BINS = (0.0, 0.8, 1.2, 1.6, 2.0, 2.4, 9.0)
NUM = re.compile(r"-?\d+\.?\d*(?:e-?\d+)?")


def sessions():
    return sorted(m.group(1) for p in DS.glob("tar/s*_glasses.tar") if (m := re.match(r"(s\d+)_glasses", p.name)))


def _labels(s):
    base = DS / "x" / f"{s}_glasses"
    lab, hp = {}, {}
    for ln in open(base / "label_combined.txt"):
        v = [float(x) for x in NUM.findall(ln)]
        lab[int(v[0])] = v[1:5]                        # head (a, b), gaze (a, b), radians
    for ln in open(base / "label_headpose_detailed.txt"):
        v = [float(x) for x in NUM.findall(ln)]
        hp[int(v[0])] = v[1:7]                         # translation (further, left, up) m, rotation (3)
    return lab, hp


def rows(s, stride=STRIDE):
    lab, hp = _labels(s)
    names = subprocess.run(["tar", "tf", str(DS / "tar" / f"{s}_glasses.tar")], capture_output=True, text=True, check=True).stdout.split()
    have = {v: set() for v in VERS}
    for n in names:
        m = re.match(rf"{s}_glasses/(original|inpainted)/face/face_(\d+)_rgb\.png$", n)
        if m:
            have[m.group(1)].add(int(m.group(2)))
    ids = sorted(i for i in have["original"] & have["inpainted"] if i in lab and i in hp)
    return ids[::stride], lab, hp


def png(s, ver, i):
    return DS / "x" / f"{s}_glasses" / ver / "face" / f"face_{i:06d}_rgb.png"


def extract(stride):
    for s in sessions():
        tar = DS / "tar" / f"{s}_glasses.tar"
        meta = [f"{s}_glasses/label_combined.txt", f"{s}_glasses/label_headpose_detailed.txt", f"{s}_glasses/kinect2_calibration.yaml"]
        subprocess.run(["tar", "xf", str(tar), "-C", str(DS / "x"), "--no-same-owner", *meta], check=True)
        ids, _, _ = rows(s, stride)
        lst = DS / "x" / f"{s}_members.txt"
        lst.write_text("\n".join(f"{s}_glasses/{v}/face/face_{i:06d}_rgb.png" for v in VERS for i in ids) + "\n")
        subprocess.run(["tar", "xf", str(tar), "-C", str(DS / "x"), "--no-same-owner", "-T", str(lst)], check=True)
        print(s, len(ids), "rows extracted", flush=True)


# ------------------------------------------------------------------------------------------------ float landmarks on the crops
_MP = {}


def _finit():
    from tools.gaze_eval import cli
    cli._mp_init()
    _MP.update(cli._MP)


def _fjob(path):
    import cv2
    img = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mp = _MP["mp"]
    r = _MP["lmk"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    if not r.face_landmarks:
        return None
    return (np.array([[q.x, q.y, q.z] for q in r.face_landmarks[0]], np.float32),
            np.asarray(r.facial_transformation_matrixes[0], np.float32))


def floatpass(procs, stride):
    OUTD.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=_finit) as ex:
        for s in sessions():
            ids, lab, hp = rows(s, stride)
            for ver in VERS:
                out = OUTD / f"float_{s}_{ver}.npz"
                if out.exists():
                    continue
                t0 = time.time()
                res = list(ex.map(_fjob, [png(s, ver, i) for i in ids], chunksize=8))
                lm = np.full((len(ids), 478, 3), np.nan, np.float32)
                M = np.full((len(ids), 4, 4), np.nan, np.float32)
                for k, r in enumerate(res):
                    if r is not None:
                        lm[k], M[k] = r
                np.savez_compressed(out, ids=np.array(ids), lm=lm, matrix=M, label=np.array([lab[i] for i in ids], np.float32),
                                    headpose=np.array([hp[i] for i in ids], np.float32))
                print(s, ver, len(ids), "float found %.3f" % np.isfinite(lm[:, 0, 0]).mean(), f"{time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ device path
def device_d(s, ver):
    """devpath-style record dict for one session / version, from the float pass."""
    from tools.gaze_eval import geometry as G
    z = np.load(OUTD / f"float_{s}_{ver}.npz")
    n = len(z["ids"])
    lm = z["lm"]
    iod224 = np.linalg.norm((lm[:, 33, :2] - lm[:, 263, :2]) * 224.0, axis=1)
    dist_m = z["headpose"][:, 0].astype(np.float64)
    native = F_KINECT * G.EYE_SPAN_MM / 1000.0 / dist_m
    target = np.minimum(native, iod224)
    fc = F_KINECT * iod224 / target                   # crop focal so that the device focal (fc * s) is the Kinect's
    K = np.stack([fc, fc, np.full(n, 112.0), np.full(n, 112.0)], 1)
    d = dict(set="rtgene", subject=np.array([s] * n), src=np.array([str(png(s, ver, i)) for i in z["ids"]]), K=K,
             dist=np.zeros((n, 5)), w=np.full(n, 224), h=np.full(n, 224), lm=lm, eye_mm=np.full((n, 3), np.nan), flags={})
    info = dict(ids=z["ids"], native_iod=native, crop_iod=iod224, target=target, dist_m=dist_m, label=z["label"],
                headpose=z["headpose"], float_matrix=z["matrix"])
    return d, info


def device(procs, measure):
    from tools.gaze_eval import a4_curve as AC
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import sealed_e1 as SE
    variant = dict(SE.variant(True), name="rtgene")
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=AC._winit, initargs=(variant,)) as ex:
        for s in sessions():
            for ver in VERS:
                out = OUTD / f"dev_{s}_{ver}.npz"
                if out.exists() and not measure:
                    continue
                d, info = device_d(s, ver)
                ok = np.flatnonzero(np.isfinite(info["target"]))
                if measure:
                    ok = ok[:48]
                t0 = time.time()
                jobs = []
                for i in ok:
                    j, _ = D.plan_rows(d, [i], iod=float(info["target"][i]))
                    j[0]["arm"], j[0]["seed"] = "ideal", (0, 0, int(i))
                    jobs.append(j[0])
                o = D._stack(list(ex.map(AC._wjob, jobs, chunksize=4)))
                o.update({k: v[ok] for k, v in info.items()})
                o["meta"] = np.array(json.dumps(dict(session=s, version=ver, rows=int(len(ok)), lib_sha256=SE.SHA_LIB, pre=SE.PRE,
                                                     arm="ideal", seconds=round(time.time() - t0, 1))))
                face = (o["flags"] & 1).astype(bool)
                print(s, ver, len(ok), "face %.3f" % face.mean(), f"{time.time() - t0:.0f} s", flush=True)
                if measure:
                    return
                np.savez_compressed(out, **o)


# ------------------------------------------------------------------------------------------------ score
def yp_of(g):
    """(n,3) camera-frame vectors (x right, y down) -> yaw (right +), pitch (up +), degrees, whichever way z points."""
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    zs = -1.0 if np.nanmedian(g[:, 2]) < 0 else 1.0
    return np.degrees(np.arctan2(g[:, 0] * zs, g[:, 2] * zs)), np.degrees(np.arcsin(np.clip(-g[:, 1], -1, 1)))


def vec(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    return np.stack([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)], 1)


def ang(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def fit(x, y):
    o = np.isfinite(x) & np.isfinite(y)
    if o.sum() < 20:
        return dict(n=int(o.sum()))
    b, a = np.polyfit(x[o], y[o], 1)
    return dict(n=int(o.sum()), slope=round(float(b), 3), r=round(float(np.corrcoef(x[o], y[o])[0, 1]), 3), sd_x=round(float(np.std(x[o])), 2))


def score():
    out = dict(source="RT-GENE, Zenodo 2529036, CC BY-NC-SA 4.0 (non-commercial; evaluation only)", stride=STRIDE, sessions={})
    pooled = {v: [] for v in VERS}
    for s in sessions():
        S = out["sessions"][s] = {}
        for ver in VERS:
            p = OUTD / f"dev_{s}_{ver}.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            face = (z["flags"] & 1).astype(bool)
            eok = z["eye_ok"].astype(bool).all(1) if "eye_ok" in z.files else np.zeros(len(face), bool)
            lab = np.degrees(z["label"].astype(np.float64))      # head a, b, gaze a, b
            hy, hp = z["head_ypr_deg"][:, 0].astype(np.float64), z["head_ypr_deg"][:, 1].astype(np.float64)
            gy, gp = yp_of(z["gaze"].astype(np.float64))
            gy[~face], gp[~face], hy[~face], hp[~face] = np.nan, np.nan, np.nan, np.nan
            conv = dict(head_a_vs_our_head_yaw=fit(lab[:, 0], hy), head_b_vs_our_head_pitch=fit(lab[:, 1], hp),
                        gaze_a_vs_our_gaze_yaw=fit(lab[:, 2], gy), gaze_b_vs_our_gaze_pitch=fit(lab[:, 3], gp),
                        gaze_a_plus_head_a_vs_our_gaze_yaw=fit(lab[:, 2] + lab[:, 0], gy),
                        gaze_b_plus_head_b_vs_our_gaze_pitch=fit(lab[:, 3] + lab[:, 1], gp))
            S[ver] = dict(rows=int(len(face)), face=round(float(face.mean()), 3),
                          eye_ok=round(float(eok[face].mean()), 3) if face.any() else None,
                          dist_m_p5_p50_p95=[round(float(np.percentile(z["dist_m"], q)), 2) for q in (5, 50, 95)],
                          native_iod_p5_p50_p95=[round(float(np.percentile(z["native_iod"], q)), 1) for q in (5, 50, 95)],
                          capped=round(float((z["target"] < z["native_iod"] - 0.5).mean()), 3), convention=conv,
                          their_gaze_p5_p95_deg=dict(a=[round(float(np.percentile(lab[:, 2], q)), 1) for q in (5, 95)],
                                                     b=[round(float(np.percentile(lab[:, 3], q)), 1) for q in (5, 95)]))
            pooled[ver].append(dict(s=s, gy=gy, gp=gp, lab=lab, face=face, eok=eok, dist=z["dist_m"], iod=z["target"]))
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(out, indent=1) + "\n")
    return out, pooled


def errors(pooled, sy, sp, rel):
    """Error once the convention is settled: ours (yaw, pitch) against theirs mapped by signs sy, sp (rel: their gaze is
    head-relative and their head is added). Raw and per-session-median-offset-removed, by distance bin, both versions."""
    res = {}
    for ver, L in pooled.items():
        R = []
        for x in L:
            ty = sy * (x["lab"][:, 2] + (x["lab"][:, 0] if rel else 0.0))
            tp = sp * (x["lab"][:, 3] + (x["lab"][:, 1] if rel else 0.0))
            ok = x["face"] & np.isfinite(x["gy"])
            oy, op = np.nanmedian((x["gy"] - ty)[ok]), np.nanmedian((x["gp"] - tp)[ok])
            R.append(dict(s=x["s"], ok=ok, raw=ang(vec(x["gy"], x["gp"]), vec(ty, tp)), off=ang(vec(x["gy"] - oy, x["gp"] - op), vec(ty, tp)),
                          yaw_only=np.abs(x["gy"] - oy - ty), dist=x["dist"], iod=x["iod"], offset=(round(float(oy), 2), round(float(op), 2))))
        tab = {}
        for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
            sel = [r for r in R if (r["ok"] & (r["dist"] >= lo) & (r["dist"] < hi)).sum() >= 20]
            if not sel:
                continue
            cell = {k: round(float(np.mean([np.mean(r[k][r["ok"] & (r["dist"] >= lo) & (r["dist"] < hi)]) for r in sel])), 2)
                    for k in ("raw", "off", "yaw_only")}
            cell["sessions"] = [r["s"] for r in sel]
            cell["rows"] = int(sum((r["ok"] & (r["dist"] >= lo) & (r["dist"] < hi)).sum() for r in sel))
            cell["iod_median"] = round(float(np.median(np.concatenate([r["iod"][(r["dist"] >= lo) & (r["dist"] < hi)] for r in sel]))), 1)
            tab[f"{lo:.1f}-{hi:.1f} m"] = cell
        res[ver] = dict(by_distance=tab, per_session={r["s"]: dict(raw=round(float(np.mean(r["raw"][r["ok"]])), 2),
                                                                     off=round(float(np.mean(r["off"][r["ok"]])), 2),
                                                                     yaw_only=round(float(np.mean(r["yaw_only"][r["ok"]])), 2),
                                                                     offset_deg=r["offset"], n=int(r["ok"].sum())) for r in R})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("extract", "float", "device", "score"))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--signs", type=int, nargs=2, help="score: settled yaw / pitch signs (+1 / -1) of their gaze into ours")
    ap.add_argument("--relative", action="store_true", help="score: their gaze is head-relative (add their head)")
    a = ap.parse_args(argv)
    if a.stage == "extract":
        extract(a.stride)
    elif a.stage == "float":
        floatpass(a.procs, a.stride)
    elif a.stage == "device":
        device(a.procs, a.measure)
    else:
        out, pooled = score()
        if a.signs:
            out["errors"] = dict(signs=a.signs, relative=a.relative, **errors(pooled, a.signs[0], a.signs[1], a.relative))
            RES.write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1)[:9000])


if __name__ == "__main__":
    sys.exit(main())
