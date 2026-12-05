#!/usr/bin/env python3
"""Host end-to-end run of the WE2 pipeline on a recorded face sequence, against two references (track T10).

  .venv/bin/python -B tools/we2/e2e_host.py [--frames 120] [--seq Subject21_1_data] [--out tools/we2/results/e2e_host.json]

Input: consecutive frames of one LBW sequence (read-only, /home/lurpd/DevelopmentWSL2/Datasets/lbw/train/<seq>/face_ims,
800 x 800 face-centred crops of a driving-simulator recording; LBW subjects 21-28 were held out of track T1's calibration).
Each frame is resized to 480 x 480 and padded to the WE2's 640 x 480 with replicated edges (a stand-in for a dashcam frame,
not a real mount view), converted to planar I420 (BT.601 full range) as the WE2 datapath writes it.

Three pipelines on the same frames:
  WE2   the host build of the whole WE2 app core (build_we2app/libdpv_host.so: dpv_core, dpv_pipe, mpgraph, the gaze stage)
        with a fake camera; the networks are the shipped integer models run by LiteRT (T1's a16w8 detector and landmark
        model, pre-Vela files; T2's int16 gaze graphs A and B). FRAME messages leave the transmit queue and are decoded with
        dms/dp_link.py. Detector every frame, gaze every frame (rate forced; host time is not WE2 time), default lens.
  REFQ  a Python reference of the same pipeline: the numpy MediaPipe port of note F (tests/mpgraph_ref.py) on the decoded
        RGB frame with the same integer models (inputs = pixel - 128 as the WE2 writes them, int16 outputs dequantised),
        detector every frame with the tracking ROI on a miss, cside.py + LiteRT for the gaze, and gaze-deploy's float
        DriverMonitor.inputs() (READ-ONLY subprocess, tools/mpgraph/gd_inputs.py) for head_R and the lids on these landmarks.
  FLOAT gaze-deploy's float pipeline: the same numpy MediaPipe port with MediaPipe's float models, then gaze-deploy's
        inputs() (float gaze model control_s0, head_R, lids) on those landmarks.
All three use the WE2's default lens estimate (pinhole, 62 degrees diagonal).

Reported per frame and summarised: gaze angle differences, head rotation differences, lid (EAR) differences, landmark pixel
differences (eye and iris points) between WE2 and REFQ, and the gaze deviation statistics of each pipeline (deviation from
the sequence median in yaw and pitch: spread, 5th/95th percentiles, and the gain of WE2 and REFQ deviations against FLOAT
per direction). Nothing here is a gate: the numbers describe how far the quantised device pipeline moves from the float one
on these frames. Absolute gaze error is not computed (no ground truth is used).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "models" / "gaze"))
sys.path.insert(0, str(ROOT / "tools" / "we2"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import cside  # noqa: E402,F401
import frontend_ref as FR  # noqa: E402
import gaze_ref as G  # noqa: E402
from dms import dp_link as L  # noqa: E402
from frontend_ref import IntNets  # noqa: E402,F401
from tests import mpgraph_lib as M  # noqa: E402
from tests import mpgraph_ref as R  # noqa: E402
from tests.we2app_lib import GZ_RATE_EVERY, NET_DET, NET_LMK, T_F32, T_I8, T_I16, Sim  # noqa: E402

LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")
GAZE_DEPLOY = G.GAZE_DEPLOY
GD_PY = G.GD_PY
MODELS = ROOT / "firmware" / "we2" / "models"
WORK = ROOT / "build_we2app" / "e2e"
W, H = 640, 480
EYE_IRIS = list(range(468, 478)) + [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                                    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]


def frames_of_sequence(seq: str, n: int, start: int):
    d = LBW / seq / "face_ims"
    files = sorted(d.glob("*_face.png"))[start:start + n]
    out = []
    for p in files:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(cv2.resize(bgr, (H, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        pad = (W - H) // 2
        out.append((p.name, cv2.copyMakeBorder(rgb, 0, 0, pad, W - H - pad, cv2.BORDER_REPLICATE)))
    return out


def i420(rgb):
    y, u, v = R.rgb_to_i420_full(rgb)
    return np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)])


def decoded_rgb(buf):
    y = buf[:W * H].reshape(H, W)
    u = buf[W * H:W * H + W * H // 4].reshape(H // 2, W // 2)
    v = buf[W * H + W * H // 4:].reshape(H // 2, W // 2)
    return np.clip(np.round(R.yuv420_to_rgb_image(y, u, v)), 0, 255).astype(np.uint8)


interp = FR.interp


# ------------------------------------------------------------------------------------------------ WE2 host build
def we2_run(frames, lens, yuv_fast=1, acq=1, dt_ms=1000.0 / 15, orient_search_ms=None):
    """frames: (name, RGB 640 x 480) pairs; acq = 0 runs track T10's front end (full-frame detector only); dt_ms: the
    clock step after each frame (one value, or one per frame); orient_search_ms: orient_search_s for this run (tests)."""
    s = Sim()
    tmap = {np.int8: T_I8, np.float32: T_F32, np.int16: T_I16}

    def wire(path, net_id):
        it = interp(path)

        def desc(d):
            sc, zp = d["quantization"]
            return dict(array=np.zeros(d["shape"], d["dtype"]), type=tmap[d["dtype"]], scale=sc, zp=zp, name=d["name"])
        ins = [desc(d) for d in it.get_input_details()]
        outs = [desc(d) for d in it.get_output_details()]

        def run():
            for i, d in zip(ins, it.get_input_details()):
                it.set_tensor(d["index"], i["array"])
            it.invoke()
            for o, d in zip(outs, it.get_output_details()):
                o["array"][...] = it.get_tensor(d["index"])
            return 0
        s.set_net(net_id, ins, outs, run)
    wire(MODELS / "face_detector_dp_a16w8.tflite", NET_DET)
    wire(MODELS / "face_landmarks_v2_dp_a16w8.tflite", NET_LMK)
    wire(MODELS / "gaze_A_head.tflite", 2)
    wire(MODELS / "gaze_B_eye.tflite", 3)
    assert s.check_nets() == 0 and s.gaze_init() == 1
    s.lib.dpvh_acq_enable(acq)
    if orient_search_ms is not None:          # tests: move the orientation search out of the way (the Python twin has none)
        s.lib.dpvh_orient_times(orient_search_ms, 2000)
    s.lib.dpvh_gaze_rate(GZ_RATE_EVERY, 0)
    s.start()
    s.take()
    out = []
    for i, (_, rgb) in enumerate(frames):
        s.frame(i420(rgb), W, H, i, yuv_fast)
        fr = [m for t, _, m in s.take() if t == L.T_FRAME]
        assert len(fr) == 1
        out.append(dict(frame=fr[0], lm=s.landmarks().copy(), acq=s.acq_state()))
        s.advance(dt_ms[i] if isinstance(dt_ms, (list, tuple)) else dt_ms)
        s.poll()
    return out


# ------------------------------------------------------------------------------------------------ Python front end
def py_front_end(frames_rgb, nets, mode="zoom"):
    """The Python twin of the WE2 front end (tools/we2/frontend_ref.py FrontEnd): detector every frame (largest face, as
    the WE2 tracker), the tracking ROI of the previous landmarks on a miss, presence >= 0.5 keeps the track; mode 'zoom'
    (the firmware default since track T11) adds the face window for small faces and the acquisition windows."""
    fe = FR.FrontEnd(nets, mode=mode, W=W, H=H)
    return [fe.step(rgb, int(round(i * 1000.0 / 15))) for i, rgb in enumerate(frames_rgb)]


def py_gaze(fe, lens):
    return G.quant_gaze(fe, lens, W, H)


def gaze_deploy_inputs(fe, lens, tag):
    """gaze-deploy's DriverMonitor.inputs() (read-only subprocess) on the rows that have landmarks."""
    return G.float_gaze(fe, lens, W, H, WORK, tag)


# ------------------------------------------------------------------------------------------------ comparison
def ang(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def rot_ang(Ra, Rb):
    Rr = np.asarray(Ra, np.float64).reshape(3, 3) @ np.asarray(Rb, np.float64).reshape(3, 3).T
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rr) - 1) / 2))))


def yaw_pitch(g):
    g = np.asarray(g, np.float64)
    return math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(-g[1], math.hypot(g[0], g[2])))


def stats(x):
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return None
    return dict(n=int(x.size), median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(x.max()))


def slopes(x, y):
    """Slopes of y against x through the origin (x, y: deviations on the selected frames). Least squares (ols) is biased low
    when x carries noise that y does not share (FLOAT's own frame-to-frame jitter), the reverse fit (x on y, inverted) is
    biased high when y carries its own noise; their geometric mean and total least squares treat both sides alike."""
    sxx, syy, sxy = float((x * x).sum()), float((y * y).sum()), float((x * y).sum())
    ols, rev = sxy / sxx, syy / sxy
    # total least squares through the origin: direction of the largest eigenvector of [[sxx, sxy], [sxy, syy]]
    tls = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4.0 * sxy * sxy)) / (2.0 * sxy)
    return dict(ols=ols, reverse=rev, geo_mean=float(np.sign(ols) * np.sqrt(ols * rev)) if ols * rev > 0 else float("nan"),
                tls=float(tls))


def deviation_stats(yp_by, common):
    """Deviation from the sequence median (yaw, pitch) per pipeline, and the gain of each pipeline's deviations against
    FLOAT's per direction. Several estimators, because a one-sided least-squares slope is biased low here (FLOAT's jitter is
    not shared by the quantised pipelines, correlation about 0.9 to 0.95):
    - over the frames where FLOAT deviates that way by more than 1 degree: least squares (ols), the inverted reverse fit,
      their geometric mean (geo_mean) and total least squares (tls);
    - least squares with the selection made on the compared pipeline's side instead (ols_select_self);
    - ratio of the 95th (right, up) or 5th (left, down) percentiles of the deviations (pct_ratio).
    geo_mean, tls and pct_ratio are the symmetric figures; ols is kept for comparison with the first report."""
    out = {}
    dev = {}
    for k, yp in yp_by.items():
        a = np.array([yp[i] for i in common])
        d = a - np.median(a, 0)
        dev[k] = d
        out[k] = {ax: dict(std=float(d[:, j].std()), p5=float(np.percentile(d[:, j], 5)), p95=float(np.percentile(d[:, j], 95)))
                  for j, ax in enumerate(("yaw", "pitch"))}
    gains = {}
    ref = dev["float"]
    for k in dev:
        if k == "float":
            continue
        g = {}
        for j, ax in enumerate(("yaw", "pitch")):
            x, y = ref[:, j], dev[k][:, j]
            for sgn, name in ((1, "right" if j == 0 else "up"), (-1, "left" if j == 0 else "down")):
                m = sgn * x > 1.0
                m2 = sgn * y > 1.0
                if m.sum() >= 3 and m2.sum() >= 3:
                    r = dict(n=int(m.sum()), **slopes(x[m], y[m]))
                    r["gain"] = r["ols"]   # name used by the first report
                    r["ols_select_self"] = float((y[m2] * x[m2]).sum() / (x[m2] ** 2).sum())
                    pc = 95 if sgn > 0 else 5
                    r["pct_ratio"] = float(np.percentile(y, pc) / np.percentile(x, pc))
                    g[name] = r
            g[f"{ax}_corr"] = float(np.corrcoef(y, x)[0, 1])
            g[f"{ax}_std_ratio"] = float(y.std() / x.std())
        gains[k] = g
    out["gain_vs_float"] = gains
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="Subject21_1_data")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "tools" / "we2" / "results" / "e2e_host.json"))
    a = ap.parse_args()
    t0 = time.time()
    frames = frames_of_sequence(a.seq, a.frames, a.start)
    lens = M.lens_from_fov(M.LENS_PINHOLE, 62.0, W, H)
    we2 = we2_run(frames, lens)
    we2_exact = we2_run(frames, lens, yuv_fast=0)   # the same C pipeline with the exact (decode-then-interpolate) YUV sampler
    rgbs = [decoded_rgb(i420(rgb)) for _, rgb in frames]
    fe_q = py_front_end(rgbs, IntNets())
    fe_f = py_front_end(rgbs, R.nets())
    gz_q = py_gaze(fe_q, lens)
    gd_q = gaze_deploy_inputs(fe_q, lens, "refq")
    gd_f = gaze_deploy_inputs(fe_f, lens, "float")
    rows = []
    for i in range(len(frames)):
        f = we2[i]["frame"]
        rows.append(dict(name=frames[i][0], face=bool(f.flags & L.FF_FACE), gaze_ran=bool(f.flags & L.FF_GAZE_RAN),
                         gaze_valid=bool(f.flags & L.FF_GAZE), det_ran=bool(f.flags & L.FF_DET_RAN),
                         refq=fe_q[i] is not None, float=fe_f[i] is not None))
    common = [i for i in range(len(frames)) if (we2[i]["frame"].flags & L.FF_GAZE) and gz_q[i] is not None and gd_q[i] is not None
              and gd_f[i] is not None and gd_f[i]["gaze"] is not None and np.isfinite(gd_f[i]["gaze"]).all()]
    d = {k: [] for k in ("gaze_we2_refq", "gaze_we2_float", "gaze_refq_float", "head_we2_refq", "head_we2_float",
                         "lid_we2_refq", "lid_we2_float", "lm_eye_iris_px_we2_refq", "lm_eye_iris_px_we2_float",
                         "gaze_we2exact_refq", "lm_eye_iris_px_we2exact_refq")}
    for i in common:
        f = we2[i]["frame"]
        g = np.array(f.gaze)
        d["gaze_we2_refq"].append(ang(g, gz_q[i]))
        d["gaze_we2_float"].append(ang(g, gd_f[i]["gaze"]))
        d["gaze_refq_float"].append(ang(gz_q[i], gd_f[i]["gaze"]))
        if f.flags & L.FF_HEAD_R:
            d["head_we2_refq"].append(rot_ang(f.head_R, gd_q[i]["head_R"]))
            d["head_we2_float"].append(rot_ang(f.head_R, gd_f[i]["head_R"]))
        if f.flags & L.FF_LID:
            d["lid_we2_refq"] += list(np.abs(np.array(f.lid) - gd_q[i]["lid"]))
            d["lid_we2_float"] += list(np.abs(np.array(f.lid) - gd_f[i]["lid"]))
        fx = we2_exact[i]["frame"]
        if fx.flags & L.FF_GAZE:
            d["gaze_we2exact_refq"].append(ang(np.array(fx.gaze), gz_q[i]))
            d["lm_eye_iris_px_we2exact_refq"].append(float((np.abs(we2_exact[i]["lm"][:, :2] - fe_q[i]["lm"][:, :2]) * [W, H])[EYE_IRIS].max()))
        lw = we2[i]["lm"][:, :2]
        d["lm_eye_iris_px_we2_refq"].append(float((np.abs(lw - fe_q[i]["lm"][:, :2]) * [W, H])[EYE_IRIS].max()))
        d["lm_eye_iris_px_we2_float"].append(float((np.abs(lw - fe_f[i]["lm"][:, :2]) * [W, H])[EYE_IRIS].max()))
    yp = {"we2": {i: yaw_pitch(we2[i]["frame"].gaze) for i in common}, "refq": {i: yaw_pitch(gz_q[i]) for i in common},
          "float": {i: yaw_pitch(gd_f[i]["gaze"]) for i in common}}
    iod = np.array([we2[i]["frame"].iod_px for i in common], float)
    iod = iod[np.isfinite(iod)]
    report = dict(
        about="tools/we2/e2e_host.py: WE2 host build (integer models via LiteRT) vs the Python reference of the same pipeline "
              "(REFQ) and gaze-deploy's float inputs() (FLOAT) on the same frames. Not a gate; no ground truth used.",
        sequence=f"LBW {a.seq} frames {a.start}..{a.start + len(frames) - 1} (800x800 -> 480x480, padded to 640x480)",
        lens=dict(model="pinhole", fx=lens.fx, fy=lens.fy, cx=lens.cx, cy=lens.cy),
        frames=len(frames), we2_face=sum(r["face"] for r in rows), we2_gaze_valid=sum(r["gaze_valid"] for r in rows),
        refq_face=sum(r["refq"] for r in rows), float_face=sum(r["float"] for r in rows), compared=len(common),
        face_size=dict(note="inter-ocular distance of the WE2 FRAMEs (iod_px, in the 640 x 480 frame); a dashcam mount gives "
                            "roughly 40 to 60 px (arithmetic estimate for a 62-degree lens), so these faces are much larger",
                       iod_px_median=float(np.median(iod)), iod_px_min=float(iod.min()), iod_px_max=float(iod.max())),
        differences={k: stats(v) for k, v in d.items()},
        deviation=deviation_stats(yp, common),
        seconds=round(time.time() - t0, 1),
        rows=rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
