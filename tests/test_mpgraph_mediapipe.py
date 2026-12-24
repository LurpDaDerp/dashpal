"""(b) The C graph end to end against the real MediaPipe FaceLandmarker (mediapipe 1.2.2). The networks run in litert in
float; the C library does everything else (warps, decode, NMS, projection, ROI, un-projection, tracking, geometry).

Tolerances. Note F's numpy re-implementation reached 0.034 px max with a float warp; MediaPipe warps an 8-bit image with
OpenCV's fixed-point bilinear, which the C CV8U mode reproduces bit for bit (test_mpgraph_stages), so IMAGE mode is held to
note F's 0.034 px and the remaining difference is the networks' float arithmetic (two TFLite runtimes). VIDEO mode with one
face smooths its output landmarks with a one-euro filter (note F section 4) that the firmware does not run; the C track is
compared after the same filter in numpy (mpgraph_ref.OneEuroLandmarks), so that comparison also carries the filter model's
own error (it settles to about 0.02 px on still frames).
"""
from __future__ import annotations

import ctypes as C
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import mpgraph_lib as M  # noqa: E402
import mpgraph_pipe as P  # noqa: E402
import mpgraph_ref as R  # noqa: E402

W, H = 640, 480
EYE_IRIS = sorted(set(R.np.r_[[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
                              [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466], np.arange(468, 478)].tolist()))


@lru_cache(maxsize=1)
def stills_results():
    mp = R.MediaPipe("image")
    out = []
    for name, rgb in R.stills():
        out.append((name, rgb, mp(rgb), P.c_image_mode(M.image_rgb(rgb), M.INTERP_CV8U)))
    mp.close()
    return out


def test_image_mode_stills():
    rows = []
    for name, rgb, ref, c in stills_results():
        assert ref is not None and c is not None, name
        d = np.abs(c["lm"] - ref["lm"])[:, :2] * [W, H]
        de = d[EYE_IRIS].max()
        dm = np.abs(c["matrix"] - ref["matrix"])
        rows.append((name, d.max(), d.mean(), de, dm[:3, :3].max(), dm[:3, 3].max()))
        print(f"{name}: landmarks max {d.max():.4f} px mean {d.mean():.5f} px, eye+iris max {de:.4f} px, matrix R {dm[:3, :3].max():.2e} "
              f"t {dm[:3, 3].max():.2e} cm, presence {c['presence']:.6f}")
    worst = max(r[1] for r in rows)
    assert worst <= 0.034, worst
    assert max(r[4] for r in rows) < 1e-3 and max(r[5] for r in rows) < 0.05


@pytest.mark.skipif(M.VARIANT == "dp", reason="already the double set-up build")
def test_image_mode_double_setup_build():
    """The opt-in double-precision warp set-up (MPG_NO_DOUBLE=0, OpenCV's own corner arithmetic) passes the same IMAGE-mode
    gate as the default float-only build (run in a subprocess with MPG_LIB=dp)."""
    import os
    import subprocess
    env = dict(os.environ, MPG_LIB="dp", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", f"{__file__}::test_image_mode_stills"],
                       env=env, capture_output=True, text=True, cwd=str(ROOT))
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith(".bench") or ln.startswith("bench")]
    print("double set-up build:\n" + "\n".join(lines))
    assert r.returncode == 0, r.stdout[-2000:]


def test_float_warp_is_worse_than_cv8u():
    """The interpolation mode matters at the 0.03 px level: FLOAT (exact bilinear, no 8-bit rounding) is about note F's
    0.034 px from MediaPipe, CV8U far closer."""
    name, rgb, ref, c8 = stills_results()[0]
    cf = P.c_image_mode(M.image_rgb(rgb), M.INTERP_FLOAT)
    d8 = (np.abs(c8["lm"] - ref["lm"])[:, :2] * [W, H]).max()
    df = (np.abs(cf["lm"] - ref["lm"])[:, :2] * [W, H]).max()
    print(f"bench: CV8U {d8:.4f} px, FLOAT {df:.4f} px")
    assert d8 < df


def test_detector_vs_mediapipe_face_detector():
    for name, rgb, _, c in stills_results()[:4]:
        md = R.mediapipe_detector(rgb)
        assert len(md) >= 1
        m0 = max(md, key=lambda d: d["score"])
        assert c["det"].score == pytest.approx(m0["score"], abs=1e-4), name
        assert np.abs(c["det"].kps() - m0["kp"]).max() < 1e-4, name     # normalised; 1e-4 = 0.06 px
        bx = m0["box_px"]                                                  # MediaPipe rounds the public box to whole pixels
        cb = c["det"].box() * [W, H, W, H]
        assert abs(cb[0] - bx[0]) <= 1.0 and abs(cb[1] - bx[1]) <= 1.0 and abs((cb[2] - cb[0]) - bx[2]) <= 1.0


@lru_cache(maxsize=1)
def video_results():
    frames = R.video_frames()
    ts = [1000 + 66 * i for i in range(len(frames))]
    mp = R.MediaPipe("video")
    ref = [mp(f, t) for f, t in zip(frames, ts)]
    mp.close()
    c = P.c_track([M.image_rgb(f) for f in frames], ts, det_refresh_ms=0)
    return frames, ts, ref, c


def test_tracking_loop_vs_video_mode():
    frames, ts, ref, c = video_results()
    assert all(r is not None for r in ref) and all(x["lm"] is not None for x in c)
    assert c[0]["det"] and not any(x["det"] for x in c[1:])          # detector only on the first frame (no lost track)
    oe = R.OneEuroLandmarks()
    d = []
    for i in range(len(frames)):
        sm = oe(c[i]["lm"], W, H, ts[i])
        d.append((np.abs(sm - ref[i]["lm"])[:, :2] * [W, H]).max())
    d = np.array(d)
    print("C track (+ one-euro model) vs VIDEO mode, max px per frame:", np.round(d, 3).tolist())
    print(f"max {d.max():.3f} px, mean of frame maxima {d.mean():.3f} px, last hold frame {d[-1]:.3f} px")
    assert d[0] <= 0.034
    assert d.max() <= 0.5 and d.mean() <= 0.1 and d[-1] <= 0.05


def test_tracked_vs_detector_roi_report():
    """Report only (track T1 measures this on real video): how far the landmarks of the tracked ROI are from those of the
    detector ROI on the same frames."""
    frames, ts, ref, c = video_results()
    d = []
    for f, x in zip(frames, c):
        im = P.c_image_mode(M.image_rgb(f))
        dd = np.abs(im["lm"] - x["lm"])[:, :2] * [W, H]
        d.append((dd.max(), dd[EYE_IRIS].max()))
    d = np.array(d)
    print("tracked vs detector ROI landmarks, max px per frame (all):", np.round(d[:, 0], 2).tolist())
    print("tracked vs detector ROI landmarks, max px per frame (eye + iris):", np.round(d[:, 1], 2).tolist())


def test_detector_refresh_policy():
    frames, ts, _, _ = video_results()
    c = P.c_track([M.image_rgb(f) for f in frames], ts, det_refresh_ms=1000)
    ran = [i for i, x in enumerate(c) if x["det"]]
    gaps = np.diff([ts[i] for i in ran])
    assert ran[0] == 0 and len(ran) >= 2 and (gaps >= 1000).all() and (gaps <= 1000 + 66).all(), ran


def test_tracker_lost_track_runs_detector():
    L = M.load()
    tr = M.Tracker()
    L.mpg_track_init(C.byref(tr), None)
    assert L.mpg_track_need_detector(C.byref(tr), 0)
    d = (M.Detection * 2)()
    d[0].xmin, d[0].ymin, d[0].xmax, d[0].ymax, d[0].score = 0.1, 0.1, 0.2, 0.2, 0.9
    d[1].xmin, d[1].ymin, d[1].xmax, d[1].ymax, d[1].score = 0.4, 0.4, 0.7, 0.7, 0.6     # larger: the driver
    for k in range(6):
        d[1].kp[k][0], d[1].kp[k][1] = 0.5 + 0.02 * k, 0.5
    assert L.mpg_track_detections(C.byref(tr), d, 2, W, H, 0) == 1
    assert tr.roi.cx == pytest.approx(0.55 * W) and tr.det_score == pytest.approx(0.6)
    assert not L.mpg_track_need_detector(C.byref(tr), 500)
    lm = np.full((478, 3), 0.5, np.float32)
    assert L.mpg_track_landmarks(C.byref(tr), M.fptr(lm.reshape(-1)), 0.3, W, H) == 0     # presence below 0.5: lost
    assert L.mpg_track_need_detector(C.byref(tr), 600)


def test_tracker_score_floor_and_non_finite_input():
    """min_det_score is applied to the detections the tracker receives, and NaN landmarks (or a NaN detection) never become
    a ROI even with a high presence: the track is lost and the detector runs next."""
    L = M.load()
    tr = M.Tracker()
    L.mpg_track_init(C.byref(tr), None)
    d = (M.Detection * 2)()
    d[0].xmin, d[0].ymin, d[0].xmax, d[0].ymax, d[0].score = 0.1, 0.1, 0.5, 0.5, 0.45     # large but below the 0.5 floor
    d[1].xmin, d[1].ymin, d[1].xmax, d[1].ymax, d[1].score = 0.6, 0.6, 0.7, 0.7, 0.8
    assert L.mpg_track_detections(C.byref(tr), d, 2, W, H, 0) == 1
    assert tr.roi.cx == pytest.approx(0.65 * W) and tr.det_score == pytest.approx(0.8)
    d[1].score = 0.3
    L.mpg_track_reset(C.byref(tr))
    assert L.mpg_track_detections(C.byref(tr), d, 2, W, H, 0) == 0                            # nothing passes: no ROI
    d[1].score, d[1].xmin = 0.9, float("nan")
    assert L.mpg_track_detections(C.byref(tr), d, 2, W, H, 0) == 0                            # a NaN box is ignored
    lm = R.image_mode(R.load_rgb(), True)["lm"].astype(np.float32)
    assert L.mpg_track_landmarks(C.byref(tr), M.fptr(lm.reshape(-1)), 0.99, W, H) == 1
    bad = lm.copy()
    bad[100, 0] = np.nan
    assert L.mpg_track_landmarks(C.byref(tr), M.fptr(bad.reshape(-1)), 0.99, W, H) == 0
    assert not tr.has_roi and L.mpg_track_need_detector(C.byref(tr), 10)


def test_detector_every_frame_mode():
    """det_every_frame = 1 is gaze-deploy's validated front end (H_hyb): the detector runs on every frame whatever the
    timestamps (equal or going backwards included), its ROI is used whenever it finds a face, and IMAGE mode's landmarks
    come out on every frame."""
    frames, ts, _, _ = video_results()
    frames, ts = frames[:6], [0, 0, 0, 5, 3, 3]
    c = P.c_track([M.image_rgb(f) for f in frames], ts, det_every_frame=True)
    assert all(x["det"] for x in c)
    for f, x in zip(frames, c):
        im = P.c_image_mode(M.image_rgb(f))
        assert x["roi"] == pytest.approx(im["roi"], abs=1e-4)
        assert np.abs(x["lm"] - im["lm"]).max() == 0.0


def test_yuv420_frame_vs_rgb_frame():
    """Report (not a parity gate; the sampler's YUV maths is checked exactly in test_mpgraph_stages): the device feeds
    YUV420 (I420). A frame converted to full-range I420 loses chroma detail to the 2 x 2 subsampling, which moves the
    landmarks a little; feeding only Y as R = G = B (what the stock Himax fd_fm app does) moves them more. The bound is a
    sanity bound only."""
    name, rgb, ref, c = stills_results()[0]
    Y, U, V = R.rgb_to_i420_full(rgb)
    buf = np.concatenate([Y.ravel(), U.ravel(), V.ravel()])
    cy = P.c_image_mode(M.image_i420(buf, W, H, matrix=M.YUV_FULL), M.INTERP_CV8U)
    d = np.abs(cy["lm"] - c["lm"])[:, :2] * [W, H]
    cf = P.c_image_mode(M.image_i420(buf, W, H, matrix=M.YUV_FULL, fast=True), M.INTERP_CV8U)
    df = np.abs(cf["lm"] - cy["lm"])[:, :2] * [W, H]
    print(f"I420 plane-wise (fast) vs I420 exact: max {df.max():.3f} px, eye+iris max {df[EYE_IRIS].max():.3f} px")
    g = P.c_image_mode(M.image_gray(Y), M.INTERP_CV8U)
    dg = np.abs(g["lm"] - c["lm"])[:, :2] * [W, H]
    print(f"I420 vs RGB: max {d.max():.3f} px, mean {d.mean():.4f} px, eye+iris max {d[EYE_IRIS].max():.3f} px; "
          f"Y only (R = G = B) vs RGB: max {dg.max():.3f} px, eye+iris max {dg[EYE_IRIS].max():.3f} px")
    assert d.max() < 2.0 and d[EYE_IRIS].max() < dg[EYE_IRIS].max() and df[EYE_IRIS].max() < d[EYE_IRIS].max()
