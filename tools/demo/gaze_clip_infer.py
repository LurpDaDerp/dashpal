"""Demo clips, step 1: phone video through the host build of the vision board's pipeline. Label: host device-path.

The frames go through the firmware's own C code (tests/we2app_lib.Sim on a libdpv_host.so built with the production gaze
heads) with the networks in LiteRT, as tools/gaze_eval/devseq.py feeds video: one tracker reset at the start, then every
frame once, the clock advanced by the clip's own frame times. Production switches: 192 px face mesh + eye model
('x lm 192', frame released before the mesh), gaze head 3 (landmark ridge head + eye head), tracker-only, gaze on every
frame, the face clipping gate as built.

Camera: the clip's pinhole K from its 35 mm-equivalent focal length (--f35, read from the QuickTime tags when not given;
taken on the frame diagonal), principal point at the centre, no distortion. A selfie clip is stored mirrored (--mirror,
default on): the frame is flipped before the pipeline so the networks see a true face, and step 2 flips the results back.

Device frame: ONE similarity per clip (a fixed virtual 640 x 480 camera, as devseq). A first pass on the whole picture
(letterboxed) finds where the face goes during the clip; the similarity then puts that region in the 640 x 480 frame with
the face at the size it has in front of a real mount (--iod, default 125 px outer eye corners), never beyond --max-scale.
SET_LENS gets the matching K', so rays and gaze stay in the phone camera's own frame.

Writes <out>/<clip stem>.npz: per frame the FRAME fields, the merged landmarks (lm), the mesh's own (lm_mesh), the eye
model's points and ok flags, and the clip's geometry (similarity, K, mirror, frame times) for step 2
(tools/demo/gaze_clip_render.py).

  .venv-models/bin/python -B -m tools.demo.gaze_clip_infer --lib <libdpv_host.so> --out <dir> <clip> [<clip> ...]
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT))

from tools.gaze_eval import devpath as DP  # noqa: E402
from tools.gaze_eval import devseq as DS  # noqa: E402
from tools.gaze_eval import geometry as G  # noqa: E402

FRAME_KEYS = ("flags", "gaze", "ray", "head_R", "lid", "head_ypr_deg", "face_box", "eye_px", "iod_px", "lm_box", "presence",
              "det_score", "orient_k", "r_drowsy", "head_pitch_deg")


# ------------------------------------------------------------------------------------------------ the clip
def probe(path):
    """Upright size, frame times (s) and the 35 mm-equivalent focal length tag (None when absent)."""
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height:stream_side_data=rotation:frame=best_effort_timestamp_time",
                                   "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout)
    st = j["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    rot = 0
    for sd in st.get("side_data_list", []):
        rot = int(round(float(sd.get("rotation", 0))))
    if abs(rot) % 180 == 90:
        w, h = h, w
    t = np.array([float(f["best_effort_timestamp_time"]) for f in j["frames"]], np.float64)
    return w, h, t, f35_tag(path)


def f35_tag(path):
    """com.apple.quicktime.camera.focal_length.35mm_equivalent of the video track (QuickTime 'meta' keys / ilst)."""
    b = Path(path).read_bytes()
    key = b"com.apple.quicktime.camera.focal_length.35mm_equivalent"
    k = b.find(key)
    if k < 0:
        return None
    ks = b.rfind(b"keys", 0, k)                      # the keys box this key sits in: its 1-based position is the ilst item id
    n = struct.unpack(">I", b[ks + 8:ks + 12])[0]
    q, idx = ks + 12, None
    for i in range(n):
        size = struct.unpack(">I", b[q:q + 4])[0]
        if b[q + 8:q + size] == key:
            idx = i + 1
        q += size
    il = b.find(b"ilst", q - 8)
    if idx is None or il < 0:
        return None
    end = il - 4 + struct.unpack(">I", b[il - 4:il])[0]
    q = il + 4
    while q + 8 <= end:
        size, item = struct.unpack(">II", b[q:q + 8])
        if item == idx:
            m = re.search(rb"[0-9.]+", b[q + 24:q + size])
            return float(m.group()) if m else None
        q += size
    return None


def frames(path, w, h):
    """Upright RGB frames (ffmpeg applies the clip's rotation), every frame once."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


# ------------------------------------------------------------------------------------------------ the twin
def start(s, L, WL, lens):
    s.send(L.Control(L.OP_RESET_TRACKER))
    s.send(L.Control(L.OP_SET_ORIENT, orient_k=0))
    s.send(L.Control(L.OP_SET_LENS, lens=tuple(float(x) for x in lens)))
    s.poll()
    s.take()
    s.lib.dpvh_orient_flags(0, 0)
    s.lib.dpvh_gaze_rate(WL.GZ_RATE_EVERY, 0)


def feed(s, L, WL, rgb, dt_ms):
    """One device frame in, the FRAME it produced out (None if none); the clock then moves on by dt_ms."""
    s.frame(WL.i420_from_rgb(rgb), G.DEV_W, G.DEV_H, DP._W["fid"], 1)
    DP._W["fid"] += 1
    fr = [m for tt, _, m in s.take() if tt == L.T_FRAME]
    s.advance(max(dt_ms, 1.0))
    s.poll()
    return fr[-1] if fr else None


def lm_src(lm, sim):
    """Device landmarks (normalised, mpgraph pixel = x * W) -> pixels of the (un-mirrored) clip frame, OpenCV convention."""
    px = np.stack([lm[:, 0] * G.DEV_W - 0.5, lm[:, 1] * G.DEV_H - 0.5], 1)
    return sim.invert(px)


def run_clip(path, out_dir, a):
    s, WL, L = DP._W["s"], DP._W["WL"], DP._W["L"]
    w, h, t, tag = probe(path)
    f35 = a.f35 or tag
    if not f35:
        raise SystemExit(f"{path}: no 35 mm-equivalent focal length tag; give --f35")
    f = 0.5 * math.hypot(w, h) * f35 / 21.6333           # 35 mm frame: half diagonal 21.633 mm
    K = np.array([f, f, (w - 1) / 2.0, (h - 1) / 2.0])
    dts = np.diff(t, append=t[-1] + np.median(np.diff(t))) * 1000.0
    view = (lambda im: im[:, ::-1]) if a.mirror else (lambda im: im)

    # pass 1: the whole picture, letterboxed, to see where the face goes
    s0 = G.DEV_W / w
    sim0 = G.Similarity(s0, 0.5 * s0 - 0.5, 0.5 * (G.DEV_H - s0 * h) + 0.5 * s0 - 0.5)
    start(s, L, WL, G.mpg_lens(sim0.device_K(K)))
    boxes, iods = [], []
    t0 = time.perf_counter()
    for k, im in enumerate(frames(path, w, h)):
        if k % a.scan_step:
            continue
        fr = feed(s, L, WL, G.render(np.ascontiguousarray(view(im)), K, np.zeros(5), sim0), dts[k] * a.scan_step)
        if fr is not None and fr.flags & L.FF_FACE:
            p = lm_src(s.landmarks()[:468], sim0)
            boxes.append(G.face_box(p, a.face_box))
            iods.append(float(np.linalg.norm(p[G.OUTER[0]] - p[G.OUTER[1]])))
    if not boxes:
        raise SystemExit(f"{path}: no face found in the scan pass")
    boxes = np.asarray(boxes)
    x0, y0 = np.percentile(boxes[:, 0], 1), np.percentile(boxes[:, 1], 1)
    x1, y1 = np.percentile(boxes[:, 2], 99), np.percentile(boxes[:, 3], 99)
    iod = float(np.median(iods))
    fit = min(G.DEV_W / ((x1 - x0) * a.margin), G.DEV_H / ((y1 - y0) * a.margin))   # the face's whole range in the frame
    sc = min(fit, a.iod / iod, a.max_scale)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ww, wh = G.DEV_W / sc, G.DEV_H / sc                  # the window in clip pixels: kept inside the picture where it fits
    left = min(max(cx - ww / 2, -0.5), max(w - 0.5 - ww, -0.5))
    top = min(max(cy - wh / 2, -0.5), max(h - 0.5 - wh, -0.5))
    sim = G.Similarity(sc, -0.5 - sc * left, -0.5 - sc * top)
    lens = G.mpg_lens(sim.device_K(K))
    print(json.dumps(dict(clip=Path(path).name, size=[w, h], frames=len(t), f35=f35, f_px=round(f, 1), scan_faces=len(boxes),
                          scan_iod_px=round(iod, 1), scale=round(sc, 4), window=[round(left, 1), round(top, 1), round(ww, 1), round(wh, 1)],
                          scan_s=round(time.perf_counter() - t0, 1))), flush=True)

    # pass 2: every frame once through the fixed virtual camera
    start(s, L, WL, lens)
    n = len(t)
    o = {k: np.full((n,) + shp, fill, dt) for k, (shp, dt, fill) in DS.FIELDS.items()}
    o.update(head_ypr_deg=np.full((n, 3), np.nan, np.float32), presence=np.full(n, np.nan, np.float32),
             det_score=np.full(n, np.nan, np.float32), orient_k=np.zeros(n, np.uint8), r_drowsy=np.full(n, np.nan, np.float32),
             head_pitch_deg=np.full(n, np.nan, np.float32), eye_pts=np.full((n, 2, 21, 2), np.nan, np.float32),
             why=np.full(n, -1, np.int16))
    t0 = time.perf_counter()
    k = -1
    for k, im in enumerate(frames(path, w, h)):
        if k >= n:
            break
        fr = feed(s, L, WL, G.render(np.ascontiguousarray(view(im)), K, np.zeros(5), sim), dts[k])
        if fr is None:
            continue
        o["ran"][k] = 1
        for key in FRAME_KEYS:
            o[key][k] = np.asarray(getattr(fr, key)).reshape(o[key].shape[1:])
        o["why"][k] = s.gaze_state()["why"]
        if fr.flags & L.FF_FACE:
            o["lm"][k] = s.landmarks()
            lmm, ok, pts = np.zeros((478, 3), np.float32), np.zeros(2, np.uint8), np.zeros((2, 21, 2), np.float32)
            s.lib.dpvh_eye_last(None, pts.ctypes.data_as(C.POINTER(C.c_float)), ok.ctypes.data_as(C.POINTER(C.c_uint8)),
                                lmm.ctypes.data_as(C.POINTER(C.c_float)), None)
            o["lm_mesh"][k], o["eye_ok"][k], o["eye_pts"][k] = lmm, ok, pts
    assert k + 1 == n, f"{path}: {k + 1} frames decoded, {n} frame times"
    face = (o["flags"] & L.FF_FACE) > 0
    gaze = (o["flags"] & L.FF_GAZE) > 0
    info = dict(clip=Path(path).name, src_w=w, src_h=h, mirror=bool(a.mirror), f35=f35, K=K.tolist(), sim=list(sim.as_tuple()),
                lens=list(map(float, lens)), lib=str(DP._W["variant"]["lib"]), models=DP._W["variant"]["models"],
                f4=DP._W["variant"]["f4"], host_calls=DP._W["variant"]["host_calls"], label="host device-path, sequence mode",
                frames=n, face=int(face.sum()), gaze=int(gaze.sum()), seconds=round(time.perf_counter() - t0, 1))
    out = Path(out_dir) / (Path(path).stem + ".npz")
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(info), t=t, token_lm=TOKEN_LM, **o)
    tmp.replace(out)
    print(json.dumps({k: v for k, v in info.items() if k in ("clip", "frames", "face", "gaze", "seconds")}
                     | dict(iod_px=round(float(np.nanmedian(o["iod_px"])), 1), out=str(out))), flush=True)


def token_landmarks():
    """The 98 landmarks the gaze heads read (dpv_gaze.c dpv_gz_token_lm), parsed from the source so the picture cannot drift."""
    src = (WT / "firmware/we2/app/dashpal_vision/dpv_gaze.c").read_text()
    body = src.split("dpv_gz_token_lm[DPV_GZ_TOKENS] = {", 1)[1].split("};", 1)[0]
    idx = [int(x) for x in re.findall(r"\b\d+\b", re.sub(r"/\*.*?\*/", "", body, flags=re.S))]
    assert len(idx) == 98, len(idx)
    return np.array(idx, np.int16)


TOKEN_LM = token_landmarks()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--lib", required=True, help="host library built with the production gaze heads (-DDPV_GAZE_CHEAD=1 -DDPV_GAZE_EYE=1 -DDPV_F4_EAR_SRC=2)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--f35", type=float, default=0.0, help="35 mm-equivalent focal length of the clip (default: its QuickTime tag)")
    ap.add_argument("--mirror", type=int, default=1, help="1: the clip is stored mirrored (a selfie camera)")
    ap.add_argument("--iod", type=float, default=125.0, help="target outer-eye-corner distance in the device frame, px")
    ap.add_argument("--max-scale", type=float, default=1.25, help="largest clip-to-device scale")
    ap.add_argument("--margin", type=float, default=1.10, help="room around the face's range in the device frame")
    ap.add_argument("--face-box", type=float, default=1.6, help="face box: the landmark box scaled by this")
    ap.add_argument("--scan-step", type=int, default=2, help="the scan pass looks at every n-th frame")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    v = DS.variant("f4")
    v.update(name="demo_prod", lib=str(Path(a.lib).resolve()),
             host_calls=[["dpvh_gaze_head", [3]], ["dpvh_track_only", [1, -1, -1.0, -1, -1.0, -1.0, -1.0]]])
    DP._init(v)
    for c in a.clips:
        run_clip(c, a.out, a)


if __name__ == "__main__":
    main()
