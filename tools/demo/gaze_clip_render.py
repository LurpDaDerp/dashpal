"""Demo clips, step 2: draw step 1's pipeline output (tools/demo/gaze_clip_infer.py) on the clip.

Per frame, from that frame's own FRAME and landmarks (host device-path):
- the face mesh (MediaPipe's 468-point topology, thin), with the 98 landmarks the gaze heads read (dpv_gz_token_lm: eye
  contours, irises, brows and the rigid set) marked, and the two iris rings;
- the gaze as a shaded 3D arrow: a cylinder, a cone and a ball in the camera's own space, starting between the eyes and
  projected with the clip's pinhole K, so it shortens and its head grows as it turns towards the lens;
- bottom right, the gaze angles: yaw = atan2(x, -z) (+ = picture right), pitch = asin(-y) (+ = up), by default in the
  ray frame (--angles lens: the roll-free rotation that takes the camera-to-eyes ray to +z, tools/gaze_eval/geometry.py
  ray_from_cam), so 0 / 0 is a look straight into the lens and the arrow is then seen end-on; --angles camera gives the
  FRAME's own camera-frame angles.

Display choices, none of them in the firmware (the FRAME stream is not filtered on the device):
- the gaze shown is the FRAME gaze after a 5-frame median and a centred mean over valid frames, weighted by time
  (Gaussian, --sigma seconds) and by direction (Gaussian, --sigma-deg degrees from this frame's own median reading), so
  frame noise is averaged while a real glance keeps its edge; the arrow and the number show the same filtered direction.
  --sigma 0 --median 1 shows the raw gaze;
- a face run shorter than --min-run frames or with presence under --presence is not drawn (a false face found for a
  frame or two while the driver is turned away); a gap of at most --bridge frames inside a run is bridged linearly;
- landmarks are drawn as the pipeline gave them (no filter).
A mirrored clip (meta.mirror) is drawn in its own mirrored picture: x of the landmarks and of the gaze is flipped back.

  .venv/bin/python -B -m tools.demo.gaze_clip_render --npz <step 1 npz> --clip <clip> --out <mp4>
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FF_FACE, FF_GAZE = 0x0001, 0x0002
OUTER, INNER = (33, 263), (133, 362)
IRIS = ((468, 469, 470, 471, 472), (473, 474, 475, 476, 477))
EYE_SPAN_MM = 90.0                      # outer eye corners (tools/gaze_eval/geometry.py EYE_SPAN_MM)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MESH_RGB, TOKEN_RGB, IRIS_RGB = (235, 245, 255), (64, 255, 200), (255, 226, 64)
ARROW_BASE, ARROW_TIP = np.array([255, 176, 32], np.float64), np.array([255, 64, 24], np.float64)
LIGHT = np.array([-0.45, -0.70, -0.55]) / np.linalg.norm([-0.45, -0.70, -0.55])    # towards the light: up, left, camera side
SS = 3                                  # supersampling of the arrow
SSM = 2                                 # and of the mesh


def connections():
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as F
    tess = np.array([(c.start, c.end) for c in F.FACE_LANDMARKS_TESSELATION], np.int32)
    cont = np.array([(c.start, c.end) for c in F.FACE_LANDMARKS_CONTOURS], np.int32)
    return tess, cont[(cont < 468).all(1)]


# ------------------------------------------------------------------------------------------------ series
def runs(mask):
    """[(start, end)] of the True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def prepare(z, a):
    """Per-frame display data: face shown, landmarks in picture pixels, origin, depth, filtered gaze (display frame)."""
    meta = json.loads(str(z["meta"]))
    w, mirror = meta["src_w"], meta["mirror"]
    s, tx, ty = meta["sim"]
    f, cx, cy = meta["K"][0], meta["K"][2], meta["K"][3]
    t, n = z["t"], len(z["t"])
    flags = z["flags"].astype(int)
    lm = z["lm"].astype(np.float64)
    P = np.stack([(lm[:, :, 0] * 640 - 0.5 - tx) / s, (lm[:, :, 1] * 480 - 0.5 - ty) / s], 2)
    g = z["gaze"].astype(np.float64)
    hx = z["head_R"].astype(np.float64).reshape(n, 3, 3)[:, :, 0]          # the head's x axis in the camera frame
    if mirror:
        P[:, :, 0] = (w - 1) - P[:, :, 0]
        g[:, 0] = -g[:, 0]
    face = ((flags & FF_FACE) > 0) & (z["presence"] >= a.presence) & np.isfinite(P).all((1, 2))
    for i0, i1 in runs(face):                                              # false faces: short runs
        if i1 - i0 < a.min_run:
            face[i0:i1] = False
    gok = face & ((flags & FF_GAZE) > 0) & np.isfinite(g).all(1)
    for i0, i1 in runs(~face):                                             # short gaps inside a run: bridged
        if 0 < i0 and i1 < n and i1 - i0 <= a.bridge:
            for k in range(i0, i1):
                u = (k - (i0 - 1)) / (i1 - (i0 - 1))
                P[k] = (1 - u) * P[i0 - 1] + u * P[i1]
                hx[k] = (1 - u) * hx[i0 - 1] + u * hx[i1]
            face[i0:i1] = True

    # gaze: median, then a centred Gaussian, over valid frames of the same face run
    gm = np.full_like(g, np.nan)
    h = a.median // 2
    for i in np.flatnonzero(gok):
        j = np.arange(max(0, i - h), min(n, i + h + 1))
        j = j[gok[j]]
        v = np.median(g[j], 0)
        gm[i] = v / np.linalg.norm(v)
    gs = np.full_like(g, np.nan)
    run_id = np.cumsum(np.concatenate([[0], np.diff(face.astype(np.int8)) != 0]))
    for i in np.flatnonzero(face):
        j = np.flatnonzero(gok & (run_id == run_id[i]) & (np.abs(t - t[i]) <= max(3 * a.sigma, 1e-9)))
        if not len(j) or np.abs(t[j] - t[i]).min() > 0.12:                 # no gaze reading near this frame: none shown
            continue
        near = j[np.argmin(np.abs(j - i))]
        if a.sigma > 0:                                                    # time weight x direction weight: a real glance keeps its edge
            dev = np.degrees(np.arccos(np.clip(gm[j] @ gm[near], -1.0, 1.0)))
            wgt = np.exp(-0.5 * ((t[j] - t[i]) / a.sigma) ** 2) * np.exp(-0.5 * (dev / a.sigma_deg) ** 2)
        else:
            wgt = (j == near).astype(float)
        v = (gm[j] * wgt[:, None]).sum(0)
        gs[i] = v / np.linalg.norm(v)

    # origin between the eyes; depth from the eye span (foreshortened by the head's turn), smoothed: it only sizes the arrow
    org = 0.25 * (P[:, OUTER[0]] + P[:, OUTER[1]] + P[:, INNER[0]] + P[:, INNER[1]])
    span = np.linalg.norm(P[:, OUTER[0]] - P[:, OUTER[1]], axis=1)
    fore = np.sqrt(np.clip(1.0 - hx[:, 2] ** 2, 0.2, 1.0))
    fore[~np.isfinite(fore)] = 1.0
    Z = f * EYE_SPAN_MM * fore / np.maximum(span, 1.0)
    zmed = np.nanmedian(Z[face]) if face.any() else 500.0
    Z = np.clip(np.where(face, Z, zmed), 0.6 * zmed, 1.7 * zmed)
    Zs = Z.copy()
    for i in range(n):
        j = np.flatnonzero(face & (np.abs(t - t[i]) <= 0.45))
        if len(j):
            wgt = np.exp(-0.5 * ((t[j] - t[i]) / 0.15) ** 2)
            Zs[i] = (Z[j] * wgt).sum() / wgt.sum()
    # fade in and out at the ends of a run
    alpha = np.zeros(n)
    for i0, i1 in runs(face):
        k = np.arange(i0, i1)
        up = np.ones(len(k)) if i0 == 0 else (k - i0 + 1) / 3.0           # no fade at the clip's own ends
        down = np.ones(len(k)) if i1 == n else (i1 - k) / 3.0
        alpha[i0:i1] = np.clip(np.minimum(up, down), 0.0, 1.0)
    return dict(meta=meta, t=t, face=face, P=P, org=org, Z=Zs, span=span, gaze=gs, alpha=alpha, f=f, cx=cx, cy=cy,
                token=z["token_lm"].astype(int))


# ------------------------------------------------------------------------------------------------ mesh
def blend(roi, mask, rgb, alpha):
    m = (mask.astype(np.float32) * (alpha / 255.0))[:, :, None]
    roi[:] = (roi.astype(np.float32) * (1.0 - m) + np.asarray(rgb, np.float32) * m + 0.5).astype(np.uint8)


def draw_mesh(img, P, tess, cont, token, k, alpha):
    """Mesh lines, contour lines, the gaze heads' landmarks and the iris rings, on img (RGB) in place. k: size factor."""
    H, W = img.shape[:2]
    pad = 12
    x0, y0 = np.floor(P[:468].min(0)).astype(int) - pad
    x1, y1 = np.ceil(P[:468].max(0)).astype(int) + pad
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    roi = img[y0:y1, x0:x1]
    hh, ww = (y1 - y0) * SSM, (x1 - x0) * SSM
    Q = ((P - [x0, y0] + 0.5) * SSM - 0.5)
    Qi = np.round(Q * 16).astype(np.int32)                                # 4 fractional bits

    def layer(draw, rgb, a):
        m = np.zeros((hh, ww), np.uint8)
        draw(m)
        blend(roi, cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), rgb, a * alpha)

    def lines(conn, thick):
        def d(m):
            cv2.polylines(m, [Qi[c].reshape(-1, 1, 2) for c in conn], False, 255, thick, cv2.LINE_AA, 4)
        return d

    def dots(idx, r):
        def d(m):
            for i in idx:
                cv2.circle(m, (int(Qi[i, 0]), int(Qi[i, 1])), int(round(r * SSM * 16)), 255, -1, cv2.LINE_AA, 4)
        return d

    def rings(m):
        for c, *ring in IRIS:
            r = float(np.mean(np.linalg.norm(Q[list(ring)] - Q[c], axis=1)))
            cv2.circle(m, (int(Qi[c, 0]), int(Qi[c, 1])), int(round(r * 16)), 255, max(1, int(round(1.4 * k * SSM))), cv2.LINE_AA, 4)

    tok = set(int(i) for i in token)
    rest = [i for i in range(468) if i not in tok]
    layer(dots(token, 2.6 * k + 1.2), (0, 0, 0), 0.30)                     # a dark rim so the marks hold on bright skin
    layer(lines(tess, max(1, int(round(0.6 * k * SSM)))), MESH_RGB, 0.30)
    layer(lines(cont, max(1, int(round(1.0 * k * SSM)))), MESH_RGB, 0.62)
    layer(dots(rest, 1.25 * k), MESH_RGB, 0.80)
    layer(dots([i for i in token if i < 468], 2.5 * k), TOKEN_RGB, 0.97)
    layer(rings, IRIS_RGB, 0.95)
    layer(dots([IRIS[0][0], IRIS[1][0]], 2.2 * k), IRIS_RGB, 1.0)


# ------------------------------------------------------------------------------------------------ arrow
def arrow_mesh(p0, d, length, r_shaft, r_head, l_head, r_ball, seg=40):
    """Faces of the arrow in camera space: list of (vertices (m, 3), normal (3,), u) with u the place along the arrow (0-1)."""
    d = d / np.linalg.norm(d)
    ref = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    ang = np.linspace(0, 2 * math.pi, seg + 1)
    ring = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2            # unit radial directions
    a0, a1, a2 = p0, p0 + d * (length - l_head), p0 + d * length
    faces = []
    for i in range(seg):
        nm = ring[i] + ring[i + 1]
        nm /= np.linalg.norm(nm)
        faces.append((np.array([a0 + r_shaft * ring[i], a0 + r_shaft * ring[i + 1], a1 + r_shaft * ring[i + 1], a1 + r_shaft * ring[i]]),
                      nm, 0.5 * (length - l_head) / length))
        cn = nm * l_head + d * r_head                                      # cone side normal
        faces.append((np.array([a1 + r_head * ring[i], a1 + r_head * ring[i + 1], a2]), cn / np.linalg.norm(cn), 1.0))
        faces.append((np.array([a1, a1 + r_head * ring[i + 1], a1 + r_head * ring[i]]), -d, 0.85))   # the cone's back
    nlat, nlon = 10, 20                                                    # the ball at the origin
    for i in range(nlat):
        t0, t1 = math.pi * i / nlat, math.pi * (i + 1) / nlat
        for j in range(nlon):
            q0, q1 = 2 * math.pi * j / nlon, 2 * math.pi * (j + 1) / nlon

            def sp(tt, qq):
                return np.array([math.sin(tt) * math.cos(qq), math.sin(tt) * math.sin(qq), math.cos(tt)])
            v = np.array([sp(t0, q0), sp(t0, q1), sp(t1, q1), sp(t1, q0)])
            nm = v.mean(0)
            faces.append((p0 + r_ball * v, nm / np.linalg.norm(nm), 0.0))
    return faces


def draw_arrow(img, p0, d, f, cx, cy, size, alpha):
    """The shaded arrow on img (RGB) in place. p0: origin in camera space (mm); d: unit gaze; size: scale of the solid (mm)."""
    H, W = img.shape[:2]
    faces = arrow_mesh(p0, d, 1.45 * size, 0.050 * size, 0.125 * size, 0.40 * size, 0.085 * size)
    polys = []
    for v, nm, u in faces:
        if (v[:, 2] < 20.0).any():
            continue
        c = v.mean(0)
        view = -c / np.linalg.norm(c)
        if nm @ view <= 0.0:                                               # faces turned away are hidden by the solid itself
            continue
        diff = max(0.0, float(nm @ LIGHT))
        hv = LIGHT + view
        spec = max(0.0, float(nm @ (hv / np.linalg.norm(hv)))) ** 28
        rim = (1.0 - float(nm @ view)) ** 2
        base = ARROW_BASE + (ARROW_TIP - ARROW_BASE) * u
        rgb = np.clip(base * (0.34 + 0.72 * diff) * (1.0 - 0.30 * rim) + 255.0 * 0.50 * spec, 0, 255)
        polys.append((float(np.linalg.norm(c)), np.stack([f * v[:, 0] / v[:, 2] + cx, f * v[:, 1] / v[:, 2] + cy], 1), rgb))
    if not polys:
        return
    allp = np.concatenate([p for _, p, _ in polys])
    pad = 14
    x0, y0 = np.floor(allp.min(0)).astype(int) - pad
    x1, y1 = np.ceil(allp.max(0)).astype(int) + pad
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    hh, ww = (y1 - y0) * SS, (x1 - x0) * SS
    col = np.zeros((hh, ww, 3), np.uint8)
    msk = np.zeros((hh, ww), np.uint8)
    for _, p, rgb in sorted(polys, key=lambda q: -q[0]):                   # far faces first
        q = np.round(((p - [x0, y0] + 0.5) * SS - 0.5) * 8).astype(np.int32)
        cv2.fillConvexPoly(col, q, tuple(int(c) for c in rgb), cv2.LINE_8, 3)
        cv2.fillConvexPoly(msk, q, 255, cv2.LINE_8, 3)
    size1 = (x1 - x0, y1 - y0)
    m1 = cv2.resize(msk, size1, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    c1 = cv2.resize(col, size1, interpolation=cv2.INTER_AREA).astype(np.float32)
    roi = img[y0:y1, x0:x1].astype(np.float32)
    shadow = cv2.GaussianBlur(cv2.dilate(m1, np.ones((5, 5), np.uint8)), (0, 0), 3.0)   # a soft dark edge under the solid
    roi *= (1.0 - 0.55 * alpha * np.clip(shadow, 0, 1))[:, :, None]
    cov = np.maximum(m1, 1e-6)[:, :, None]
    roi = roi * (1.0 - alpha * m1[:, :, None]) + (c1 / cov) * (alpha * m1[:, :, None])
    img[y0:y1, x0:x1] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ text
class Readout:
    """'Gaze   yaw +12.3 deg   pitch -4.5 deg' on a dark plate, bottom right; the numbers sit in fixed boxes."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        px = round(H * 0.040)
        self.fl, self.fn = ImageFont.truetype(FONT, px), ImageFont.truetype(FONT_B, px)
        self.px = px
        self.numw = int(self.fn.getlength("−88.8°"))
        self.parts = [("Gaze", self.fl, None), ("yaw", self.fl, 0), ("pitch", self.fl, 1)]
        self.cache = {}

    def image(self, yaw, pitch):
        key = None if yaw is None else (round(yaw, 1), round(pitch, 1))
        if key in self.cache:
            return self.cache[key]
        gap, pad = round(self.px * 0.55), round(self.px * 0.50)
        lw = [int(self.fl.getlength(s)) for s, _, _ in self.parts]
        w = pad * 2 + lw[0] + gap + lw[1] + gap // 2 + self.numw + gap + lw[2] + gap // 2 + self.numw
        h = pad * 2 + round(self.px * 1.05)
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        dr.rounded_rectangle([0, 0, w - 1, h - 1], radius=round(self.px * 0.35), fill=(0, 0, 0, 150))
        x, y = pad, pad - round(self.px * 0.08)
        dr.text((x, y), "Gaze", font=self.fl, fill=(200, 210, 220, 255))
        x += lw[0] + gap
        for (lab, _, k), wl in zip(self.parts[1:], lw[1:]):
            dr.text((x, y), lab, font=self.fl, fill=(200, 210, 220, 255))
            x += wl + gap // 2
            if key is None:
                s = "—"
            else:
                v = key[k] + 0.0                                           # no "-0.0"
                s = ("+" if v >= 0 else "−") + f"{abs(v):.1f}°"
            dr.text((x + self.numw - int(self.fn.getlength(s)), y), s, font=self.fn, fill=(255, 255, 255, 255))
            x += self.numw + gap
        arr = np.asarray(im, np.float32)
        self.cache[key] = arr
        if len(self.cache) > 4096:
            self.cache.clear()
        return arr

    def draw(self, img, yaw, pitch):
        arr = self.image(yaw, pitch)
        h, w = arr.shape[:2]
        m = round(self.H * 0.035)
        y0, x0 = self.H - m - h, self.W - m - w
        a = arr[:, :, 3:4] / 255.0
        roi = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
        img[y0:y0 + h, x0:x0 + w] = (roi * (1 - a) + arr[:, :, :3] * a + 0.5).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ video
def frames(path, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "fatal", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
    finally:
        p.stdout.close()
        p.wait()


def angles(g, ray=None):
    """Yaw and pitch of g in degrees; with ray, in the ray frame (Rn(ray) g, a1_ceiling.ray_rotation)."""
    if ray is not None:
        a = ray / np.linalg.norm(ray)
        vx = np.array([[0.0, 0.0, -a[0]], [0.0, 0.0, -a[1]], [a[0], a[1], 0.0]])
        g = (np.eye(3) + vx + vx @ vx / (1.0 + a[2])) @ g
    return math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.asin(max(-1.0, min(1.0, -g[1]))))


def annotate(img, D, i, tess, cont, readout, a):
    """Frame i's overlay on img (RGB), in place."""
    yaw = pitch = None
    if D["face"][i]:
        al = float(D["alpha"][i])
        k = float(np.clip(D["span"][i] / 190.0, 0.75, 1.7)) if np.isfinite(D["span"][i]) else 1.0
        if not a.no_mesh:
            draw_mesh(img, D["P"][i], tess, cont, D["token"], k, al)
        g = D["gaze"][i]
        if np.isfinite(g).all():
            Z = float(D["Z"][i])
            p0 = Z * np.array([(D["org"][i, 0] - D["cx"]) / D["f"], (D["org"][i, 1] - D["cy"]) / D["f"], 1.0])
            draw_arrow(img, p0, g, D["f"], D["cx"], D["cy"], a.arrow_mm, al)
            yaw, pitch = angles(g, p0 if a.angles == "lens" else None)
    readout.draw(img, yaw, pitch)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--npz", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma", type=float, default=0.12, help="time weight of the shown gaze, seconds (0: no filter)")
    ap.add_argument("--sigma-deg", type=float, default=8.0, help="direction weight of the shown gaze, degrees")
    ap.add_argument("--median", type=int, default=5, help="median of the shown gaze, frames (1: none)")
    ap.add_argument("--presence", type=float, default=0.5)
    ap.add_argument("--min-run", type=int, default=5)
    ap.add_argument("--bridge", type=int, default=2)
    ap.add_argument("--arrow-mm", type=float, default=95.0, help="size of the arrow solid (its length is 1.45 x this)")
    ap.add_argument("--angles", choices=("lens", "camera"), default="lens", help="lens: 0 / 0 = a look into the lens; camera: the FRAME's frame")
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--stills", default="", help="comma list of frame numbers: write PNGs next to --out instead of the video")
    ap.add_argument("--crf", type=int, default=16)
    a = ap.parse_args()
    z = np.load(a.npz, allow_pickle=False)
    D = prepare(z, a)
    W, H = D["meta"]["src_w"], D["meta"]["src_h"]
    tess, cont = connections()
    readout = Readout(W, H)
    t, n = D["t"], len(D["t"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.stills:
        want = set(int(x) for x in a.stills.split(","))
        for i, img in enumerate(frames(a.clip, W, H)):
            if i in want:
                annotate(img, D, i, tess, cont, readout, a)
                cv2.imwrite(str(out.with_name(f"{out.stem}_{i:04d}.png")), img[:, :, ::-1])
        return
    # frame times: each step is taken as the nearest standard rate; a clip whose rate changes (a phone drops to 24 fps in low
    # light) keeps its own times through setpts, one linear piece per run of equal steps
    rates = (24, 25, 30, 50, 60)
    cls = [min(rates, key=lambda r: abs(1.0 / max(x, 1e-6) - r)) for x in np.diff(t)] or [30]
    segs, t0 = [], 0.0                                                      # (first frame, its time, rate)
    for i, r in enumerate(cls + cls[-1:]):
        if not segs or segs[-1][2] != r:
            segs.append((i, t0, r))
        t0 += 1.0 / r
    if len(segs) > 12:                                                      # an irregular clip: constant rate, newest frame per tick
        segs = [(0, 0.0, max(cls))]
        ticks = np.arange(0, int(math.floor((t[-1] - t[0]) * max(cls) + 1.0 + 1e-6)))
        src = np.clip(np.searchsorted(t - t[0], ticks / max(cls) + 1e-4, "right") - 1, 0, n - 1)
    else:
        src = np.arange(n)
    expr = f"{segs[-1][1]:.6f}+(N-{segs[-1][0]})/{segs[-1][2]}"
    for (i0, ts, r), nxt in zip(segs[-2::-1], segs[:0:-1]):
        expr = f"if(lt(N,{nxt[0]}),{ts:.6f}+(N-{i0})/{r},{expr})"
    fps = segs[0][2]
    timing = ["-r", str(fps)] if len(segs) == 1 else ["-fps_mode", "vfr", "-enc_time_base", "1/600", "-video_track_timescale", "600"]
    vf = ("" if len(segs) == 1 else f"settb=1/600,setpts='({expr})/TB',") + "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
         "-i", str(a.clip), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy", "-vf", vf, *timing,
         "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf),
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    pos = 0
    for i, img in enumerate(frames(a.clip, W, H)):
        if i >= n:
            break
        annotate(img, D, i, tess, cont, readout, a)
        buf = img.tobytes()
        while pos < len(src) and src[pos] == i:
            enc.stdin.write(buf)
            pos += 1
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit(f"{out}: the encoder failed")
    g = D["gaze"]
    print(json.dumps(dict(out=str(out), frames=n, written=int(pos), rates=[r for _, _, r in segs], face_shown=int(D["face"].sum()),
                          gaze_shown=int(np.isfinite(g).all(1).sum()))), flush=True)


if __name__ == "__main__":
    main()
