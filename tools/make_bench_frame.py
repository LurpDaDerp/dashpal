#!/usr/bin/env python3
"""A VGA RGB565 (big-endian, as esp32-camera delivers it) test frame with a face at the mount's
size, for the firmware's "replay" command (the pipeline processes it instead of the camera image):
an LBW driver frame (a held-out subject) shrunk so the tracking ROI is --roi-px wide, centred in a
640 x 480 canvas.  Writes firmware/xiao_esp32s3_sense/models/bench_face.rgb565 (+ a .png preview).

    python tools/make_bench_frame.py [--session Subject03_1_data] [--roi-px 270]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dms import compact_pipeline as cp  # noqa: E402

LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")
TEACHER = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/module1/lbw_dense_mesh15_track.npz")


def main() -> int:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="Subject03_1_data")
    ap.add_argument("--index", type=int, default=200, help="frame index within the session")
    ap.add_argument("--roi-px", type=float, default=270.0)
    ap.add_argument("--out", type=Path, default=ROOT / "firmware/xiao_esp32s3_sense/models/bench_face.rgb565")
    args = ap.parse_args()
    z = np.load(TEACHER)
    rows = np.flatnonzero((z["session_ids"] == args.session) & z["detected"])
    r = rows[np.argsort(z["frame_ids"][rows])][args.index]
    lm = z["landmarks"][r].astype(np.float64)
    img = cv2.cvtColor(cv2.imread(str(LBW / args.session / "face_ims" / f"{int(z['frame_ids'][r]):08d}_face.png")), cv2.COLOR_BGR2RGB)
    f = args.roi_px / cp.face_rect(lm, 800, 800).w
    small = cv2.resize(img, (round(800 * f), round(800 * f)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((480, 640, 3), np.uint8)
    h, w = small.shape[:2]
    cx, cy = lm[:, 0].mean() * w, lm[:, 1].mean() * h          # the face centre in the shrunk image
    ox, oy = int(round(320 - cx)), int(round(240 - cy))
    ys, xs = max(0, oy), max(0, ox)
    ye, xe = min(480, oy + h), min(640, ox + w)
    canvas[ys:ye, xs:xe] = small[ys - oy:ye - oy, xs - ox:xe - ox]
    q = canvas.astype(np.uint16)
    v = ((q[..., 0] & 0xF8) << 8) | ((q[..., 1] & 0xFC) << 3) | (q[..., 2] >> 3)
    raw = np.stack([(v >> 8).astype(np.uint8), (v & 0xFF).astype(np.uint8)], axis=-1)
    args.out.write_bytes(raw.tobytes())
    cv2.imwrite(str(args.out.with_suffix(".png")), cv2.cvtColor(cp.rgb565_be_to_rgb(raw), cv2.COLOR_RGB2BGR))
    print(f"{args.out}: {raw.nbytes} bytes ({args.session} frame {int(z['frame_ids'][r])}, ROI {args.roi_px:.0f} px)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
