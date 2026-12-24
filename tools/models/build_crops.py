#!/usr/bin/env python3
"""Build the calibration and held-out face crops for track T1 with the float MediaPipe front end
(mpfront.py): 256x256 landmark crops (uint8, detector ROI, exactly the crop the WE2 makes) and the
128x128 letterboxed detector inputs (uint8).

Sources (read-only):
  * Look Both Ways (LBW) face_ims frames, /home/lurpd/DevelopmentWSL2/Datasets/lbw/train:
    subjects 01-20 -> calibration, subjects 21-28 -> held-out.
  * 100-Driver, /mnt/c/gaze-datasets/deploy/100driver (index: gaze-deploy cache/records/100driver_index.npz,
    built by gaze-deploy data/index_100driver.py), Day and Night (near-infrared) frames of Cam1, Cam2
    and Cam4, all 22 classes: persons P001-P070 -> calibration, P071-P100 -> held-out. Frames are
    resized to 640 px wide first (the WE2 camera gives 640x480) .

    build_crops.py --out build_models_probe/t1/data
Writes crops_calib.npz and crops_heldout.npz: mesh_u8 (N,256,256,3), det_u8 (N,128,128,3),
src ('lbw' | 'd100'), tod ('day' | 'night'), person, path, roi (N,5), det_score.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import mpfront as F  # noqa: E402

LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")
D100 = Path("/mnt/c/gaze-datasets/deploy/100driver")
D100_INDEX = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/records/100driver_index.npz")
PLAN = {  # split -> (lbw frames, d100 day, d100 night)
    "calib": (400, 300, 400),
    "heldout": (160, 160, 240),
}


def lbw_frames(split: str, n: int, rng) -> list:
    subs = [f"Subject{k:02d}" for k in (range(1, 21) if split == "calib" else range(21, 29))]
    sess = sorted(p for p in LBW.iterdir() if p.name.split("_")[0] in subs)
    per = max(1, n // len(sess) + 1)
    out = []
    for s in sess:
        fr = sorted((s / "face_ims").glob("*_face.png"))
        if not fr:
            continue
        for k in rng.choice(len(fr), min(per, len(fr)), replace=False):
            out.append(("lbw", "day", s.name.split("_")[0], str(fr[k])))
    rng.shuffle(out)
    return out[:n]


def d100_frames(split: str, tod: str, n: int, rng) -> list:
    z = np.load(D100_INDEX)
    pn = np.array([int(p[1:]) for p in z["person"]])
    keep = (z["tod"] == ("Day" if tod == "day" else "Night")) & np.isin(z["cam"], ["Cam1", "Cam2", "Cam4"])
    keep &= (pn <= 70) if split == "calib" else (pn >= 71)
    idx = np.flatnonzero(keep)
    pick = rng.choice(idx, min(len(idx), n * 3), replace=False)
    return [("d100", tod, str(z["person"][i]), str(D100 / z["path"][i])) for i in pick]


def load_rgb(path: str, src: str):
    import cv2
    im = cv2.imread(path)
    if im is None:
        return None
    if src == "d100" and im.shape[1] > 640:
        h = int(round(im.shape[0] * 640 / im.shape[1]))
        im = cv2.resize(im, (640, h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def build(split: str, out: Path, seed: int) -> dict:
    rng = np.random.default_rng(seed + (0 if split == "calib" else 1000))
    dbytes, lbytes = F.task_models()
    det, mesh = F.TFLiteRunner(dbytes, "det"), F.TFLiteRunner(lbytes, "mesh")
    n_lbw, n_day, n_night = PLAN[split]
    jobs = [("lbw", lbw_frames(split, n_lbw, rng), n_lbw), ("day", d100_frames(split, "day", n_day, rng), n_day),
            ("night", d100_frames(split, "night", n_night, rng), n_night)]
    rows = {k: [] for k in ("mesh_u8", "det_u8", "src", "tod", "person", "path", "roi", "det_score", "presence")}
    stats = {}
    for name, frames, want in jobs:
        got = tried = 0
        for src, tod, person, path in frames:
            if got >= want:
                break
            tried += 1
            rgb = load_rgb(path, src)
            if rgb is None:
                continue
            faces, x = F.detect(rgb, det)
            if not faces:
                continue
            H, W = rgb.shape[:2]
            s, box, kps, roi = max(faces, key=lambda f: (f[1][2] - f[1][0]) * (f[1][3] - f[1][1]))
            c, lt, lm, pr = F.landmarks(rgb, roi, mesh)
            if pr < 0.5:
                continue
            rows["mesh_u8"].append(np.clip(np.round(c), 0, 255).astype(np.uint8))
            rows["det_u8"].append(np.clip(np.round(x), 0, 255).astype(np.uint8))
            rows["src"].append(src); rows["tod"].append(tod); rows["person"].append(person); rows["path"].append(path)
            rows["roi"].append(np.array(roi, np.float64)); rows["det_score"].append(s); rows["presence"].append(pr)
            got += 1
        stats[name] = {"kept": got, "tried": tried}
        print(split, name, stats[name], flush=True)
    arrs = {k: np.asarray(v) for k, v in rows.items()}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"crops_{split}.npz", **arrs)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=C.WORK / "data")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--split", nargs="+", default=["calib", "heldout"])
    a = ap.parse_args()
    res = {s: build(s, a.out, a.seed) for s in a.split}
    C.write_json(a.out / "crops_stats.json", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
