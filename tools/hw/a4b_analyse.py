"""Addendum 4B board session analysis (build_orch/BOARD_SESSION_A4B.md): the static-scene captures of build_hw/a4b/ (twin_rec
snaps, written by the session driver) -> noise, readout model and relative sharpness, as JSON. PC only; the frames never leave
this machine and are not plotted.

    .venv/bin/python tools/hw/a4b_analyse.py --dir build_hw/a4b --out tools/models/gaze/results/a4/a4b_board.json

Stacks: s5_m<mode>raw_aec<lim>_<i>.npz (32 frames each, the same field: Mode 1 the central 320 x 240 of 640 x 480, Mode 2 the
central 640 x 480 of 1280 x 960). Readout: s4_m1_y_* / s4_m2_y_* (pipeline Y, 640 x 480).
- Motion / drift: per 16 x 16 block, the temporal std of the block mean against the pixel-level temporal noise / 16; blocks
  above 3x that, or with a first-4 to last-4 step above 2x that, are masked as moving. The frame-mean trend is removed per
  frame before any variance (a light drift moves every pixel together).
- Noise: per Bayer channel, unclipped pixels (mean <= 245, none of the frames at 0 or 255) binned by temporal mean; median
  temporal variance against mean, line fit var = K * mean + r2 (K = DN per electron at that gain, sqrt(r2) = read noise DN,
  sqrt(r2) / K = read noise in electrons). The black level is not known on this path; the fit absorbs it only if it is small.
- Readout model (arm ii on the real sensor): Mode 2 RAW samples the field at twice Mode 1's pitch. Two models of the real
  Mode 1 RAW stack mean from the Mode 2 stack mean: 'skip' (every other Bayer quad of Mode 2, four phases) and 'bin' (the
  2 x 2 mean of same-colour Mode 2 pixels). Each is compared with real Mode 1 after a per-channel linear fit (gain, offset;
  the modes ran at different exposure and gain) on pixels unclipped in both, best of +-2 quad shifts.
- Sharpness (relative, not a calibrated PSF): pipeline Y of both modes: gradient p99 / p99.9 and the share of spectral
  energy above half Nyquist.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np


def load_stack(d: Path, pat: str) -> np.ndarray:
    fs = sorted(glob.glob(str(d / pat)))
    return np.stack([np.load(f)["img"] for f in fs]).astype(np.float32)


def detrend(st: np.ndarray) -> np.ndarray:
    t = st.reshape(st.shape[0], -1).mean(1)
    return st - (t - t.mean())[:, None, None]


def motion_mask(st: np.ndarray, blk: int = 16) -> tuple[np.ndarray, dict]:
    n, h, w = st.shape
    trend = st.reshape(n, -1).mean(1)
    sd = detrend(st)
    sig_px = float(np.median(sd.std(0)))
    hb, wb = h // blk, w // blk
    bm = sd[:, :hb * blk, :wb * blk].reshape(n, hb, blk, wb, blk).mean((2, 4))
    lim = 3 * sig_px / blk
    bad = (bm.std(0) > lim) | (np.abs(bm[-4:].mean(0) - bm[:4].mean(0)) > 2 * lim)
    m = np.ones((h, w), bool)
    m[:hb * blk, :wb * blk] = ~np.repeat(np.repeat(bad, blk, 0), blk, 1)
    return m, dict(masked_share=float(bad.mean()), trend_rel=float((trend[-4:].mean() - trend[:4].mean()) / max(trend.mean(), 1e-6)),
                   pixel_temporal_sigma_median=sig_px)


def ptc(st: np.ndarray, mask: np.ndarray) -> dict:
    clip = (st <= 0).any(0) | (st >= 255).any(0)
    sd = detrend(st)
    mu, var = sd.mean(0), sd.var(0, ddof=1)
    out = {}
    for name, (i, j) in dict(c00=(0, 0), c01=(0, 1), c10=(1, 0), c11=(1, 1)).items():
        sel = mask[i::2, j::2] & ~clip[i::2, j::2] & (mu[i::2, j::2] <= 245)
        m, v = mu[i::2, j::2][sel], var[i::2, j::2][sel]
        if m.size < 200:
            out[name] = dict(n=int(m.size))
            continue
        edges = np.unique(np.percentile(m, np.linspace(0, 100, 21)))
        idx = np.clip(np.digitize(m, edges) - 1, 0, len(edges) - 2)
        ks = [k for k in range(len(edges) - 1) if (idx == k).sum() > 20]
        bm = np.array([m[idx == k].mean() for k in ks])
        bv = np.array([np.median(v[idx == k]) for k in ks])
        K, r2 = np.polyfit(bm, bv, 1) if len(bm) >= 3 else (np.nan, np.nan)
        out[name] = dict(n=int(m.size), mean_p5_p95=[float(np.percentile(m, 5)), float(np.percentile(m, 95))],
                         K_dn_per_e=float(K), read_dn=float(np.sqrt(max(r2, 0))),
                         read_e=float(np.sqrt(max(r2, 0)) / K) if K > 0 else None,
                         bins=[[round(float(a), 1), round(float(b), 2)] for a, b in zip(bm, bv)])
    return dict(clipped_share=float(clip.mean()), channels=out)


def fit_rms(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    ok = (a < 245) & (a > 2) & (b < 245) & (b > 2)
    r2s, n = 0.0, 0
    for i in (0, 1):
        for j in (0, 1):
            o = ok[i::2, j::2]
            x, y = a[i::2, j::2][o], b[i::2, j::2][o]
            if x.size < 100:
                continue
            g, c0 = np.polyfit(x, y, 1)
            r = y - (g * x + c0)
            r2s += float((r ** 2).sum())
            n += r.size
    return (float(np.sqrt(r2s / n)) if n else float("inf")), n


def readout(m1: np.ndarray, m2: np.ndarray) -> dict:
    """m1: Mode 1 stack mean of the field (240 x 320); m2: Mode 2 stack mean of the same field (480 x 640)."""
    h1, w1 = m1.shape
    syns = {}
    for py in (0, 1):
        for px in (0, 1):
            s = np.zeros((h1, w1), np.float32)
            for i in (0, 1):
                for j in (0, 1):
                    s[i::2, j::2] = m2[2 * py + i::4, 2 * px + j::4][:h1 // 2, :w1 // 2]
            syns[f"skip{py}{px}"] = s
    s = np.zeros((h1, w1), np.float32)
    for i in (0, 1):
        for j in (0, 1):
            s[i::2, j::2] = m2[i::2, j::2].reshape(h1 // 2, 2, w1 // 2, 2).mean((1, 3))
    syns["bin"] = s
    res = {}
    for name, syn in syns.items():
        best = None
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                rms, n = fit_rms(np.roll(syn, (2 * dy, 2 * dx), (0, 1))[8:-8, 8:-8], m1[8:-8, 8:-8])
                if best is None or rms < best["rms"]:
                    best = dict(rms=rms, shift_quads=[dy, dx], n=n)
        res[name] = best
    sk = min((v["rms"], k) for k, v in res.items() if k.startswith("skip"))
    res["best_skip"] = sk[1]
    return res


def sharp(y: np.ndarray) -> dict:
    y = y.astype(np.float32)
    g = np.hypot(np.diff(y, axis=1)[:-1], np.diff(y, axis=0)[:, :-1])
    f = np.abs(np.fft.rfft2(y - y.mean())) ** 2
    fy = np.abs(np.fft.fftfreq(y.shape[0]))[:, None]
    fx = np.fft.rfftfreq(y.shape[1])[None, :]
    hi = np.maximum(fy, fx) > 0.25
    return dict(grad_p99=float(np.percentile(g, 99)), grad_p999=float(np.percentile(g, 99.9)),
                hf_share=float(f[hi].sum() / max(f.sum(), 1e-9)), mean=float(y.mean()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="build_hw/a4b")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    out: dict = dict(stacks={}, readout={})
    means = {}
    names = sorted(set(re.sub(r"_\d\d\.npz$", "", Path(p).name) for p in glob.glob(str(d / "s5_m*raw_aec*_??.npz"))))
    for f in names:
        st = load_stack(d, f + "_??.npz")
        mask, mo = motion_mask(st)
        out["stacks"][f] = dict(frames=int(st.shape[0]), shape=list(st.shape[1:]), motion=mo, ptc=ptc(st, mask),
                                signal_p1_p99=[float(np.percentile(st.mean(0), 1)), float(np.percentile(st.mean(0), 99))])
        means[f] = st.mean(0)
        ch = out["stacks"][f]["ptc"]["channels"]
        print(f, mo, {k: (round(v.get("K_dn_per_e", np.nan), 3), round(v.get("read_dn", np.nan), 2)) for k, v in ch.items()})
    m1k = [k for k in means if k.startswith("s5_m1raw")]
    m1 = np.mean([means[k] for k in m1k], 0) if m1k else None   # Mode 1's three stacks ran at one setting: pooled
    for k2 in [k for k in means if k.startswith("s5_m2raw")]:
        if m1 is not None:
            out["readout"][k2] = r = readout(m1, means[k2])
            print("readout vs", k2, {k: (v if isinstance(v, str) else round(v["rms"], 3)) for k, v in r.items()})
    y1 = load_stack(d, "s4_m1_y_?.npz").mean(0)
    y2 = load_stack(d, "s4_m2_y_?.npz").mean(0)
    out["sharpness_y"] = dict(mode1=sharp(y1), mode2=sharp(y2), mode2_clipped_share=float((y2 >= 255).mean()))
    print("sharpness", out["sharpness_y"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
