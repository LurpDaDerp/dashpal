#!/usr/bin/env python3
"""Track T11 part (b): quantised against float gaze deviation scorecard at real mount face sizes, with one-stage ablations.

  .venv/bin/python -B tools/we2/quant_scorecard.py [--jobs 14] [--iods 45,65,90] [--out tools/we2/results/quant_scorecard.json]

Data (tools/we2/mount_data.py; people held out of track T1's calibration and in gaze-deploy's tune split, never its sealed
split): 100-Driver recordings (Cam1, Cam2; day and near-infrared night; 7.5 Hz stored frames) with their C1_Drive_Safe clip
and whichever of C9_Look_Left, C10_Look_Right, C11_Look_Up, C12_Look_Down exist, and LBW sessions of subjects 21-27 (up to 150
stored frames at most 0.4 s apart, time from the 15 Hz frame index). Every recording is rendered at each IOD in --iods (the outer-eye-corner distance the
Seeed OV5647-62 lens gives at about 1.0, 0.7 and 0.5 m; T11.md section 2), with one fixed camera placement per recording,
then goes through I420 and back (the WE2's colour path) unless the pipeline says RGB.

Landmark sets (front end: colour path, detector, landmark model, ROI mode; tools/we2/frontend_ref.py):
  L_rgb_ff_zoom  RGB, float detector, float mesh, face window (T11)       L_yuv_ff_zoom  the same through I420
  L_yuv_qf_zoom  int16 detector, float mesh                               L_yuv_fq_zoom  float detector, a16w8 mesh
  L_yuv_qq_zoom  int16 detector, a16w8 mesh (the device front end)        L_rgb_qq_zoom  the same without I420
  L_yuv_qq_full  device, T10's full-frame detector only                   L_yuv_qq_track device, MediaPipe VIDEO tracking
  L_yuv_ff_full  float, full-frame detector only
Gaze: F = gaze-deploy's float DriverMonitor.inputs() (control_s0; read-only subprocess), Q = T2's int16 graphs with cside
(tools/we2/gaze_ref.py). Pipelines = landmark set + gaze; REF = L_rgb_ff_zoom + F (gaze-deploy's float pipeline on these
frames), DEV = L_yuv_qq_zoom + Q (the device). Ablations swap one stage at a time, from DEV towards float and from the
float pipeline towards the device.

Deviation: yaw and pitch of the camera-frame gaze (yaw > 0 = towards image right, which is the driver's left in a camera
that does not mirror; pitch > 0 = up), minus a centre each pipeline learns from its own output, as the engine does: the
median over the recording's C1_Drive_Safe clip (100-Driver) or over the sequence (LBW). Per direction (right, left, up,
down) the slope of a pipeline's deviations on REF's over the frames where REF deviates that way by more than 1 degree:
geometric mean of the forward and reverse least-squares slopes and total least squares (symmetric; T10 section 6), with a
95 % interval from a bootstrap over people. Spread: ratio of the standard deviations per axis.

Deviation-detection agreement: the engine's zone in model degrees (dms config: max(gain x 30, 3 x noise) = 20.76 right
and left, 12.36 up, 13.62 down, elliptical, 10 % hysteresis), on each pipeline's own deviations; per clip (100-Driver)
or per sequence (LBW) the longest stretch outside the zone, on-road blips shorter than 0.3 s ignored; a clip is flagged
when it reaches 3.0 s (100-Driver timing assumes 7.5 Hz, gaze-deploy PROTOCOL.md). Agreement = clips flagged by both,
by REF only, by the pipeline only.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "we2"))

import numpy as np  # noqa: E402

import frontend_ref as FR  # noqa: E402
import gaze_ref as G  # noqa: E402
import mount_data as D  # noqa: E402

W, H = D.W, D.H
WORK = ROOT / "build_we2app" / "t11" / "scorecard"
LANDMARK_SETS = {  # name: (colour, detector, mesh, mode)
    "L_rgb_ff_zoom": ("rgb", "f", "f", "zoom"),
    "L_yuv_ff_zoom": ("yuv", "f", "f", "zoom"),
    "L_yuv_qf_zoom": ("yuv", "q", "f", "zoom"),
    "L_yuv_fq_zoom": ("yuv", "f", "q", "zoom"),
    "L_yuv_qq_zoom": ("yuv", "q", "q", "zoom"),
    "L_rgb_qq_zoom": ("rgb", "q", "q", "zoom"),
    "L_yuv_qq_full": ("yuv", "q", "q", "full"),
    "L_yuv_qq_track": ("yuv", "q", "q", "track"),
    "L_yuv_ff_full": ("yuv", "f", "f", "full"),
}
PIPELINES = {  # name: (landmark set, gaze), with what the comparison isolates
    "REF": ("L_rgb_ff_zoom", "F"),            # gaze-deploy's float pipeline on these frames
    "F_yuv": ("L_yuv_ff_zoom", "F"),          # + I420 colour path
    "F_qdet": ("L_yuv_qf_zoom", "F"),         # + int16 detector (from F_yuv)
    "F_qmesh": ("L_yuv_fq_zoom", "F"),        # + a16w8 mesh (from F_yuv)
    "F_qgaze": ("L_yuv_ff_zoom", "Q"),        # + int16 gaze graphs (from F_yuv)
    "DEV": ("L_yuv_qq_zoom", "Q"),            # the device: everything quantised, I420, face window
    "DEV_fdet": ("L_yuv_fq_zoom", "Q"),       # device with the float detector
    "DEV_fmesh": ("L_yuv_qf_zoom", "Q"),      # device with the float mesh
    "DEV_fgaze": ("L_yuv_qq_zoom", "F"),      # device with the float gaze model
    "DEV_rgb": ("L_rgb_qq_zoom", "Q"),        # device without the I420 colour path
    "DEV_full": ("L_yuv_qq_full", "Q"),       # device with T10's full-frame detector only
    "DEV_track": ("L_yuv_qq_track", "Q"),     # device with MediaPipe tracking ROIs
    "F_full": ("L_yuv_ff_full", "F"),         # float, T10's full-frame detector only
}
BOUNDS = (20.76, 20.76, 12.36, 13.62)   # right (+yaw), left, up, down: dms/config_default.json decision (true mode)
HYST = 0.1
_N = {}


def nets(kind):
    if kind not in _N:
        from tests import mpgraph_ref as R
        _N[kind] = R.Nets() if kind == "f" else FR.IntNets()
    return _N[kind]


def lens():
    from tests import mpgraph_lib as M
    return M.lens_from_fov(M.LENS_PINHOLE, 62.0, W, H)


def recordings(lbw_max=150, lbw_min=80):
    """100-Driver: clips at 7.5 Hz (no time stamps; gaze-deploy's nominal rate). LBW: the longest stretch of a session
    whose stored frames are at most 0.4 s apart (15 Hz frame index), up to lbw_max frames, time from the index."""
    out = []
    for g in D.d100_groups(cams=("Cam1", "Cam2"), need=("C1_Drive_Safe",)):
        clips = {c: f for c, f in g["clips"].items() if c in D.LOOKS}
        if len(clips) < 2:
            continue
        out.append(dict(key=g["key"], src="d100", tod=g["tod"], person=g["person"], clips=clips,
                        t_ms={c: [i * 1000.0 / 7.5 for i in range(len(f))] for c, f in clips.items()}))
    for s in D.lbw_sequences():
        ids = np.array(s["ids"])
        brk = np.r_[0, np.flatnonzero(np.diff(ids) > 6) + 1, len(ids)]
        k = int(np.argmax(np.diff(brk)))
        a, b = int(brk[k]), int(min(brk[k + 1], brk[k] + lbw_max))
        if b - a < lbw_min:
            continue
        out.append(dict(key=s["key"], src="lbw", tod="day", person=s["person"], clips={"seq": s["frames"][a:b]},
                        t_ms={"seq": [(i - ids[a]) * 1000.0 / 15.0 for i in ids[a:b]]}))
    return out


def yaw_pitch(g):
    g = np.asarray(g, np.float64)
    return math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(-g[1], math.hypot(g[0], g[2])))


def work(item):
    rec, iod = item
    tag = f"{rec['key'].replace('|', '_')}_{iod}"
    first = None
    for c in ("C1_Drive_Safe", "seq"):
        if c in rec["clips"]:
            for p in rec["clips"][c][:10]:
                first = D.locate_face(D.load_rgb(p), nets("f"))
                if first is not None:
                    break
        if first is not None:
            break
    if first is None:
        return dict(key=rec["key"], iod=iod, located=False)
    rng = np.random.default_rng(zlib.crc32(rec["key"].encode()))
    place = (rng.uniform(0.35, 0.65), rng.uniform(0.4, 0.6))
    L = lens()
    qg = G.QuantGaze()
    out = dict(key=rec["key"], src=rec["src"], tod=rec["tod"], person=rec["person"], iod=iod, t_ms=rec["t_ms"], located=True,
               clips={})
    for clip, paths in rec["clips"].items():
        rgb_f, yuv_f = [], []
        for p in paths:
            im = D.load_rgb(p)
            fr, _ = D.render_mount(im, first["centre"], first["iod"], iod, place)
            rgb_f.append(fr)
            yuv_f.append(D.yuv_round_trip(fr)[1])
        lsets = {}
        for name, (col, det, mesh, mode) in LANDMARK_SETS.items():
            n = FR.MixNets(nets(det), nets(mesh))
            fe = FR.FrontEnd(n, mode=mode, W=W, H=H)
            frames = rgb_f if col == "rgb" else yuv_f
            lsets[name] = [fe.step(f, int(round(t))) for f, t in zip(frames, rec["t_ms"][clip])]
        res = {}
        for pname, (lset, gz) in PIPELINES.items():
            fe = lsets[lset]
            if gz == "Q":
                g = G.quant_gaze(fe, L, W, H, qg)
            else:
                key = (lset, "F")
                if key not in res:
                    fl = G.float_gaze(fe, L, W, H, WORK / "gd", f"{tag}_{clip}_{lset}")
                    res[key] = [None if r is None or r["gaze"] is None or not np.all(np.isfinite(r["gaze"])) else r["gaze"] for r in fl]
                g = res[key]
            yp = np.full((len(fe), 2), np.nan)
            for i, v in enumerate(g):
                if v is not None and np.all(np.isfinite(v)):
                    yp[i] = yaw_pitch(v)
            iodm = np.array([np.nan if r is None else float(np.linalg.norm((r["lm"][33, :2] - r["lm"][263, :2]) * [W, H])) for r in fe])
            out["clips"].setdefault(clip, {})[pname] = dict(yp=yp.tolist(), iod=iodm.tolist(),
                                                            roi_src=[None if r is None else r["roi_src"] for r in fe])
    return out


# ------------------------------------------------------------------------------------------------ statistics
def slopes(x, y):
    sxx, syy, sxy = float((x * x).sum()), float((y * y).sum()), float((x * y).sum())
    if sxx <= 0 or syy <= 0 or sxy <= 0:
        return dict(ols=float("nan"), geo_mean=float("nan"), tls=float("nan"))
    ols, rev = sxy / sxx, syy / sxy
    tls = (syy - sxx + math.sqrt((syy - sxx) ** 2 + 4.0 * sxy * sxy)) / (2.0 * sxy)
    return dict(ols=ols, geo_mean=math.sqrt(ols * rev), tls=tls)


def deviations(rec, pname):
    """Per clip: (yaw, pitch) deviations from the pipeline's own centre (NaN where no gaze)."""
    clips = rec["clips"]
    cen_clip = "C1_Drive_Safe" if "C1_Drive_Safe" in clips else "seq"
    yp_c = np.array(clips[cen_clip][pname]["yp"])
    ok = np.isfinite(yp_c).all(1)
    if ok.sum() < 5:
        return None
    centre = np.median(yp_c[ok], 0)
    return {c: np.array(v[pname]["yp"]) - centre for c, v in clips.items()}


def pooled(recs, pname, ref="REF"):
    xs, ys, persons = [], [], []
    for r in recs:
        a, b = deviations(r, ref), deviations(r, pname)
        if a is None or b is None:
            continue
        for c in a:
            m = np.isfinite(a[c]).all(1) & np.isfinite(b[c]).all(1)
            xs.append(a[c][m])
            ys.append(b[c][m])
            persons += [r["person"]] * int(m.sum())
    if not xs:
        return None
    return np.concatenate(xs), np.concatenate(ys), np.array(persons)


DIRS = (("right", 0, 1), ("left", 0, -1), ("up", 1, 1), ("down", 1, -1))


def gains(x, y):
    out = {}
    for name, ax, sgn in DIRS:
        m = sgn * x[:, ax] > 1.0
        if m.sum() < 20:
            out[name] = dict(n=int(m.sum()))
            continue
        s = slopes(x[m, ax], y[m, ax])
        out[name] = dict(n=int(m.sum()), geo_mean=s["geo_mean"], tls=s["tls"], ols=s["ols"])
        m45 = m & (sgn * x[:, ax] <= 45.0)       # the range around the 30-degree zone (100-Driver looks reach 80 degrees)
        if m45.sum() >= 20:
            out[name]["geo_mean_le45"] = slopes(x[m45, ax], y[m45, ax])["geo_mean"]
            out[name]["n_le45"] = int(m45.sum())
    for j, ax in enumerate(("yaw", "pitch")):
        out[f"{ax}_std_ratio"] = float(y[:, j].std() / x[:, j].std()) if len(x) > 2 else float("nan")
        out[f"{ax}_corr"] = float(np.corrcoef(x[:, j], y[:, j])[0, 1]) if len(x) > 2 else float("nan")
    return out


def bootstrap(x, y, persons, n=400, seed=1):
    rng = np.random.default_rng(seed)
    up = np.unique(persons)
    idx = {p: np.flatnonzero(persons == p) for p in up}
    vals = {d: [] for d, _, _ in DIRS}
    vals.update(yaw_std_ratio=[], pitch_std_ratio=[])
    for _ in range(n):
        pick = np.concatenate([idx[p] for p in rng.choice(up, len(up), replace=True)])
        g = gains(x[pick], y[pick])
        for d, _, _ in DIRS:
            if "geo_mean" in g[d]:
                vals[d].append(g[d]["geo_mean"])
        vals["yaw_std_ratio"].append(g["yaw_std_ratio"])
        vals["pitch_std_ratio"].append(g["pitch_std_ratio"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 20 else None for k, v in vals.items()}


def off_runs(dev, t_ms):
    """Longest stretch (s) outside the engine zone (elliptical, 10 % hysteresis): from the first off-road frame to the last
    one, on-road blips shorter than 0.3 s do not end it; frames without gaze hold the state (the engine holds timers)."""
    off = False
    start = on_since = None
    best = 0.0
    for (y, p), t in zip(dev, t_ms):
        if not (np.isfinite(y) and np.isfinite(p)):
            continue
        u = y / (BOUNDS[0] if y > 0 else BOUNDS[1])
        v = p / (BOUNDS[2] if p > 0 else BOUNDS[3])
        st = math.hypot(u, v) > (1.0 - HYST if off else 1.0)
        if st:
            if not off:
                start = t
            off, on_since = True, None
            best = max(best, (t - start) / 1000.0)
        elif off:
            if on_since is None:
                on_since = t
            if t - on_since >= 300.0:
                off = False
    return best


def agreement(recs, pname, ref="REF", need_s=3.0):
    both = only_ref = only_p = neither = 0
    per_clip = []
    for r in recs:
        a, b = deviations(r, ref), deviations(r, pname)
        if a is None or b is None:
            continue
        for c in a:
            fa, fb = off_runs(a[c], r["t_ms"][c]) >= need_s, off_runs(b[c], r["t_ms"][c]) >= need_s
            both += fa and fb
            only_ref += fa and not fb
            only_p += fb and not fa
            neither += not fa and not fb
            per_clip.append((r["key"], c, bool(fa), bool(fb)))
    return dict(both=both, ref_only=only_ref, pipeline_only=only_p, neither=neither), per_clip


def coverage(recs, pname):
    n = ok = 0
    for r in recs:
        for c, v in r["clips"].items():
            yp = np.array(v[pname]["yp"])
            n += len(yp)
            ok += int(np.isfinite(yp).all(1).sum())
    return ok / max(1, n)


ENGINE_GAIN = (0.692, 0.692, 0.412, 0.454)   # dms config decision.gain (right, left, up, down): float model degrees / true
ENGINE_NOISE = (2.326, 2.326, 1.62, 1.62)    # decision.noise_deg (yaw, pitch): on-road per-frame noise, model degrees


def glance_recall(rel_gain, amplitude, dir_i, fps=6.0, dur_s=4.0, n=4000, seed=3):
    """Share of sustained glances of `amplitude` true degrees in one direction, dur_s long, that the engine's zone and
    3.0 s timer flag, when the pipeline's deviations are rel_gain x the float pipeline's (ENGINE_GAIN x true degrees) plus
    i.i.d. Gaussian per-frame noise (ENGINE_NOISE). fps: the WE2's estimated rate (T10: 4.9 to 6.3 fps). The zone is
    set for the float pipeline (BOUNDS = max(gain x 30, 3 x noise)). Simulation, not a measurement."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, dur_s * 1000.0, 1000.0 / fps)
    sgn = 1.0 if dir_i in (0, 2) else -1.0
    ax = 0 if dir_i < 2 else 1
    hit = 0
    for _ in range(n):
        d = np.zeros((len(t), 2))
        d[:, ax] = sgn * rel_gain * ENGINE_GAIN[dir_i] * amplitude + rng.normal(0.0, ENGINE_NOISE[dir_i], len(t))
        d[:, 1 - ax] = rng.normal(0.0, ENGINE_NOISE[3 if ax == 0 else 0], len(t))
        hit += off_runs(d, t) >= 3.0
    return hit / n


def recall_table(g):
    """Glance recall at 25-45 true degrees with the device's relative gains g (direction -> slope) against 1.0."""
    out = {}
    for i, (d, _, _) in enumerate(DIRS):
        rel = g.get(d, {}).get("geo_mean")
        if rel is None or not np.isfinite(rel):
            continue
        out[d] = dict(rel_gain=rel, zone_edge_true_deg_float=30.0, zone_edge_true_deg_device=30.0 / rel,
                      recall={str(a): dict(float=glance_recall(1.0, a, i), device=glance_recall(rel, a, i)) for a in (25, 30, 35, 40, 45)})
    return out


def summarise(rows):
    ok = [r for r in rows if r.get("located")]
    out = {}
    iods = sorted({r["iod"] for r in ok})
    subsets = ("all", "d100_day", "d100_night", "lbw")
    for T in iods + ["all"]:
        for sub in subsets:
            sel = [r for r in ok if (T == "all" or r["iod"] == T) and (sub == "all" or (r["src"] + ("_" + r["tod"] if r["src"] == "d100" else "")) == sub)]
            if not sel:
                continue
            e = dict(recordings=len(sel), persons=len({r["person"] for r in sel}))
            for p in PIPELINES:
                if p == "REF":
                    e["REF"] = dict(coverage=coverage(sel, "REF"))
                    continue
                pr = pooled(sel, p)
                if pr is None:
                    continue
                x, y, persons = pr
                g = gains(x, y)
                g["frames"] = int(len(x))
                g["coverage"] = coverage(sel, p)
                if T == "all" or sub == "all":
                    g["ci95_geo_mean"] = bootstrap(x, y, persons)
                ag, _ = agreement(sel, p)
                g["glance_3s"] = ag
                e[p] = g
            if "DEV" in e and sub == "all":
                e["glance_recall_sim"] = recall_table(e["DEV"])
            out[f"iod_{T}/{sub}"] = e
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--iods", default="45,65,90")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "tools" / "we2" / "results" / "quant_scorecard.json"))
    a = ap.parse_args()
    t0 = time.time()
    recs = recordings()
    if a.limit:
        recs = recs[:a.limit] + [r for r in recs if r["src"] == "lbw"][:max(1, a.limit // 4)]
    iods = [int(v) for v in a.iods.split(",")]
    items = [(r, T) for T in iods for r in recs]
    print(f"{len(recs)} recordings ({sum(r['src'] == 'd100' for r in recs)} 100-Driver, {sum(r['src'] == 'lbw' for r in recs)} LBW), "
          f"{sum(len(v) for r in recs for v in r['clips'].values())} frames each at IOD {iods}", flush=True)
    rows = []
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(work, items)):
            rows.append(r)
            print(f"{i + 1}/{len(items)} {r['key']} {r['iod']} {time.time() - t0:.0f} s", flush=True)
    raw = Path(a.out).with_suffix(".rows.json")
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps(rows, default=float) + "\n")
    rep = dict(about=__doc__.split("\n\n")[0], iods=iods, landmark_sets=LANDMARK_SETS, pipelines=PIPELINES, bounds=BOUNDS,
               summary=summarise(rows), seconds=round(time.time() - t0, 1))
    Path(a.out).write_text(json.dumps(rep, indent=1, default=float) + "\n")
    s = rep["summary"]["iod_all/all"]
    for p in PIPELINES:
        if p == "REF" or p not in s:
            continue
        g = s[p]
        print(p, " ".join(f"{d}={g[d].get('geo_mean', float('nan')):.3f}" for d, _, _ in DIRS),
              f"yaw_sd={g['yaw_std_ratio']:.3f} pitch_sd={g['pitch_std_ratio']:.3f} cov={g['coverage']:.3f}", g["glance_3s"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
