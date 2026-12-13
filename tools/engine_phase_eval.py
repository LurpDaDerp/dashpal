"""Engine evaluation on the shipped configuration's headline route, for one engine / config (host device-path; tune data only).

Route (as G5's board-feed re-run, tools/gaze_eval/g5_lbwloss.py sweep / g5_feedrule.json, variant FMEANE1):
  every engine input from the F4 board's FRAME fields (devseq f4 + f4_rest, built caches build_engine/g5/fullchan_<stream>.npz),
  eye openness FMEAN (per eye the mean of the merged-point EAR and the R192 mesh's own EAR; eye_ok from the mesh eye block),
  gaze E1 (unit mean of V9_R192 device-path and bins_gate ship device-path, build_engine/g5/gaze_bins_gate_ship_dp.npz;
  bins_gate invalid -> V9 alone), sample-and-hold on the F4 board tick (73.5 ms, 13.6 fps) holding the newest observed frame
  up to 1.25 source periods ("hold-short": LBW 250 ms, 100-Driver 167 ms; older = no data). Python engine (the `dms` package
  found on PYTHONPATH), the configuration given by --config (default dms.config.load()), speed unknown (headline) and,
  with --speeds nan,60, a second pass at a constant known 60 km/h.

Data (never sealed): build_engine/streams/lbw_tune.npz (LBW tune drives) and d100_tune_<Day|Night>_<Cam1-3>.npz (100-Driver
tune units: Drive_Safe prefix + acted clips, each clip from a copy of the state after the prefix).

Counting (the existing tools' rules):
  normal driving = LBW tune drives + 100-Driver Drive_Safe held-out clips + the Drive_Safe prefixes scored with the roles
    swapped (g5_ds_extra.swapped; the held-out part calibrates). LBW hours = calibrated covered hours (engine_replay.lbw_job
    rule on the unheld label frames: steps <= 1 s, engine calibrated at the earlier frame); Drive_Safe hours = frames / 7.5.
  LBW warning with no real glance (engine_replay rule): no labelled frame within [t - 2 s, t + 1 s] has label deviation
    >= 20 deg from the drive's label centre. Pooled "no real glance" = LBW unsupported + every Drive_Safe warning (feedrule).
  LBW label glances (g5_lbwloss.recall_of): label frames >= theta (20, 30 deg), gaps <= 1 s merged, start after the engine is
    calibrated; warned = a decision distraction interval overlaps the glance; counted at >= 2 / 3 / 3.5 / 5 s.
  Distraction sets: each unit's prefix + Look_Down / Look_Left / Look_Right / Text_Left / Text_Right clips; warned = any
    LONG_GLANCE or VATS in the clip; latency = first warning time - clip start, and - the clip's first engine off-road frame.

  PYTHONPATH=<dir holding dms> .venv/bin/python -B tools/engine_phase_eval.py --out <json> [--config cfg.json] [--speeds nan,60]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[1]
STREAMS = WT / "build_engine" / "streams"
G5 = WT / "build_engine" / "g5"
STEMS = [f"{t}_{c}" for t in ("Day", "Night") for c in ("Cam1", "Cam2", "Cam3")]
LDT = ("Look_Down", "Look_Left", "Look_Right", "Text_Left", "Text_Right")
LABEL_TH, FALSE_WIN, GLANCE_GAP_S, LBW_PERIOD = 20.0, (2.0, 1.0), 1.0, 0.2
DURS = (2.0, 3.0, 3.5, 5.0)
HOLD_S = 0.0735
VW, VH = 640.0, 480.0
ROW_TYPES = ("LONG_GLANCE", "VATS", "UNRESPONSIVE:no_return")
CLOSURE_TYPES = ("MICROSLEEP", "SLEEP", "UNRESPONSIVE:eyes_closed")
LABEL = "host device-path (F4 FRAME fields, FMEAN lids, E1 gaze, 73.5 ms hold-short); Python engine; tune data only"
_G = {}

import dms  # noqa: E402  (the engine under test: whatever PYTHONPATH resolves)
from dms import config as Cf  # noqa: E402
from dms import streams as S  # noqa: E402
from dms.decision import DecisionLayer  # noqa: E402
from dms.frame import Context  # noqa: E402


# ------------------------------------------------------------------------------------------------ inputs
def combine_e1(gv, gb):
    """E1 = unit V9 + unit bins_gate, renormalised; bins_gate invalid -> V9 alone (tools/gaze_eval/g5_combo.combine)."""
    okv = np.isfinite(gv).all(1)
    ok = okv & np.isfinite(gb).all(1)
    e1 = np.full_like(gv, np.nan)
    solo = okv & ~ok
    e1[solo] = gv[solo] / np.linalg.norm(gv[solo], axis=1, keepdims=True)
    a = gv[ok] / np.linalg.norm(gv[ok], axis=1, keepdims=True)
    b = gb[ok] / np.linalg.norm(gb[ok], axis=1, keepdims=True)
    s = a + b
    e1[ok] = s / np.linalg.norm(s, axis=1, keepdims=True)
    return e1


def fmeane1_stream(name):
    """The recorded stream with every covered row replaced by the F4 FRAME fields, FMEAN lids and E1 gaze
    (tools/gaze_eval/g5_fullchan.variant_stream, variant FMEANE1)."""
    d = S.load(STREAMS / f"{name}.npz")
    with np.load(G5 / f"fullchan_{name}.npz", allow_pickle=False) as z:
        b = {k: z[k] for k in z.files}
    cov = b["cov"]
    for k in ("kind", "gaze", "ray", "head_R", "lid", "eye_ok", "r_drowsy", "mar", "face_box", "lm_box", "eye_px", "iod_px"):
        d[k][cov] = b[k][cov]
    d["resid"][cov] = np.nan
    d["head_pitch"][cov] = np.nan
    d["w"][cov] = VW
    d["h"][cov] = VH
    d["eye_ok"][cov] = b["eye_ok_mesh"][cov]
    lm_ = 0.5 * (b["lid"][cov] + b["lid_mesh"][cov])
    d["lid"][cov] = lm_
    both = np.isfinite(lm_).all(1)
    d["r_drowsy"][cov] = np.where(both, 0.5 * (lm_[:, 0] + lm_[:, 1]), np.nan)
    with np.load(G5 / "gaze_bins_gate_ship_dp.npz", allow_pickle=False) as z:
        gb = z[name].astype(np.float64)
    d["gaze"] = combine_e1(d["gaze"], gb)
    obs = d["kind"] >= 0
    return d, dict(rows=int(len(cov)), observed=int(obs.sum()), observed_covered=int((obs & cov).sum()))


def hold(d, period=HOLD_S):
    """Sample-and-hold onto the board tick, hold-short (tools/gaze_eval/g5_fullchan.hold with HOLD_MAX 'short')."""
    n = len(d["t"])
    keys = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n]
    o = np.flatnonzero(d["kind"] >= 0)
    dt = np.diff(d["t"][o])
    same = (np.diff(d["stream"][o]) == 0) & (np.diff(d["seg"][o]) == 0) & (dt > 0)
    max_hold = 1.25 * float(np.median(dt[same]))
    src, tt = [], []
    for sid, sl in sorted(S.stream_slices(d).items()):
        for seg, (a, b) in sorted(sl.items()):
            t = d["t"][a:b]
            obs = np.flatnonzero(d["kind"][a:b] >= 0)
            ticks = t[0] + np.arange(int(np.floor((t[-1] - t[0]) / period + 1e-9)) + 1) * period
            j_all = np.searchsorted(t, ticks + 1e-9, "right") - 1
            if len(obs):
                jo = np.searchsorted(t[obs], ticks + 1e-9, "right") - 1
                ok = (jo >= 0) & (ticks - t[obs[np.maximum(jo, 0)]] <= max_hold)
                j = np.where(ok, obs[np.maximum(jo, 0)], j_all)
            else:
                j = j_all
            src.append(a + j)
            tt.append(ticks)
    src = np.concatenate(src)
    out = {k: (d[k][src].copy() if k in keys else d[k]) for k in d}
    out["t"] = np.concatenate(tt)
    return out, max_hold


def swapped(d, gap):
    """Per unit: seg 0 = its held-out Drive_Safe frames (calibration), seg 1 = its prefix (scored) (g5_ds_extra.swapped plus the
    gap rule of g5_lbwloss.ds_warnings)."""
    sls = S.stream_slices(d)
    units = {u[0]: u for u in d["meta"]["units"]}
    keys = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(d["t"])]
    parts, new_units = [], []
    for sid, sl in sorted(sls.items()):
        u = units[sid]
        held = [sg for sg in u[2]["segs"] if sg["cls"] == "Drive_Safe_heldout"]
        if not held or 0 not in sl or held[0]["seg"] not in sl:
            continue
        (a0, b0), (a1, b1) = sl[held[0]["seg"]], sl[0]
        n0, n1 = b0 - a0, b1 - a1
        face0 = d["kind"][a0:b0] == 1
        su = float((face0[1:] & face0[:-1]).sum()) / 7.5
        idx = np.concatenate([np.arange(a0, b0), np.arange(a1, b1)])
        part = {k: d[k][idx].copy() for k in keys}
        part["stream"][:] = sid
        part["seg"][:n0] = 0
        part["seg"][n0:] = 1
        part["t"] = np.concatenate([np.arange(n0) / 7.5, n0 / 7.5 + max(gap, 2.0) + 1 / 7.5 + np.arange(n1) / 7.5])
        parts.append(part)
        new_units.append([sid, u[1], dict(unit=u[2]["unit"], startup_s=su, segs=[dict(seg=0, cls="calib_heldout", n=n0, t0=0.0),
                                                                              dict(seg=1, cls="Drive_Safe_prefix", n=n1, t0=float(part["t"][n0]))])])
    nd = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    nd["meta"] = dict(d["meta"], units=new_units)
    nd["events"] = []
    return nd


# ------------------------------------------------------------------------------------------------ per-run analysis
def intervals(outs, t_last):
    """Warning intervals (start, end, cause) from the core's decision events (tools/engine_replay.intervals)."""
    res, open_ = [], {}
    for o in outs:
        for e in o.core["events"]:
            if e["source"] != "decision":
                continue
            if e["kind"] == "distraction_start":
                open_.setdefault(e["cause"], e["t"])
            elif e["kind"] == "distraction_end" and e["cause"] in open_:
                res.append((open_.pop(e["cause"]), e["t"], e["cause"]))
    res += [(ts, t_last, c) for c, ts in open_.items()]
    return sorted(res)


def ekey(e):
    return e.type + (f":{e.detail}" if e.type == "UNRESPONSIVE" else "")


def radius(dy, dp, B):
    u = np.where(dy > 0, dy / B[0], dy / B[1])
    v = np.where(dp > 0, dp / B[2], dp / B[3])
    return np.hypot(u, v)


def _f(x, n=3):
    x = float(x)
    return round(x, n) if math.isfinite(x) else None


def _med(x):
    x = x[np.isfinite(x)]
    return round(float(np.median(x)), 3) if len(x) else None


def instrument():
    """Record, on each engine output, the fused down value and the away latch / lost-off state (for the per-channel
    breakdown of the warnings; read only, the engine's behaviour is unchanged). Engines without them record NaN / False."""
    from dms.engine import Engine
    if getattr(Engine, "_phase_eval_wrapped", False):
        return
    if hasattr(Engine, "_down_deg"):
        orig_dd = Engine._down_deg

        def _down_deg(self, *a, **k):
            v = orig_dd(self, *a, **k)
            self._x_down = v
            return v
        Engine._down_deg = _down_deg
    orig = Engine.step

    def step(self, *a, **k):
        o = orig(self, *a, **k)
        try:
            o.x_down = float(getattr(self, "_x_down", math.nan))
            o.x_away = bool(getattr(self.dec, "away", False))
            o.x_lost_off = bool(getattr(self.rt, "lost_off", False))
        except AttributeError:
            pass
        return o
    Engine.step = step
    Engine._phase_eval_wrapped = True


def channels_of(o, rg, rh):
    """The channels that hold an off-road frame off the road: gaze (radius over 1 against the gaze bounds), head (against the
    head bounds), fused (D over decision.down_fused_deg), lost (no face: lost off or the away latch), other (none of these:
    a look-down closure, an unreadable-eye downward run, a latched frame with no usable view, or inside the 10 % hysteresis)."""
    ch = []
    if math.isfinite(rg) and rg > 1.0:
        ch.append(("gaze", rg))
    if math.isfinite(rh) and rh > 1.0:
        ch.append(("head", rh))
    fd = _G.get("fused_deg")
    xd = getattr(o, "x_down", math.nan)
    if fd and math.isfinite(xd) and xd > fd:
        ch.append(("fused", xd / fd))
    if o.level == "lost":
        ch.append(("lost", 9.0))
    return [c for c, _ in sorted(ch, key=lambda x: -x[1])] or ["other"]


def analyse(outs):
    """Counts, audible counts, per-event rows (with deviations) and closure rows of one engine run segment."""
    B = _G["bounds"]
    t = np.array([o.t for o in outs])
    dy = np.array([o.dev_yaw for o in outs], float)
    dp = np.array([o.dev_pitch for o in outs], float)
    hy = np.array([o.head_yaw for o in outs], float)
    hp = np.array([o.head_pitch for o in outs], float)
    r = radius(dy, dp, B)
    rh = radius(hy, hp, _G["head_bounds"])
    counts, aud, rows, closure, first_warn = {}, {}, [], [], None
    for j, o in enumerate(outs):
        for e in o.events:
            k = ekey(e)
            counts[k] = counts.get(k, 0) + 1
            if e.audible:
                aud[k] = aud.get(k, 0) + 1
            if k in ("LONG_GLANCE", "VATS") and first_warn is None:
                first_warn = float(e.t)
            if k in ROW_TYPES:
                t0 = float(e.t_start) if math.isfinite(e.t_start) and e.t_start < e.t else float(e.t)
                w = (t >= t0 - 1e-6) & (t <= float(e.t) + 1e-6)
                rows.append(dict(t=_f(e.t, 2), t_start=_f(t0, 2), type=k, audible=bool(e.audible), value=_f(e.value, 2),
                                 zone=e.detail if (e.detail and e.type != "UNRESPONSIVE") else o.zone,
                                 at_event=dict(dev_yaw=_f(dy[j]), dev_pitch=_f(dp[j]), head_yaw=_f(hy[j]), head_pitch=_f(hp[j]), r=_f(r[j])),
                                 median_glance=dict(dev_yaw=_med(dy[w]), dev_pitch=_med(dp[w]), head_yaw=_med(hy[w]), head_pitch=_med(hp[w]),
                                                    r=_med(r[w]), frames=int(w.sum()))))
                chs = [channels_of(outs[i], r[i], rh[i]) for i in np.flatnonzero(w) if outs[i].offroad]
                lead = {}
                for c in chs:
                    lead[c[0]] = lead.get(c[0], 0) + 1
                rows[-1].update(channel_at_event=channels_of(o, r[j], rh[j]), channel_lead=max(lead, key=lead.get) if lead else None,
                                channel_frames=lead, x_down_at_event=_f(getattr(o, "x_down", math.nan)),
                                x_down_median=_med(np.array([getattr(outs[i], "x_down", math.nan) for i in np.flatnonzero(w)], float)),
                                away_at_event=bool(getattr(o, "x_away", False)))
            if k in CLOSURE_TYPES or k == "FATIGUE_DROWSY":
                closure.append(dict(t=_f(e.t, 2), type=k, value=_f(e.value, 2), audible=bool(e.audible)))
    offroad = np.array([bool(o.offroad) for o in outs])
    first_off = float(t[np.argmax(offroad)]) if offroad.any() else None
    return dict(counts=counts, audible=aud, rows=rows, closure=closure, first_warn=first_warn, first_off=first_off,
                t0=float(t[0]) if len(t) else None)


def ctx_fn():
    ctx = Context(speed_kmh=_G["speed"])
    return lambda i: ctx


def episodes(t, dev, theta, gap=GLANCE_GAP_S, period=LBW_PERIOD):
    off = dev >= theta
    out, start, prev = [], None, None
    for ti, f in zip(t, off):
        if start is not None and (not f or ti - prev > gap):
            out.append((start, prev + period))
            start = None
        if f and start is None:
            start = ti
        prev = ti
    if start is not None:
        out.append((start, prev + period))
    return out


def lbw_job(sid):
    d, sl, cfg = _G["d"], _G["sls"][sid], _G["cfg"]
    outs = S.run_stream(d, sl, cfg, ctx_fn=ctx_fn(), keep=False)[0]
    a, b = sl[0]
    th_t = d["t"][a:b]
    an = analyse(outs)
    cal = np.array([bool(o.calibrated) for o in outs])
    la, lb = _G["lab_sls"][sid][0]
    lab = _G["lab"]
    m = lab["kind"][la:lb] >= 0
    tl, dl = lab["t"][la:lb][m], lab["lab_dev"][la:lb][m]
    ci = np.clip(np.searchsorted(th_t, tl + 1e-9, "right") - 1, 0, len(cal) - 1)
    cl = cal[ci]
    dt = np.diff(tl)
    hours_cal = float(dt[(dt <= GLANCE_GAP_S) & cl[:-1]].sum() / 3600) if len(tl) > 1 else 0.0
    hours_cov = float(dt[dt <= GLANCE_GAP_S].sum() / 3600) if len(tl) > 1 else 0.0
    for rrow in an["rows"]:
        if rrow["type"] in ("LONG_GLANCE", "VATS"):
            w = (tl >= rrow["t"] - FALSE_WIN[0] - 1e-9) & (tl <= rrow["t"] + FALSE_WIN[1] + 1e-9)
            rrow["real_glance"] = bool((dl[w] >= LABEL_TH).any())
            rrow["label_dev_max_window"] = _f(np.nanmax(dl[w])) if np.isfinite(dl[w]).any() else None
    warn_t = [float(e.t) for o in outs for e in o.events if e.type in ("LONG_GLANCE", "VATS")]
    iv = intervals(outs, float(th_t[-1]))
    eps = {}
    for th in (20.0, 30.0):
        ep = []
        for e0, e1 in episodes(tl, dl, th):
            i = min(max(np.searchsorted(th_t, e0 + 1e-9, "right") - 1, 0), len(cal) - 1)
            if not cal[i]:
                continue
            warned = any(ta <= e1 and tb >= e0 for ta, tb, _ in iv)
            lat = [x - e0 for x in warn_t if e0 - 1e-9 <= x <= e1 + 1.0]
            ep.append((e1 - e0, warned, min(lat) if lat else None))
        eps[th] = ep
    return sid, dict(an=an, hours_cal=hours_cal, hours_cov=hours_cov, episodes=eps, calibrated=bool(cal.any()))


def d100_job(sid):
    d, sl, meta = _G["d"], _G["sls"][sid], _G["units"][sid]
    res = S.run_stream(d, sl, _G["cfg"], startup_s=meta["startup_s"], ctx_fn=ctx_fn(), keep=False)
    rows = []
    for sg in meta["segs"]:
        if sg["seg"] == 0:
            continue
        an = analyse(res[sg["seg"]])
        rows.append(dict(unit="|".join(meta["unit"]), cls=sg["cls"], seconds=sg["n"] / 7.5, an=an))
    return sid, rows


def run_pool(fn, ids, workers):
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            return dict(pool.imap_unordered(fn, ids, chunksize=1))
    return dict(fn(i) for i in ids)


# ------------------------------------------------------------------------------------------------ pooling
def add(dst, src):
    for k, n in src.items():
        dst[k] = dst.get(k, 0) + n


def poisson_ci(k, conf=0.95):
    from scipy.stats import chi2
    a = 1 - conf
    lo = 0.0 if k == 0 else chi2.ppf(a / 2, 2 * k) / 2
    hi = chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return lo, hi


def rate(k, h):
    if not h:
        return None
    lo, hi = poisson_ci(k)
    return dict(n=int(k), hours=round(h, 4), per_h=round(k / h, 3), ci95=[round(float(lo) / h, 3), round(float(hi) / h, 3)])


def block(counts, aud, hours):
    """The asked-for counts of one normal-driving block."""
    other_unr = {k: n for k, n in counts.items() if k.startswith("UNRESPONSIVE:") and k != "UNRESPONSIVE:no_return"}
    out = dict(hours=round(hours, 4))
    for k in ("LONG_GLANCE", "VATS", "UNRESPONSIVE:no_return"):
        out[k] = dict(count=counts.get(k, 0), audible=aud.get(k, 0), per_h=rate(counts.get(k, 0), hours),
                      audible_per_h=rate(aud.get(k, 0), hours))
    out["UNRESPONSIVE_other"] = dict(by_detail=other_unr, count=sum(other_unr.values()), audible=sum(aud.get(k, 0) for k in other_unr))
    w = counts.get("LONG_GLANCE", 0) + counts.get("VATS", 0)
    out["warnings_LONG_GLANCE_plus_VATS"] = rate(w, hours)
    out["warnings_audible"] = rate(aud.get("LONG_GLANCE", 0) + aud.get("VATS", 0), hours)
    cl = {k: counts.get(k, 0) for k in CLOSURE_TYPES + ("FATIGUE_DROWSY",)}
    out["closure"] = dict(cl, alerts_microsleep_sleep_eyes_closed=sum(cl[k] for k in CLOSURE_TYPES))
    out["all_event_counts"] = dict(sorted(counts.items()))
    out["all_audible_counts"] = dict(sorted(aud.items()))
    return out


def q(x):
    x = [v for v in x if v is not None]
    if not x:
        return dict(n=0)
    return dict(n=len(x), median=round(float(np.median(x)), 3), p90=round(float(np.percentile(x, 90)), 3))


# ------------------------------------------------------------------------------------------------ one pass
def one_pass(cfg, speed, workers, log):
    _G.update(cfg=cfg, speed=speed)
    gap = max(cfg["runtime"]["gap_reset_s"], cfg["decision"]["gap_reset_s"])
    out = dict(speed_kmh=None if not math.isfinite(speed) else speed)
    # ---- LBW
    t0 = time.time()
    d0, covinfo = fmeane1_stream("lbw_tune")
    d, mh = hold(d0)
    del d0
    lab = S.load(STREAMS / "lbw_tune.npz")
    _G.update(d=d, sls=S.stream_slices(d), lab={k: lab[k] for k in ("t", "lab_dev", "kind")}, lab_sls=S.stream_slices(lab))
    drv = lab["meta"].get("drives", [])
    if isinstance(drv, str):
        import ast
        drv = ast.literal_eval(drv)
    names = {int(x[0]): str(x[1]) for x in drv}
    del lab
    per = run_pool(lbw_job, sorted(_G["sls"]), workers)
    _G.clear()
    _G.update(cfg=cfg, speed=speed, bounds=BOUNDS[0], head_bounds=HEADB[0], fused_deg=FUSED[0])
    lc, la, rows, closure = {}, {}, [], []
    hc = sum(r["hours_cal"] for r in per.values())
    hv = sum(r["hours_cov"] for r in per.values())
    for sid in sorted(per):
        r = per[sid]
        add(lc, r["an"]["counts"])
        add(la, r["an"]["audible"])
        for x in r["an"]["rows"]:
            rows.append(dict(stream="lbw", drive=names.get(sid, str(sid)), sid=sid, **x))
        for x in r["an"]["closure"]:
            closure.append(dict(stream="lbw", drive=names.get(sid, str(sid)), sid=sid, **x))
    lbw = block(lc, la, hc)
    lbw["hours_covered"] = round(hv, 4)
    lbw["hours_note"] = "calibrated covered hours (engine_replay.lbw_job rule on the unheld label frames)"
    nreal = [x for x in rows if x["type"] in ("LONG_GLANCE", "VATS") and not x.get("real_glance", True)]
    lbw["no_real_glance"] = dict(rate=rate(len(nreal), hc), audible=sum(x["audible"] for x in nreal),
                                 events=[[x["drive"], x["type"], x["t"], x["zone"]] for x in nreal])
    lbw["uncalibrated_drives"] = sum(1 for r in per.values() if not r["calibrated"])
    lbw["input"] = dict(covinfo, hold_max_s=round(mh, 4), drives=len(per))
    rec = {}
    for th in (20.0, 30.0):
        ep = [e for r in per.values() for e in r["episodes"][th]]
        rec[f"theta{th:g}"] = {f">={dd:g}s": dict(n=sum(1 for e in ep if e[0] >= dd - 1e-9), warned=sum(1 for e in ep if e[0] >= dd - 1e-9 and e[1]),
                                                   latency_first_warning_from_onset_s=q([e[2] for e in ep if e[0] >= dd - 1e-9]))
                               for dd in DURS}
    out["lbw_label_glances"] = rec
    log(f"  LBW done {time.time() - t0:.0f} s")
    # ---- 100-Driver: distraction clips + Drive_Safe held-out, then the swapped prefixes
    t0 = time.time()
    clips, prefix_clips, ds_info = [], [], {}
    for stem in STEMS:
        name = f"d100_tune_{stem}"
        d0, covinfo = fmeane1_stream(name)
        d, mh = hold(d0)
        sls0 = S.stream_slices(d)
        units, sls = {}, {}
        for u in d["meta"]["units"]:
            segs = [sg for sg in u[2]["segs"] if (sg["seg"] == 0 or sg["cls"] in LDT + ("Drive_Safe_heldout",)) and sg["seg"] in sls0[u[0]]]
            if len(segs) < 2 or segs[0]["seg"] != 0:
                continue
            units[u[0]] = dict(u[2], segs=segs)
            sls[u[0]] = {sg["seg"]: sls0[u[0]][sg["seg"]] for sg in segs}
        _G.update(d=d, sls=sls, units=units)
        for sid, rr in run_pool(d100_job, sorted(sls), workers).items():
            for r in rr:
                r["stem"] = stem
                clips.append(r)
        nd = swapped(d0, gap)
        del d0, d
        nd, mh2 = hold(nd)
        _G.update(d=nd, sls=S.stream_slices(nd), units={u[0]: u[2] for u in nd["meta"]["units"]})
        for sid, rr in run_pool(d100_job, sorted(_G["sls"]), workers).items():
            for r in rr:
                r["stem"] = stem
                prefix_clips.append(r)
        ds_info[stem] = dict(covinfo, hold_max_s=round(mh, 4), hold_max_swapped_s=round(mh2, 4))
        for k in ("d", "sls", "units"):
            _G.pop(k, None)
        del nd
    log(f"  100-Driver done {time.time() - t0:.0f} s")
    # ---- normal driving
    nd_blocks = {"lbw": lbw}
    allc, alla = dict(lc), dict(la)
    ds_all_c, ds_all_a, ds_h = {}, {}, 0.0
    for key, cs in (("ds_heldout", [c for c in clips if c["cls"] == "Drive_Safe_heldout"]), ("ds_prefix", prefix_clips)):
        c_, a_ = {}, {}
        for c in cs:
            add(c_, c["an"]["counts"])
            add(a_, c["an"]["audible"])
            for x in c["an"]["rows"]:
                rows.append(dict(stream=key, drive=c["unit"], clip=c["cls"], stem=c["stem"], **x))
            for x in c["an"]["closure"]:
                closure.append(dict(stream=key, drive=c["unit"], clip=c["cls"], stem=c["stem"], **x))
        h = sum(c["seconds"] for c in cs) / 3600
        nd_blocks[key] = block(c_, a_, h)
        nd_blocks[key]["clips"] = len(cs)
        add(ds_all_c, c_)
        add(ds_all_a, a_)
        add(allc, c_)
        add(alla, a_)
        ds_h += h
    nd_blocks["drive_safe"] = block(ds_all_c, ds_all_a, ds_h)
    nd_blocks["drive_safe"]["hours_note"] = "100-Driver frames / 7.5 (held-out clips + swapped prefixes)"
    nd_blocks["pooled"] = block(allc, alla, hc + ds_h)
    ds_w = ds_all_c.get("LONG_GLANCE", 0) + ds_all_c.get("VATS", 0)
    nd_blocks["pooled"]["no_real_glance"] = dict(rate=rate(len(nreal) + ds_w, hc + ds_h), split=f"{len(nreal)}+{ds_w}",
                                                 note="LBW warnings with no real glance + every Drive_Safe warning (g5_feedrule pooled rule)")
    out["normal_driving"] = nd_blocks
    out["normal_driving_rows"] = rows
    out["closure_rows"] = closure
    # ---- distraction sets
    dist = {}
    for cls in LDT:
        cs = [c for c in clips if c["cls"] == cls]
        warned = [c for c in cs if c["an"]["first_warn"] is not None]
        aud = [c for c in cs if c["an"]["audible"].get("LONG_GLANCE", 0) + c["an"]["audible"].get("VATS", 0) > 0]
        lat0 = [c["an"]["first_warn"] - c["an"]["t0"] for c in warned]
        latoff = [c["an"]["first_warn"] - c["an"]["first_off"] for c in warned
                  if c["an"]["first_off"] is not None and c["an"]["first_off"] <= c["an"]["first_warn"] + 1e-9]
        dist[cls] = dict(clips=len(cs), warned=len(warned), warned_audible=len(aud),
                         no_return_clips=sum(1 for c in cs if c["an"]["counts"].get("UNRESPONSIVE:no_return", 0) > 0),
                         warned_or_no_return=sum(1 for c in cs if c["an"]["first_warn"] is not None or c["an"]["counts"].get("UNRESPONSIVE:no_return", 0) > 0),
                         latency_from_clip_start_s=q(lat0), latency_from_first_offroad_frame_s=q(latoff),
                         clips_with_offroad=sum(1 for c in cs if c["an"]["first_off"] is not None),
                         median_clip_s=round(float(np.median([c["seconds"] for c in cs])), 3) if cs else None,
                         event_counts=dict(sorted({k: sum(c["an"]["counts"].get(k, 0) for c in cs) for c in cs for k in c["an"]["counts"]}.items())))
    dist["Text_Left+Text_Right"] = dict(clips=dist["Text_Left"]["clips"] + dist["Text_Right"]["clips"],
                                        warned=dist["Text_Left"]["warned"] + dist["Text_Right"]["warned"])
    out["distraction"] = dist
    out["d100_inputs"] = ds_info
    return out


BOUNDS = [None]
HEADB = [None]
FUSED = [None]


def summary(res):
    lines = [f"== {res['meta']['label']}", f"   dms: {res['meta']['dms_file']}   config: {res['meta']['config']}",
             f"   gaze bounds L/R/U/D (model deg): {res['meta']['gaze_bounds']}"]
    for pk, p in res["passes"].items():
        nd = p["normal_driving"]
        lines.append(f"-- pass {pk}")
        for k in ("lbw", "ds_heldout", "ds_prefix", "drive_safe", "pooled"):
            b = nd[k]
            lg, va, nr = b["LONG_GLANCE"], b["VATS"], b["UNRESPONSIVE:no_return"]
            lines.append(f"   {k:10s} {b['hours']:.3f} h | LONG_GLANCE {lg['count']} ({lg['per_h']['per_h'] if lg['per_h'] else 'n/a'}/h, aud {lg['audible']}) "
                         f"| VATS {va['count']} (aud {va['audible']}) | no_return {nr['count']} (aud {nr['audible']}) | other UNRESP {b['UNRESPONSIVE_other']['count']} "
                         f"| closure {b['closure']['alerts_microsleep_sleep_eyes_closed']}")
        lines.append(f"   LBW no real glance {nd['lbw']['no_real_glance']['rate']}; pooled no-real-glance {nd['pooled']['no_real_glance']['split']} = "
                     f"{nd['pooled']['no_real_glance']['rate']['per_h']}/h {nd['pooled']['no_real_glance']['rate']['ci95']}")
        g = p["lbw_label_glances"]["theta20"]
        lines.append("   LBW label glances warned (theta 20): " + ", ".join(f"{k} {v['warned']}/{v['n']}" for k, v in g.items()))
        for cls, v in p["distraction"].items():
            if "latency_from_clip_start_s" in v:
                lines.append(f"   {cls:11s} warned {v['warned']}/{v['clips']} (aud {v['warned_audible']}), no_return {v['no_return_clips']}, "
                             f"latency clip start {v['latency_from_clip_start_s']}, from first off-road {v['latency_from_first_offroad_frame_s']}")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="full engine config JSON (default dms.config.load())")
    ap.add_argument("--speeds", default="nan", help="comma list of speeds in km/h; nan = speed unknown (the headline)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only-lbw-drives", type=int, default=0, help="debug: limit to the first N LBW drives and skip 100-Driver (memory probe)")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    dfile = str(Path(dms.__file__).resolve())
    print("dms package:", dfile, flush=True)
    # the data paths are this checkout's: an engine from another checkout must be given on PYTHONPATH on purpose
    if ".claude/worktrees/" in str(WT) and ".claude/worktrees/" not in dfile:
        raise SystemExit("dms resolves outside this worktree (the main checkout?); set PYTHONPATH")
    cfg = Cf.load(a.config) if a.config else Cf.load()
    cpath = a.config or str(Path(Cf.__file__).resolve().parent / "config_default.json")
    BOUNDS[0] = tuple(float(x) for x in DecisionLayer(cfg["decision"]).gaze_bounds())
    _G["bounds"] = BOUNDS[0]
    hd = cfg["decision"].get("head_deg", 30.0)
    HEADB[0] = tuple(float(x) for x in (hd if isinstance(hd, (list, tuple)) else [hd] * 4))
    _G["head_bounds"] = HEADB[0]
    _G["fused_deg"] = cfg["decision"].get("down_fused_deg") if cfg["decision"].get("down_fused", False) else None
    FUSED[0] = _G["fused_deg"]
    instrument()
    t_all = time.time()
    res = dict(meta=dict(label=LABEL, dms_file=dfile, config=cpath, config_sha256=hashlib.sha256(Path(cpath).read_bytes()).hexdigest(),
                         gaze_bounds=[round(x, 4) for x in BOUNDS[0]], decision_gain=list(cfg["decision"]["gain"]),
                         hold_s=HOLD_S, hold_rule="hold-short (1.25 source periods)", streams=str(STREAMS), caches=str(G5),
                         doc=__doc__), passes={})

    def log(s):
        print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    for sp in a.speeds.split(","):
        speed = float(sp)
        key = "speed_unknown" if not math.isfinite(speed) else f"speed_{speed:g}kmh"
        log(f"pass {key}")
        if a.only_lbw_drives:
            res["passes"][key] = probe(cfg, speed, a.only_lbw_drives, a.workers)
            continue
        res["passes"][key] = one_pass(cfg, speed, a.workers, log)
        _G.clear()
        _G["bounds"], _G["head_bounds"], _G["fused_deg"] = BOUNDS[0], HEADB[0], FUSED[0]
    res["meta"]["seconds"] = round(time.time() - t_all, 1)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, out)
    if not a.only_lbw_drives:
        summary(res)
    print("wrote", out, flush=True)


def probe(cfg, speed, n, workers):
    """Memory / time probe: the LBW stream loaded and held as in the full run, the first n drives replayed."""
    _G.update(cfg=cfg, speed=speed)
    t0 = time.time()
    d0, covinfo = fmeane1_stream("lbw_tune")
    d, mh = hold(d0)
    del d0
    lab = S.load(STREAMS / "lbw_tune.npz")
    _G.update(d=d, sls=S.stream_slices(d), lab={k: lab[k] for k in ("t", "lab_dev", "kind")}, lab_sls=S.stream_slices(lab))
    del lab
    ids = sorted(_G["sls"])[:n]
    per = run_pool(lbw_job, ids, workers)
    ticks = sum(_G["sls"][i][0][1] - _G["sls"][i][0][0] for i in ids)
    return dict(drives=ids, ticks=int(ticks), total_ticks=int(len(d["t"])), seconds=round(time.time() - t0, 1),
                counts={i: per[i]["an"]["counts"] for i in ids})


if __name__ == "__main__":
    main()
