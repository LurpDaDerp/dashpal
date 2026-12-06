"""Sealed LBW engine replay (PROTOCOL 17.7; released by dashpal-2c after the closure route was fixed). A REPORT, not a choice: no
fit, threshold or choice may use these numbers. Host device-path (FRAME fields of the host twins, devseq sequence mode on the
10 sealed LBW drivers' 28 drives); Python engine (dms), speed unknown.

Lines (G5's real-feed method, tools/gaze_eval/g5_fullchan.py hold / variant_stream, g5_lbwloss recall / false rules):
  E1   F4 full channel (devseq seq_f4_sealed: devseq's F4 variant and library as G5's tune runs), gaze E1 = unit mean of V9_R192
       ('all' ridge: no sealed driver is in any fold) and bins_gate (ship fit) from the device fields (g5_devpath chain); lids
       FMEAN (per eye the mean of the merged-point EAR and the lm_mesh EAR; eye_ok from the eye block on lm_mesh); MAR on the
       merged points; ray, head_R, boxes, iod from the FRAME. Config = dms/config_default.json at HEAD (gain [0.692, 0.5333,
       0.412, 0.2667] = L / R / D 20.76 / 16 / 8; close_on / off 0.45 / 0.36; drowsy.look_down_deg null). Feed: a 73.5 ms tick.
  C    today's C path (devseq seq_c_e960939_sealed: the e960939 twin of output_c.img, its harness, 196 ms board period): every
       FRAME field as the board sends it (shipped head pair's gaze, the board's lids, FRAME eye_ok bits), MAR on its landmarks;
       config HEAD with gain [0.692, 0.692, 0.412, 0.454] (20.76 / 20.76 / 13.62) in memory. Feed: a 196 ms tick; frames the
       board period dropped become no-observation rows (as g5_fullchan variant C).
  Hold: 'short' (max age 1.25 x the median source step = 250 ms on LBW; older gaps stay no_data) decides; '1s' beside.
Counting on the UNHELD label frames (5 Hz, 15 Hz index): lab_dev = angle of the label gaze (record gaze_cam) from the drive's
spherical median of its label gaze (the reference bench's label_dev, Weiszfeld tol 1e-9, 200 iterations; checked equal on the
tune drives); episodes at theta 20 deg, gaps <= 1 s merged, from the first calibrated frame; recall at >= 2 / 3 / 3.5 / 5 s =
share overlapped by a distraction interval; a LONG_GLANCE / VATS is false (LBW-unsupported) when no label frame within
[t - 2 s, t + 1 s] has lab_dev >= 20; hours = calibrated covered time on the label frames (steps <= 1 s). Poisson 95 %
intervals (g5_ds_extra.rate). Every closure alert listed (MICROSLEEP, SLEEP, UNRESPONSIVE eyes_closed) with the EAR minima of
the engine's input over [t - 5 s, t].

  .venv/bin/python -B -m tools.gaze_eval.sealed_e1_engine labcheck          # label_dev against the tune stream
  .venv/bin/python -B -m tools.gaze_eval.sealed_e1_engine build --line E1|C
  .venv/bin/python -B -m tools.gaze_eval.sealed_e1_engine replay --line E1|C [--workers 4]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[2]
SEAL = WT / "build_engine/sealed"
DEVSEQ = {"E1": WT / "build_models/gaze/devseq/seq_f4_sealed/lbw_sealed.npz",
          "C": WT / "build_models/gaze/devseq/seq_c_e960939_sealed/lbw_sealed.npz"}
BUILT = {"E1": SEAL / "fullchan_E1_lbw_sealed.npz", "C": SEAL / "fullchan_C_lbw_sealed.npz"}
OUT = WT / "tools/models/gaze/results/rt3/sealed2/sealed2_engine.json"
TICK = {"E1": 0.0735, "C": 0.196}
GAIN = {"E1": None, "C": [0.692, 0.692, 0.412, 0.454]}
V9W = WT / "build_models/gaze/rt3/W_ridge_v9r192.npz"
CHEAD = "chead_bins_gate.npz"
LABEL_TH, FALSE_WIN, GAP = 20.0, (2.0, 1.0), 1.0
DURS = (2.0, 3.0, 3.5, 5.0)
_G = {}


# ------------------------------------------------------------------------------------------------ labels
def smedian(X, tol=1e-9, maxit=200):
    """The reference bench's spherical median (gaze-deploy dms/runtime_v0.smedian; Weiszfeld, weights 1 / max(angle, 1e-6))."""
    c = X.sum(0)
    c = c / np.linalg.norm(c)
    for _ in range(maxit):
        ang = np.arctan2(np.linalg.norm(np.cross(X, c), axis=1), X @ c)
        cn = (X / np.maximum(ang, 1e-6)[:, None]).sum(0)
        cn /= np.linalg.norm(cn)
        done = np.linalg.norm(cn - c) < tol
        c = cn
        if done:
            break
    return c


def label_dev(gl):
    gl = np.asarray(gl, np.float64)
    u = gl / np.linalg.norm(gl, axis=-1, keepdims=True)
    c = smedian(u)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(gl, c[None]), axis=-1), np.sum(gl * c[None], axis=-1)))


def index_lab_dev(idx_path, rows_path):
    """lab_dev per frame of a frame index (lbwseq layout), from the record's gaze_cam of each drive's label rows."""
    rec = Path.home() / "DevelopmentWSL2/gaze-deploy/cache/records/lbw__h_hyb.npz"
    with np.load(idx_path, allow_pickle=False) as z:
        sid = z["stream"]
    with np.load(rows_path, allow_pickle=False) as r:
        rr = r["record_row"]
    with np.load(rec, allow_pickle=False) as z:
        gc = z["gaze_cam"]
        gl = gc[np.maximum(rr, 0)].astype(np.float64)
        del gc
    dev = np.full(len(rr), np.nan)
    for s in np.unique(sid):
        m = np.flatnonzero((sid == s) & (rr >= 0))
        dev[m] = label_dev(gl[m])
    return dev


def labcheck():
    """lab_dev of lbwseq's tune index (build_orch/scratch/sealed2/lbwseq_tune_check) against streams/lbw_tune.npz."""
    d = WT / "build_orch/scratch/sealed2/lbwseq_tune_check"
    dev = index_lab_dev(d / "lbw_tunechk.npz", d / "rows_lbw_tunechk.npz")
    with np.load(WT / "build_engine/streams/lbw_tune.npz", allow_pickle=False) as z:
        ref = z["lab_dev"]
    both = np.isfinite(dev) & np.isfinite(ref)
    out = dict(frames=int(len(dev)), finite_equal=bool(np.array_equal(np.isfinite(dev), np.isfinite(ref))),
               max_abs_diff=float(np.abs(dev[both] - ref[both]).max()))
    print(json.dumps(out))
    return out


# ------------------------------------------------------------------------------------------------ build
def base_stream():
    """The sealed LBW frame index as an engine stream skeleton (every FRAME field NaN, kind -1 / 0 / 1 as the index)."""
    with np.load(SEAL / "lbw_sealed.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in ("stream", "seg", "t", "kind")}
        meta = json.loads(str(z["meta"]))
    n = len(d["t"])
    d["lab_dev"] = index_lab_dev(SEAL / "lbw_sealed.npz", SEAL / "rows_lbw_sealed.npz")
    for k, shp in (("gaze", 3), ("ray", 3), ("head_R", 9), ("lid", 2), ("face_box", 4), ("eye_px", 2), ("lm_box", 4)):
        d[k] = np.full((n, shp), np.nan)
    d["eye_ok"] = np.zeros((n, 2), bool)
    for k in ("resid", "r_drowsy", "head_pitch", "iod_px", "mar"):
        d[k] = np.full(n, np.nan)
    d["w"], d["h"] = np.full(n, 640.0), np.full(n, 480.0)
    d["meta"], d["events"] = meta, []
    return d


def _devseq(line):
    from tools.gaze_eval import devseq as DS
    p = DEVSEQ[line]
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        q = {k: z[k] for k in z.files if k != "meta"}
    DS.STREAMS, DS.G5 = SEAL, SEAL
    seqs = DS.plan("lbw_sealed", tuple(meta["classes"]), float(meta.get("period_ms", 0.0)))
    planned = sum(len(s["frames"]) for s in seqs)
    if meta.get("test") or len(q["frame"]) != planned or meta.get("sequences") != len(seqs):
        raise SystemExit(f"{p}: not a complete run ({len(q['frame'])} rows vs {planned} planned)")
    lens = np.full((len(q["frame"]), 4), np.nan)
    pos = {int(f): i for i, f in enumerate(q["frame"])}
    for s in seqs:
        lens[[pos[int(f)] for f in s["frames"]]] = np.asarray(s["lens"][:4], np.float64)
    q["lens"] = lens
    return q, meta


def build(line, procs=6):
    from tools.gaze_eval import g5_combo as GC
    from tools.gaze_eval import g5_devpath as P
    from tools.gaze_eval import g5_fullchan as FC
    d = base_stream()
    q, meta = _devseq(line)
    fr = q["frame"]
    fl = q["flags"].astype(int)
    face = (q["ran"] == 1) & ((fl & 1) > 0)
    cov = np.zeros(len(d["t"]), bool)
    cov[fr] = True
    d["kind"][fr] = np.where(face, 1, 0)
    for k in ("ray", "head_R", "lid", "face_box", "lm_box", "eye_px", "iod_px"):
        v = q[k].astype(np.float64)
        v[~face] = np.nan
        d[k][fr] = v
    d["mar"][fr] = np.where(face, FC.mar_of(q["lm"]), np.nan)
    diag = dict(line=line, devseq=str(DEVSEQ[line].relative_to(WT)), devseq_lib=meta["variant"]["lib"], period_ms=meta.get("period_ms"),
                frames_run=int(len(fr)), device_face=int(face.sum()))
    if line == "C":
        g = q["gaze"].astype(np.float64)
        g[~face | ((fl & 2) == 0)] = np.nan
        d["gaze"][fr] = g
        d["eye_ok"][fr] = np.stack([(fl & 0x08) > 0, (fl & 0x10) > 0], 1) & face[:, None]
        lid = d["lid"][fr]
        d["r_drowsy"][fr] = np.where(np.isfinite(lid).all(1), 0.5 * (lid[:, 0] + lid[:, 1]), np.nan)
        drop = ~cov & (d["kind"] >= 0)               # label frames the 196 ms board period never saw: no observation
        d["kind"][drop] = -1
        diag["dropped_by_board_period"] = int(drop.sum())
    else:
        lm_e = np.where(face[:, None, None], q["lm"], np.nan).astype(np.float32)
        lm_r = np.where(face[:, None, None], q["lm_mesh"], np.nan).astype(np.float32)
        ch = [FC.eye_block(lm_r[i:i + 8000]) for i in range(0, len(fr), 8000)]
        eok = np.concatenate([c["eye_ok"] for c in ch]) & face[:, None]
        em = np.concatenate([FC.ear_of(lm_r[i:i + 8000]) for i in range(0, len(fr), 8000)])
        em[~face] = np.nan
        lid = 0.5 * (d["lid"][fr] + em)                     # FMEAN
        d["lid"][fr] = lid
        d["r_drowsy"][fr] = np.where(np.isfinite(lid).all(1), 0.5 * (lid[:, 0] + lid[:, 1]), np.nan)
        d["eye_ok"][fr] = eok
        with np.load(V9W, allow_pickle=False) as z:
            Wz = {k: z[k] for k in z.files}
        Fv, iod, Hv, ray9, okv = P.v9_inputs(lm_e, q["ray"], q["head_R"], q["flags"])
        okv &= face
        gV = np.full((len(fr), 3), np.nan)
        i = np.flatnonzero(okv)
        gV[i] = P.v9_predict(Wz, "all", Fv[i], Hv[i], ray9[i])
        X, V, Hr, ray_b, okb, _ = P.r192_features(lm_e, lm_r, q["lens"], procs)
        okb &= face
        gB = np.full((len(fr), 3), np.nan)
        i = np.flatnonzero(okb)
        gB[i] = P.chead_predict("bins_gate", X[i], V[i], Hr[i], ray_b[i], CHEAD)
        e1, _, both = GC.combine(gV, gB)
        d["gaze"][fr] = e1
        diag.update(v9_valid=int(np.isfinite(gV).all(1).sum()), bins_valid=int(np.isfinite(gB).all(1).sum()), e1_both=int(both.sum()),
                    frame_gaze_note="FRAME gaze of this library is the shipped pair; the E1 gaze is computed from the device fields")
    out = {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
    out["cov"] = cov
    out["meta"] = np.array(json.dumps(d["meta"]))
    out["diag"] = np.array(json.dumps(diag))
    tmp = BUILT[line].with_name(BUILT[line].stem + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, BUILT[line])
    print(json.dumps(diag), flush=True)


# ------------------------------------------------------------------------------------------------ replay
def load_built(line):
    with np.load(BUILT[line], allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"], d["events"] = json.loads(str(d["meta"])), []
    d["diag"] = json.loads(str(d["diag"]))
    return d


def config(line):
    from dms import config as Cf
    head = subprocess.run(["git", "-C", str(WT), "show", "HEAD:dms/config_default.json"], capture_output=True, text=True, check=True).stdout
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        f.write(head)
    cfg = Cf.load(f.name)
    os.unlink(f.name)
    if GAIN[line] is not None:
        cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(GAIN[line])
    return cfg


def _run(sid):
    from dms import streams as S
    from dms.frame import Context
    from tools import engine_replay as ER
    d, cfg, sls = _G["d"], _G["cfg"], _G["sls"]
    sl = sls[sid]
    outs = S.run_stream(d, sl, cfg, ctx_fn=lambda i: Context(speed_kmh=math.nan))[0]
    a, b = sl[0]
    ev = [dict(type=e.type, t=float(e.t), onset=float(e.t_start), value=float(e.value) if isinstance(e.value, (int, float)) else None,
               detail=str(e.detail), audible=bool(e.audible)) for o in outs for e in o.events]
    cal = np.array([bool(o.calibrated) for o in outs])
    iv = ER.intervals(outs, float(d["t"][b - 1]))
    return sid, dict(ev=ev, cal=cal, iv=iv)


def episodes(t, dev, theta, gap=GAP, period=0.2):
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


def replay(line, holds=("short", "1s"), workers=4):
    from dms import streams as S
    from tools import engine_replay as ER
    from tools.gaze_eval import g5_fullchan as FC
    from tools.gaze_eval.g5_ds_extra import rate
    d0 = load_built(line)
    cfg = config(line)
    td = cfg["decision"]["true_deg"]
    lab_sls = S.stream_slices(d0)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.setdefault("lines", {})
    for hm in holds:
        FC.HOLD_MAX[0] = hm
        d, _, src = FC.hold(d0, None, TICK[line])
        d["meta"], d["events"] = d0["meta"], []
        sls = S.stream_slices(d)
        _G.update(d=d, cfg=cfg, sls=sls)
        per = ER.run_pool(_run, sorted(sls), workers)
        _G.clear()
        drives = {x[0]: x for x in d0["meta"]["drives"]}
        rec = dict(warnings=0, false=0, types={}, face_lost=0, hours_cal=0.0, hours_cov=0.0, closure=[], ep={f">={x:g}s": [0, 0] for x in DURS},
                   false_events=[])
        for sid in sorted(sls):
            r = per[sid]
            a, b = lab_sls[sid][0]
            t, dv, kd = d0["t"][a:b], d0["lab_dev"][a:b], d0["kind"][a:b]
            lab = np.isfinite(dv)                                     # every label frame (the record rows), held or not, seen or not
            tl, dl = t[lab], dv[lab]
            ha, hb = sls[sid][0]
            ht = d["t"][ha:hb]
            ci = np.clip(np.searchsorted(ht, tl + 1e-9, "right") - 1, 0, len(r["cal"]) - 1)
            cl = r["cal"][ci] & (tl >= ht[0])
            dt = np.diff(tl)
            rec["hours_cal"] += float(dt[(dt <= GAP) & cl[:-1]].sum() / 3600)
            rec["hours_cov"] += float(dt[dt <= GAP].sum() / 3600)
            for e in r["ev"]:
                k = e["type"] + (f":{e['detail']}" if e["type"] in ("UNRESPONSIVE", "LONG_GLANCE") and e["detail"] else "")
                rec["types"][k] = rec["types"].get(k, 0) + 1
                if e["type"] in ("LONG_GLANCE", "VATS"):
                    rec["warnings"] += 1
                    w = (tl >= e["t"] - FALSE_WIN[0] - 1e-9) & (tl <= e["t"] + FALSE_WIN[1] + 1e-9)
                    if not (dl[w] >= LABEL_TH).any():
                        rec["false"] += 1
                        rec["false_events"].append(dict(drive=drives[sid][1], type=e["type"], zone=e["detail"], t=round(e["t"], 2)))
                if e["type"] == "FACE_LOST":
                    rec["face_lost"] += 1
                if e["type"] in ("MICROSLEEP", "SLEEP") or (e["type"] == "UNRESPONSIVE" and e["detail"] == "eyes_closed"):
                    m = (ht >= e["t"] - 5.0) & (ht <= e["t"])
                    lid = d["lid"][ha:hb][m]
                    rd = d["r_drowsy"][ha:hb][m]
                    rec["closure"].append(dict(drive=drives[sid][1], driver=drives[sid][2], type=e["type"], t=round(e["t"], 2),
                                               onset=None if e["onset"] is None else round(e["onset"], 2), value=e["value"],
                                               ear_min_right=float(np.nanmin(lid[:, 0])) if np.isfinite(lid[:, 0]).any() else None,
                                               ear_min_left=float(np.nanmin(lid[:, 1])) if np.isfinite(lid[:, 1]).any() else None,
                                               r_drowsy_min=float(np.nanmin(rd)) if np.isfinite(rd).any() else None,
                                               recorded_closed_frames=None))
            for e0, e1 in episodes(tl, dl, LABEL_TH):
                i = min(max(np.searchsorted(ht, e0 + 1e-9, "right") - 1, 0), len(r["cal"]) - 1)
                if not r["cal"][i]:
                    continue
                hit = any(ta <= e1 and tb >= e0 for ta, tb, _ in r["iv"])
                for x in DURS:
                    if e1 - e0 >= x - 1e-9:
                        rec["ep"][f">={x:g}s"][0] += 1
                        rec["ep"][f">={x:g}s"][1] += int(hit)
        g = cfg["decision"]["gain"]
        key = f"{line}@hold{TICK[line] * 1000:g}ms-{hm}"
        res["lines"][key] = dict(
            line=line, tick_s=TICK[line], hold_max=hm, boundaries_deg=[round(g[i] * td[i], 2) for i in range(4)], gain=list(g),
            close_on_off=[cfg["drowsy"]["close_on"], cfg["drowsy"]["close_off"]], look_down_deg=cfg["drowsy"].get("look_down_deg"),
            drives=len(sls), hours_calibrated=round(rec["hours_cal"], 4), hours_covered=round(rec["hours_cov"], 4),
            recall_theta20={k: dict(n=v[0], warned=v[1]) for k, v in rec["ep"].items()},
            warnings=rec["warnings"], warnings_rate=rate(rec["warnings"], rec["hours_cal"]),
            false_lbw_unsupported=rate(rec["false"], rec["hours_cal"]), false_events=rec["false_events"],
            event_types=rec["types"], face_lost=rec["face_lost"], face_lost_per_h_covered=rec["face_lost"] / rec["hours_cov"] if rec["hours_cov"] else None,
            closure_alerts=rec["closure"], build=d0["diag"],
            label="host device-path (FRAME fields of the host twin, devseq sequence mode); Python engine, speed unknown; REPORT, not a choice")
        r_ = res["lines"][key]
        print(key, "recall", {k: f"{v['warned']}/{v['n']}" for k, v in r_["recall_theta20"].items()}, "warn", rec["warnings"], "false", rec["false"],
              f"/ {rec['hours_cal']:.3f} h", "FL", rec["face_lost"], "closure", len(rec["closure"]), "types", rec["types"], flush=True)
        res.update(doc=__doc__.split("\n")[0], note="REPORT, not a choice: no fit, threshold or choice may use these numbers")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_name(OUT.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1) + "\n")
        os.replace(tmp, OUT)
        del d, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("labcheck", "build", "replay"))
    ap.add_argument("--line", choices=("E1", "C"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    if a.stage == "labcheck":
        labcheck()
    elif a.stage == "build":
        build(a.line, a.procs)
    else:
        replay(a.line, workers=a.workers)


if __name__ == "__main__":
    main()
