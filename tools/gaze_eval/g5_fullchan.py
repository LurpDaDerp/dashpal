"""G5 full-channel device-path replay: every engine input from the F4 board's FRAME fields (host build of the firmware library,
devseq f4 sequence mode), not only the gaze channel. Python engine, product configuration, speed unknown.

Per stream frame that devseq ran (build_models/gaze/devseq/seq_f4 + seq_f4_rest; tracker reset per sequence / clip):
  kind      1 where the device found a face (FRAME flag FACE), else 0 (recorded no-data slots stay no-data)
  gaze      V9_R192 from the device's merged landmarks, ray and head_R (LBW: the driver's CV-fold ridge; 100-Driver: the
            all-row ridge), NaN where V9's inputs are invalid
  head_R, ray, lid, eye_ok, face_box, lm_box, eye_px, iod_px: the FRAME fields as the firmware wrote them
            (mpg_measure.c: lid = EAR per eye, mpg_ear; head_R from the face matrix of the R192 mesh, mpg_matrix_head;
            eye_ok from visibility, eye width and lid crossing)
  r_drowsy  0.5 (EAR_r + EAR_l) where both are finite (mpg_measure.c, MPG_M_R_DROWSY); NaN otherwise
  mar       |13-14| / |61-291|, 3-D on the merged landmarks with x W, y H, z W (mpg_measure.c), W x H = 640 x 480 (the view)
  resid     NaN (the engine ignores it while runtime.resid_max is inf); head_pitch NaN (FRAME head_pitch_deg is not an engine
            input: the runtime takes head pitch from head_R)
  w, h      640, 480

Variants (all on the same frames and counting; tools/engine_replay.py jobs):
  R   recorded stream, today's pair, down 13.62 (today's reproduction)
  G   recorded stream, gaze = V9_R192 device-path (NaN on device no-face frames), down 8 (the earlier gaze-only replay)
  F   full channel as above, down 8
  FL  full channel with the recorded lids (lid, r_drowsy, eye_ok) where the recording has a face, down 8 (attribution)
  FM  full channel with the whole mpg_measure eye block (visibility, eye width, lid_sep, eye_ok, EAR / lid / r_drowsy) on the mesh's own
      points (lm_mesh), down 8, default close_on (F4 route ii); FME: only EAR moved (eye_ok as F); FMVE1: FM with E1 gaze; FMEANE1: FMEAN with E1 gaze; FMEAN: EAR per eye = mean of merged and lm_mesh EAR,
      eye_ok as FM; FMC: FM with --close-on / --close-off
  FC  full channel with drowsy.close_on / close_off given on the command line (a test of a proposed value; the config is unchanged)

    .venv/bin/python -B -m tools.gaze_eval.g5_fullchan build|replay|ear|closemap [--variants R,G,F,FL,FC --close-on x --close-off y] [--workers 3]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os

import numpy as np

from tools.gaze_eval import g5_devpath as P
from tools.gaze_eval import g5_engine as GE

G5 = GE.G5
DIRS = (P.DEVSEQ, P.DEVSEQ.parent / "seq_f4_rest")
OUT = P.WT / "tools/models/gaze/results/rt3/g5_fullchan.json"
FIELDS = ("frame", "ran", "flags", "gaze", "ray", "head_R", "lid", "eye_px", "iod_px", "face_box", "lm_box", "eye_ok", "lm", "lm_mesh")
BOUND = dict(C=13.62, R=13.62, G=8.0, F=8.0, FL=8.0, FC=8.0, FM=8.0, FME=8.0, FMV=8.0, FMVE1=8.0, FMC=8.0, FMEAN=8.0, FMEANE1=8.0, FMAP=8.0)
EAR_IDX = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))   # mpg_measure.c EAR_IDX (right, left)
E1GAZE = [False]   # --e1: any variant with E1 gaze (unit V9 + unit bins_gate, device path)
CLOSE_FC = [None, None]                # FC: full channel with drowsy.close_on / close_off from --close-on / --close-off (a test, not the config)
VW, VH = 640.0, 480.0


SEQ = ["f4"]       # build --seq c: today's production C path (devseq seq_c_e960939: the e960939 twin of output_c.img 59abdc9e)
DIRS_C = (P.DEVSEQ.parent / "seq_c_e960939", P.DEVSEQ.parent / "seq_c_e960939_lr")


def built_path(name, seq=None):
    seq = seq or SEQ[0]
    return G5 / (f"fullchan_{name}.npz" if seq == "f4" else f"fullchan_{seq}_{name}.npz")


RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
OUTER, INNER, IRIS = (33, 263), (133, 362), (468, 473)
UPPER_MID, LOWER_MID = (159, 386), (145, 374)


def eye_block(lm, eye_min_px=10.0, lid_cross_tol=0.05):
    """mpg_measure.c eye block (visibility, eye width, lid_sep, eye_ok, EAR) on landmarks (n, 478, 3) normalised to the view."""
    lm = lm.astype(np.float64)
    X, Y = lm[..., 0] * VW, lm[..., 1] * VH
    def dx(a, b): return X[:, a] - X[:, b]
    def dy(a, b): return Y[:, a] - Y[:, b]
    ux0, uy0 = dx(263, 33), dy(263, 33)
    iod = np.hypot(ux0, uy0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uy = ux0 / iod, uy0 / iod
        sbx = 0.5 * (dx(168, 33) + dx(6, 33)); sby = 0.5 * (dy(168, 33) + dy(6, 33))
        sb = sbx * ux + sby * uy
        vis, eyew, lsep, eok, ear = (np.zeros((len(lm), 2)) for _ in range(5))
        for e in (0, 1):
            si = dx(IRIS[e], 33) * ux + dy(IRIS[e], 33) * uy
            hidden = (sb < si) if e == 0 else (sb > si)
            idx = RIGHT_EYE if e == 0 else LEFT_EYE
            px = X[:, idx] - X[:, [idx[0]]]; py = Y[:, idx] - Y[:, [idx[0]]]
            a = 0.5 * (px * np.roll(py, -1, 1) - np.roll(px, -1, 1) * py).sum(1) / (iod * iod)
            sg = np.sign(a)
            folded = sg != (-1.0 if e == 0 else 1.0)
            bad = ~np.isfinite(a) | ~np.isfinite(sb)
            v = ~hidden & ~(folded | bad)
            ax0, ay0 = dx(INNER[e], OUTER[e]), dy(INNER[e], OUTER[e])
            w = np.hypot(ax0, ay0)
            axx, axy = ax0 / w, ay0 / w
            nx, ny = (-axy, axx) if e == 0 else (axy, -axx)
            ls = (dx(LOWER_MID[e], UPPER_MID[e]) * nx + dy(LOWER_MID[e], UPPER_MID[e]) * ny) / w
            vis[:, e], eyew[:, e], lsep[:, e] = v, w, ls
            eok[:, e] = v & (w >= eye_min_px) & (ls >= -lid_cross_tol)
            p = EAR_IDX[e]
            d_ = lambda i, j: np.hypot(X[:, p[i]] - X[:, p[j]], Y[:, p[i]] - Y[:, p[j]])
            ear[:, e] = (d_(1, 5) + d_(2, 4)) / (2 * d_(0, 3))
    return dict(vis=vis.astype(bool), eye_w=eyew, lid_sep=lsep, eye_ok=eok.astype(bool), ear=ear)


def ear_of(lm):
    """mpg_ear (mpg_measure.c): per eye (|p1-p5| + |p2-p4|) / (2 |p0-p3|), 2-D pixel distances in the 640 x 480 view."""
    out = []
    for p in EAR_IDX:
        q = lm[:, list(p), :2].astype(np.float64) * [VW, VH]

        def dd(a, b):
            return np.linalg.norm(q[:, a] - q[:, b], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((dd(1, 5) + dd(2, 4)) / (2 * dd(0, 3)))
    return np.stack(out, 1)


def mar_of(lm):
    """mpg_measure.c mar on normalised landmarks (n, 478, 3)."""
    s = np.array([VW, VH, VW])
    m = lm[:, [13, 14, 61, 291]].astype(np.float64) * s

    def d3(a, b):
        return np.linalg.norm(m[:, a] - m[:, b], axis=1)
    mouth = d3(2, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mouth > 1e-9, d3(0, 1) / mouth, np.nan)


def load_rows(name, nf):
    """Device rows of one stream from every devseq directory that holds it (first directory wins on a frame)."""
    have = np.zeros(nf, bool)
    parts = []
    for dd in (DIRS if SEQ[0] == "f4" else DIRS_C):
        p = dd / f"{name}.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("test"):
                raise SystemExit(f"{p}: test run")
            fr = z["frame"]
            new = ~have[fr]
            parts.append({k: z[k][new] for k in FIELDS})
            have[fr[new]] = True
            parts[-1]["classes"] = meta["classes"]
    return parts, have


def build(names):
    from dms import streams as S
    if SEQ[0] == "c":
        return build_c(names)
    store, nets, Wz = P.load_heads()
    fold_of = store["lbw_fold_of"]
    diag = {}
    for name in names:
        d = S.load(S.STREAMS / f"{name}.npz")
        nf = len(d["t"])
        parts, cov = load_rows(name, nf)
        out = dict(cov=cov, kind=d["kind"].copy(), gaze=np.full((nf, 3), np.nan), ray=np.full((nf, 3), np.nan), head_R=np.full((nf, 9), np.nan),
                   lid=np.full((nf, 2), np.nan), lid_mesh=np.full((nf, 2), np.nan), r_drowsy_mesh=np.full(nf, np.nan), eye_ok_mesh=np.zeros((nf, 2), bool),
                   eye_w_mesh=np.full((nf, 2), np.nan), eye_ok=np.zeros((nf, 2), bool), r_drowsy=np.full(nf, np.nan), mar=np.full(nf, np.nan),
                   face_box=np.full((nf, 4), np.nan), lm_box=np.full((nf, 4), np.nan), eye_px=np.full((nf, 2), np.nan), iod_px=np.full(nf, np.nan))
        subj = P.lbw_subject_of_sid(name) if name == "lbw_tune" else None
        for q in parts:
            fr = q["frame"]
            face = (q["ran"] == 1) & ((q["flags"].astype(int) & 1) > 0)
            out["kind"][fr] = np.where(face, 1, 0)
            for k in ("ray", "head_R", "lid", "face_box", "lm_box", "eye_px", "iod_px"):
                v = q[k].astype(np.float64)
                v[~face] = np.nan
                out[k][fr] = v
            fl = q["flags"].astype(int)       # FRAME EYE_OK_R / EYE_OK_L (mpg_measure on the merged points), not the eye net's own ok flags
            out["eye_ok"][fr] = np.stack([(fl & 0x08) > 0, (fl & 0x10) > 0], 1) & face[:, None]
            ch = [eye_block(q["lm_mesh"][i:i + 8000]) for i in range(0, len(fr), 8000)]   # chunks: bounded float64 copies
            eb = {k: np.concatenate([c[k] for c in ch]) for k in ch[0]} if ch else dict(eye_ok=np.zeros((0, 2), bool), eye_w=np.zeros((0, 2)))
            # the whole mpg_measure eye block on the mesh's own points (F4 route ii)
            out["eye_ok_mesh"][fr] = eb["eye_ok"] & face[:, None]
            ew = eb["eye_w"].copy()
            ew[~face] = np.nan
            out["eye_w_mesh"][fr] = ew
            em = np.concatenate([ear_of(q["lm_mesh"][i:i + 8000]) for i in range(0, len(fr), 8000)]) if len(fr) else np.zeros((0, 2))
            em[~face] = np.nan
            out["lid_mesh"][fr] = em
            bm = np.isfinite(em).all(1)
            out["r_drowsy_mesh"][fr] = np.where(bm, 0.5 * (em[:, 0] + em[:, 1]), np.nan)
            lid = out["lid"][fr]
            both = np.isfinite(lid).all(1)
            out["r_drowsy"][fr] = np.where(both, 0.5 * (lid[:, 0] + lid[:, 1]), np.nan)
            out["mar"][fr] = np.where(face, mar_of(q["lm"]), np.nan)
            lm_e = np.where(face[:, None, None], q["lm"], np.nan).astype(np.float32)
            Fv, iod, Hv, ray9, okv = P.v9_inputs(lm_e, q["ray"], q["head_R"], q["flags"])
            fk = np.array([f"cv{fold_of[subj[int(s)]]}" for s in d["stream"][fr]]) if subj else np.full(len(fr), "all")
            g = np.full((len(fr), 3), np.nan)
            for k in np.unique(fk):
                i = np.flatnonzero((fk == k) & okv & face)
                if len(i):
                    g[i] = P.v9_predict(Wz, k, Fv[i], Hv[i], ray9[i])
            out["gaze"][fr] = g
            del lm_e, Fv, Hv
        # check against the gaze-only file on recorded face frames
        with np.load(G5 / "gaze_V9_R192_dp.npz", allow_pickle=False) as z:
            g0 = z[name]
        both = np.isfinite(g0).all(1) & np.isfinite(out["gaze"]).all(1)
        rec_face = (d["kind"] == 1) & cov
        dev_face = (out["kind"] == 1) & cov
        diag[name] = dict(frames=nf, covered=int(cov.sum()), observed=int((d["kind"] >= 0).sum()),
                          recorded_face=int(rec_face.sum()), device_face=int(dev_face.sum()),
                          device_face_on_recorded_face=float(dev_face[rec_face].mean()) if rec_face.any() else None,
                          device_face_on_recorded_noface=int((dev_face & (d["kind"] == 0)).sum()),
                          gaze_max_diff_vs_gaze_only_file=float(np.abs(out["gaze"][both] - g0[both]).max()) if both.any() else None,
                          gaze_valid_on_device_face=float(np.isfinite(out["gaze"][dev_face]).all(1).mean()) if dev_face.any() else None,
                          classes=sorted({c for q in parts for c in q["classes"]}))
        tmp = built_path(name).with_name(built_path(name).stem + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, built_path(name))
        print(name, json.dumps(diag[name]), flush=True)
        del d, parts, out
    return diag


def build_c(names):
    """Today's production C path: every FRAME field as the board sends it (gaze = the shipped head pair's FRAME gaze, lid = the
    board's per-eye EAR, eye_ok = FRAME EYE_OK bits), MAR from the board's landmarks (as the F4 build)."""
    from dms import streams as S
    diag = {}
    for name in names:
        d = S.load(S.STREAMS / f"{name}.npz")
        nf = len(d["t"])
        parts, cov = load_rows(name, nf)
        out = dict(cov=cov, kind=d["kind"].copy(), gaze=np.full((nf, 3), np.nan), ray=np.full((nf, 3), np.nan), head_R=np.full((nf, 9), np.nan),
                   lid=np.full((nf, 2), np.nan), eye_ok=np.zeros((nf, 2), bool), r_drowsy=np.full(nf, np.nan), mar=np.full(nf, np.nan),
                   face_box=np.full((nf, 4), np.nan), lm_box=np.full((nf, 4), np.nan), eye_px=np.full((nf, 2), np.nan), iod_px=np.full(nf, np.nan))
        for q in parts:
            fr = q["frame"]
            fl = q["flags"].astype(int)
            face = (q["ran"] == 1) & ((fl & 1) > 0)
            out["kind"][fr] = np.where(face, 1, 0)
            for k in ("ray", "head_R", "lid", "face_box", "lm_box", "eye_px", "iod_px", "gaze"):
                v = q[k].astype(np.float64)
                v[~face] = np.nan
                out[k][fr] = v
            g = out["gaze"][fr]
            g[(fl & 0x2) == 0] = np.nan          # FRAME GAZE bit
            out["gaze"][fr] = g
            out["eye_ok"][fr] = np.stack([(fl & 0x08) > 0, (fl & 0x10) > 0], 1) & face[:, None]
            lid = out["lid"][fr]
            both = np.isfinite(lid).all(1)
            out["r_drowsy"][fr] = np.where(both, 0.5 * (lid[:, 0] + lid[:, 1]), np.nan)
            out["mar"][fr] = np.where(face, mar_of(q["lm"]), np.nan)
        rec_face = (d["kind"] == 1) & cov
        dev_face = (out["kind"] == 1) & cov
        diag[name] = dict(seq="c", frames=nf, covered=int(cov.sum()), observed=int((d["kind"] >= 0).sum()), recorded_face=int(rec_face.sum()),
                          device_face=int(dev_face.sum()), device_face_on_recorded_face=float(dev_face[rec_face].mean()) if rec_face.any() else None,
                          gaze_valid_on_device_face=float(np.isfinite(out["gaze"][dev_face]).all(1).mean()) if dev_face.any() else None,
                          classes=sorted({c for q in parts for c in q["classes"]}))
        tmp = built_path(name).with_name(built_path(name).stem + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, built_path(name))
        print(name, json.dumps(diag[name]), flush=True)
    return diag


def variant_stream(name, v):
    """The engine stream of one variant (the recorded stream with fields replaced)."""
    from dms import streams as S
    d = S.load(S.STREAMS / f"{name}.npz")
    if v == "R":
        return d, None
    if v == "G":
        with np.load(G5 / "gaze_V9_R192_dp.npz", allow_pickle=False) as z:
            d["gaze"] = z[name].astype(np.float64)
        return d, None
    with np.load(built_path(name, "c" if v == "C" else "f4"), allow_pickle=False) as z:
        b = {k: z[k] for k in z.files}
    cov = b["cov"]
    rec_kind, rec_lid, rec_rd, rec_eok = d["kind"].copy(), d["lid"].copy(), d["r_drowsy"].copy(), d["eye_ok"].copy()
    for k in ("kind", "gaze", "ray", "head_R", "lid", "eye_ok", "r_drowsy", "mar", "face_box", "lm_box", "eye_px", "iod_px"):
        d[k][cov] = b[k][cov]
    d["resid"][cov] = np.nan
    d["head_pitch"][cov] = np.nan
    if v == "C":
        # frames the C board never saw (dropped by the 196 ms board period inside a covered segment) become no-observation
        # rows: score C with --hold-ms 196 so the engine gets the board's frames on the board's tick
        segkey = d["stream"].astype(np.int64) * 100000 + d["seg"].astype(np.int64)
        touched = np.isin(segkey, np.unique(segkey[cov]))
        drop = touched & ~cov & (d["kind"] >= 0)
        d["kind"][drop] = -1
    d["w"][cov] = VW
    d["h"][cov] = VH
    if v in ("FM", "FME", "FMV", "FMVE1", "FMC", "FMEAN", "FMEANE1", "FMAP"):  # EAR as mpg_ear on the R192 mesh's own points (lm_mesh); FM*: also eye_ok (whole eye block)
        d["lid"][cov], d["r_drowsy"][cov] = b["lid_mesh"][cov], b["r_drowsy_mesh"][cov]
        if v != "FME":
            d["eye_ok"][cov] = b["eye_ok_mesh"][cov]
    if v in ("FMEAN", "FMEANE1"):         # EAR per eye = mean of the merged-point EAR and the lm_mesh EAR; eye_ok as FM
        lm_ = 0.5 * (b["lid"][cov] + b["lid_mesh"][cov])
        d["lid"][cov] = lm_
        both = np.isfinite(lm_).all(1)
        d["r_drowsy"][cov] = np.where(both, 0.5 * (lm_[:, 0] + lm_[:, 1]), np.nan)
    if v == "FMAP":                       # EAR per eye = g5_earmap's fitted map of (merged EAR, mesh EAR[, eye width]); eye_ok as FM
        form, kind = os.environ["G5_EARMAP"].split(":")  # e.g. P2:cv (driver-grouped CV maps) or P2:all (the all-tune map)
        with np.load(G5 / f"earmap_{form}.npz", allow_pickle=False) as z:
            lm_ = z[f"{name}__{kind}"][cov]
        d["lid"][cov] = lm_
        both = np.isfinite(lm_).all(1)
        d["r_drowsy"][cov] = np.where(both, 0.5 * (lm_[:, 0] + lm_[:, 1]), np.nan)
    if v in ("FMVE1", "FMEANE1") or E1GAZE[0]:  # gaze E1 = unit V9 + unit bins_gate (device path); bins_gate invalid -> V9 alone
        from tools.gaze_eval import g5_combo as CB
        with np.load(G5 / "gaze_bins_gate_ship_dp.npz", allow_pickle=False) as z:
            gb = z[name].astype(np.float64)
        e1, _, _ = CB.combine(d["gaze"], gb)
        d["gaze"] = e1
    if v == "FL":
        rf = cov & (rec_kind == 1)
        d["lid"][rf], d["r_drowsy"][rf], d["eye_ok"][rf] = rec_lid[rf], rec_rd[rf], rec_eok[rf]
        nf_ = cov & (rec_kind != 1) & (d["kind"] == 1)
        d["lid"][nf_], d["r_drowsy"][nf_] = np.nan, np.nan
    return d, cov


_CAP = {}


def _capture(orig):
    def rs(*a, **k):
        r = orig(*a, **k)
        _CAP["res"] = r
        return r
    return rs


def lbw_job(sid):
    from dms import streams as S
    from tools import engine_replay as ER
    orig = S.run_stream
    S.run_stream = _capture(orig)
    try:
        sid, res = ER.lbw_job(sid)
    finally:
        S.run_stream = orig
    outs = _CAP.pop("res")[0]
    res.pop("glances_raw", None)
    closed = np.array([o.eyes_closed for o in outs], np.int8)
    return sid, (res, closed)


def d100_job(sid):
    from dms import streams as S
    from tools import engine_replay as ER
    orig = S.run_stream
    S.run_stream = _capture(orig)
    try:
        sid, rows = ER.d100_job(sid)
    finally:
        S.run_stream = orig
    res = _CAP.pop("res")
    meta = ER._G["units"][sid]
    segs = [sg for sg in meta["segs"] if sg["seg"] != 0]
    closed = {}
    for r, sg in zip(rows, segs):
        c, aud = ER.count_types(res[sg["seg"]])
        r["counts"] = c
        r["audible"] = aud
        closed[sg["seg"]] = np.array([o.eyes_closed for o in res[sg["seg"]]], np.int8)
    return sid, (rows, closed)


HOLD = [0.0]       # --hold-ms: board tick (s); 0 = the stream's own rows
RIGHT = [0.0]      # --right: right yaw boundary (deg, gain[1]); 0 = the configuration's
SUBSET = []        # --classes: 100-Driver replay on each unit's prefix + these classes only (the C-path scope)


HOLD_MAX = ["1s"]  # --hold-max: '1s' (hold the newest observed frame up to 1 s) or 'short' (up to 1.25 source periods)


def hold_tag():
    return f"@hold{HOLD[0] * 1000:g}ms" + ("-short" if HOLD_MAX[0] == "short" else "")


def hold(d, cov=None, period=0.0735, max_hold=None):
    """Sample-and-hold onto a board tick: per (stream, seg) slice, one row per tick t0 + k * period holding the newest
    observed row (kind >= 0) at or before the tick if it is at most max_hold old, else the newest row (a no-data row).
    No new image information between real frames: the engine timer, sample counts and closure timing run at 1 / period.
    Returns the held stream, the held coverage and src (held row -> source row). Segment 'n' (seconds = n / 7.5) is kept."""
    from dms import streams as S
    n = len(d["t"])
    keys = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n]
    if max_hold is None:
        if HOLD_MAX[0] == "short":           # 1.25 x the source period (median step between consecutive observed rows of a segment)
            o = np.flatnonzero(d["kind"] >= 0)
            dt = np.diff(d["t"][o])
            same = (np.diff(d["stream"][o]) == 0) & (np.diff(d["seg"][o]) == 0) & (dt > 0)
            max_hold = 1.25 * float(np.median(dt[same]))
        else:
            max_hold = 1.0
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
    return out, (cov[src] if cov is not None else None), src


def replay(variants, workers, names=tuple(GE.STREAM_NAMES)):
    from dms import config as Cf
    from dms import streams as S
    from tools import engine_replay as ER
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.setdefault("variants", {})
    for v in variants:
        cfg = Cf.load()
        g = list(cfg["decision"]["gain"])
        g[3] = BOUND[v] / cfg["decision"]["true_deg"][3]
        if RIGHT[0]:
            g[1] = RIGHT[0] / cfg["decision"]["true_deg"][1]
        cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
        rv = dict(down_boundary=BOUND[v], right_boundary=RIGHT[0] or None)
        vkey = v if not HOLD[0] else v + hold_tag()
        if RIGHT[0]:
            vkey += f"@R{RIGHT[0]:g}"
        if SUBSET:
            vkey += "@sub"
            rv["classes"] = list(SUBSET)
        if HOLD[0]:
            rv["hold_s"], rv["hold_max"] = HOLD[0], HOLD_MAX[0]
        if v in ("FC", "FMC") or CLOSE_FC[0] is not None:
            cfg["drowsy"]["close_on"], cfg["drowsy"]["close_off"] = CLOSE_FC
            rv["close_on_off"] = list(CLOSE_FC)
            if v not in ("FC", "FMC"):
                vkey += f"@co{CLOSE_FC[0]:g}"
        if E1GAZE[0]:
            vkey += "@E1"
            rv["gaze"] = "E1"
        closed_all = {}
        clips = []
        for name in names:
            d, cov = variant_stream(name, v)
            nf0 = len(d["t"])
            src = None
            if HOLD[0]:
                d, cov, src = hold(d, cov, HOLD[0])
            sls = S.stream_slices(d)
            nf = len(d["t"])
            cl = np.full(nf, -2, np.int8)
            if name == "lbw_tune":
                ER._G.update(d=d, sls=sls, cfg=cfg, speed=math.nan)
                per = ER.run_pool(lbw_job, sorted(sls), workers)
                for sid, (r, c) in per.items():
                    a, b = sls[sid][0]
                    cl[a:b] = c
                pr = {k: r for k, (r, _) in per.items()}
                rv["lbw"] = dict(pooled=ER.pool_lbw(pr), per_drive={str(k): {kk: vv for kk, vv in r.items() if kk != "glances"} for k, r in pr.items()})
            else:
                units = {u[0]: u[2] for u in d["meta"]["units"]}
                if SUBSET:
                    for sid in list(sls):
                        keep = {sg["seg"] for sg in units[sid]["segs"] if sg["seg"] == 0 or sg["cls"] in SUBSET}
                        sls[sid] = {k: x for k, x in sls[sid].items() if k in keep}
                        units[sid] = dict(units[sid], segs=[sg for sg in units[sid]["segs"] if sg["seg"] in keep and sg["seg"] in sls[sid]])
                        if len(sls[sid]) < 2:
                            del sls[sid]
                covered_cls = None
                if cov is not None:
                    covered_cls = set()
                    for sid, sl in sls.items():
                        for sg in units[sid]["segs"]:
                            if sg["seg"] in sl:
                                a, b = sl[sg["seg"]]
                                obs = d["kind"][a:b] >= 0
                                if cov[a:b][obs].all():
                                    covered_cls.add(sg["cls"])
                ER._G.update(d=d, sls=sls, cfg=cfg, speed=math.nan, units=units)
                rr = ER.run_pool(d100_job, sorted(sls), workers)
                stem = name.replace("d100_tune_", "")
                for sid, (rows, cdict) in rr.items():
                    for seg, c in cdict.items():
                        a, b = sls[sid][seg]
                        cl[a:b] = c
                    for r in rows:
                        r["stem"] = stem
                        r["device_inputs"] = covered_cls is None or r["cls"] in covered_cls
                        clips.append(r)
            ER._G.clear()
            if src is not None:                 # back onto the source rows: the first held copy of each source row
                c0 = np.full(nf0, -2, np.int8)
                first = np.r_[True, src[1:] != src[:-1]]
                c0[src[first]] = cl[first]
                cl = c0
            closed_all[name] = cl
            del d
        if clips:
            rv["d100"] = dict(by_class=ER.pool_d100(clips), clips=len(clips),
                              clip_table_columns=list(clips[0].keys()), clip_table=[list(c.values()) for c in clips],
                              classes_without_device_inputs=sorted({c["cls"] for c in clips if not c["device_inputs"]}))
            tot = {}
            for c in clips:
                for k, n in c["counts"].items():
                    tot.setdefault(c["cls"], {}).setdefault(k, 0)
                    tot[c["cls"]][k] += n
            rv["d100"]["event_counts_by_class"] = tot
        lt = {}
        if "lbw" in rv:
            for r in rv["lbw"]["per_drive"].values():
                for k, n in r["counts"].items():
                    lt[k] = lt.get(k, 0) + n
            rv["lbw"]["event_counts"] = lt
        prev = res["variants"].get(vkey, {})
        prev.update(rv)
        rv = prev
        res["variants"][vkey] = rv
        cp = G5 / f"fullchan_closed_{vkey}.npz"
        tmp = cp.with_name(cp.stem + ".tmp.npz")
        if cp.exists():
            with np.load(cp, allow_pickle=False) as z:
                closed_all = {**{k: z[k] for k in z.files}, **closed_all}
        np.savez_compressed(tmp, **closed_all)
        os.replace(tmp, cp)
        res.update(doc=__doc__.split("\n")[0], label="host device-path (F4 FRAME fields) / recorded; Python engine, product configuration, "
                   "speed unknown")
        tmp = OUT.with_name(OUT.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1) + "\n")
        os.replace(tmp, OUT)
        lp = rv.get("lbw", {}).get("pooled")
        if lp and "lbw_tune" in names:
            print(v, "LBW", json.dumps({k: lp[k] for k in ("warnings", "false_warnings", "microsleep", "sleep", "drowsy_advisories", "unresponsive",
                                                         "face_lost_per_h", "hours_calibrated")}), json.dumps(lt), flush=True)
        if clips:
            bc = rv["d100"]["by_class"]
            for k in ("Drive_Safe_heldout", "Look_Down", "Sleep", "Yawning", "Text_Left", "Text_Right"):
                if k in bc:
                    print("   ", k, json.dumps({kk: bc[k][kk] for kk in ("clips", "detected", "closure_rate", "warnings_per_h", "microsleep_sleep_per_h",
                                                                           "advisories_per_h", "face_share", "no_alert")}),
                          rv["d100"]["event_counts_by_class"].get(k), flush=True)
            print("    without device inputs:", rv["d100"]["classes_without_device_inputs"], flush=True)


def _q(x):
    return dict(n=int(len(x)), median=float(np.median(x)), p5=float(np.percentile(x, 5)), p95=float(np.percentile(x, 95))) if len(x) else dict(n=0)


IOD_BINS = (0, 50, 70, 90, 110, 1e9)


def ear(names, src="merged"):
    """EAR (r_drowsy, mean of both eyes) device vs recorded on the same frames; MAR likewise; open / closed agreement of the
    engine's eyes_closed between F (device lids) and FL (recorded lids, same everything else) and between F and R."""
    from dms import streams as S
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    cz = {}
    for v in ("F", "FL", "R", "FM"):
        p = G5 / f"fullchan_closed_{v}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                cz[v] = {k: z[k] for k in z.files}
    out = res.get("ear", {})
    for name in names:
        d = S.load(S.STREAMS / f"{name}.npz")
        with np.load(built_path(name), allow_pickle=False) as z:
            b = {k: z[k] for k in ("cov", "kind", "r_drowsy", "mar", "iod_px", "lid", "r_drowsy_mesh")}
        if src == "mesh":
            b["r_drowsy"] = b["r_drowsy_mesh"]
        m = b["cov"] & (d["kind"] == 1) & (b["kind"] == 1) & np.isfinite(d["r_drowsy"]) & np.isfinite(b["r_drowsy"]) & (d["r_drowsy"] > 0)
        if name == "lbw_tune":
            subj_of = P.lbw_subject_of_sid(name)
            drv = np.array([subj_of.get(int(s), "?") for s in d["stream"]])
            cls = np.full(len(drv), "lbw")
        else:
            units = {u[0]: u[2] for u in d["meta"]["units"]}
            drv = np.array([units[int(s)]["unit"][0] for s in d["stream"]])
            segcls = {(u[0], sg["seg"]): sg["cls"] for u in d["meta"]["units"] for sg in u[2]["segs"]}
            cls = np.array([segcls.get((int(s), int(g)), "?") for s, g in zip(d["stream"], d["seg"])])
        rr, rd, iod = d["r_drowsy"][m], b["r_drowsy"][m], b["iod_px"][m]
        st = dict(frames=int(m.sum()), recorded=_q(rr), device=_q(rd), ratio_device_over_recorded=_q(rd / rr),
                  corr=float(np.corrcoef(rr, rd)[0, 1]) if m.sum() > 2 else None)
        st["by_face_size_iod_px"] = {f"{lo}-{hi if hi < 1e9 else 'inf'}": dict(recorded=_q(rr[(iod >= lo) & (iod < hi)]), device=_q(rd[(iod >= lo) & (iod < hi)]),
                                                                           ratio=_q((rd / rr)[(iod >= lo) & (iod < hi)]))
                                     for lo, hi in zip(IOD_BINS[:-1], IOD_BINS[1:])}
        per = {}
        for u in np.unique(drv[m]):
            k = drv[m] == u
            per[str(u)] = dict(n=int(k.sum()), rec_median=float(np.median(rr[k])), dev_median=float(np.median(rd[k])), rec_p5=float(np.percentile(rr[k], 5)),
                               dev_p5=float(np.percentile(rd[k], 5)), rec_p95=float(np.percentile(rr[k], 95)), dev_p95=float(np.percentile(rd[k], 95)),
                               rec_p5_over_p70=float(np.percentile(rr[k], 5) / np.percentile(rr[k], 70)),
                               dev_p5_over_p70=float(np.percentile(rd[k], 5) / np.percentile(rd[k], 70)))
        st["per_driver"] = per
        zr = np.concatenate([1 - rr[drv[m] == u] / np.percentile(rr[drv[m] == u], 70) for u in np.unique(drv[m])])
        zd = np.concatenate([1 - rd[drv[m] == u] / np.percentile(rd[drv[m] == u], 70) for u in np.unique(drv[m])])
        st["closed_share_z045_vs_driver_p70"] = dict(recorded=float((zr >= 0.45).mean()), device=float((zd >= 0.45).mean()))
        ratios = np.array([v["dev_median"] / v["rec_median"] for v in per.values()])
        st["per_driver_median_ratio"] = _q(ratios)
        st["per_driver_p5_over_p70"] = dict(recorded=_q(np.array([v["rec_p5_over_p70"] for v in per.values()])),
                                            device=_q(np.array([v["dev_p5_over_p70"] for v in per.values()])))
        mm = m & np.isfinite(d["mar"]) & np.isfinite(b["mar"])
        st["mar"] = dict(recorded=_q(d["mar"][mm]), device=_q(b["mar"][mm]), corr=float(np.corrcoef(d["mar"][mm], b["mar"][mm])[0, 1]) if mm.sum() > 2 else None,
                         share_over_0p6=dict(recorded=float((d["mar"][mm] > 0.6).mean()), device=float((b["mar"][mm] > 0.6).mean())))
        if name != "lbw_tune":
            for c in ("Yawning", "Sleep", "Drive_Safe_heldout"):
                k = mm & (cls == c)
                if k.any():
                    st["mar"][c] = dict(recorded=_q(d["mar"][k]), device=_q(b["mar"][k]),
                                        share_over_0p6=dict(recorded=float((d["mar"][k] > 0.6).mean()), device=float((b["mar"][k] > 0.6).mean())))
                k = m & (cls == c)
                if k.any():
                    st[f"ear_{c}"] = dict(recorded=_q(d["r_drowsy"][k]), device=_q(b["r_drowsy"][k]))
        agree = {}
        dv = "FM" if src == "mesh" else "F"
        for a_, b_ in ((dv, "FL"), (dv, "R")):
            if a_ in cz and b_ in cz and name in cz[a_] and name in cz[b_]:
                x, y = cz[a_][name], cz[b_][name]
                k = m & (x >= 0) & (y >= 0)
                x, y = x[k], y[k]
                n11, n10, n01, n00 = int(((x == 1) & (y == 1)).sum()), int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum()), int(((x == 0) & (y == 0)).sum())
                n = max(1, n11 + n10 + n01 + n00)
                po = (n11 + n00) / n
                pe = ((n11 + n10) * (n11 + n01) + (n00 + n01) * (n00 + n10)) / n ** 2
                agree[f"{a_}_vs_{b_}"] = dict(frames=n, both_closed=n11, device_only_closed=n10, recorded_only_closed=n01, both_open=n00,
                                              agreement=po, kappa=(po - pe) / (1 - pe) if pe < 1 else None,
                                              by_class={c: dict(frames=int((cls[k] == c).sum()), closed_dev=int(((x == 1) & (cls[k] == c)).sum()),
                                                                closed_rec=int(((y == 1) & (cls[k] == c)).sum()),
                                                                both=int(((x == 1) & (y == 1) & (cls[k] == c)).sum())) for c in np.unique(cls[k])})
        st["eyes_closed_agreement"] = agree
        out[name if src == "merged" else f"{name}|mesh"] = st
        print(name, src, json.dumps({k: v for k, v in st.items() if k not in ("per_driver", "by_face_size_iod_px")})[:1500], flush=True)
        print("   by face size", json.dumps({k: (v["recorded"].get("median"), v["device"].get("median"), v["recorded"]["n"]) for k, v in st["by_face_size_iod_px"].items()}), flush=True)
    res["ear"] = out
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)



def close_map(names, close_on=0.45, close_off=0.36, src="merged"):
    """Offline derivation of a device-side close_on: relative closure z = 1 - r / level, level = the driver's 0.7 quantile of r
    over awake frames (LBW: the drive; 100-Driver: the unit's prefix and Drive_Safe_heldout), recorded r vs device r on the same
    frames (both have a face, both finite). z_dev threshold with the same share of closed frames as z_rec >= close_on, per
    set; agreement at that threshold."""
    from dms import streams as S
    zr_all, zd_all, set_all = [], [], []
    for name in names:
        d = S.load(S.STREAMS / f"{name}.npz")
        with np.load(built_path(name), allow_pickle=False) as z:
            b = {k: z[k] for k in ("cov", "kind", "r_drowsy", "r_drowsy_mesh")}
        if src == "mesh":
            b["r_drowsy"] = b["r_drowsy_mesh"]
        m = b["cov"] & (d["kind"] == 1) & (b["kind"] == 1) & np.isfinite(d["r_drowsy"]) & np.isfinite(b["r_drowsy"]) & (d["r_drowsy"] > 0) & (b["r_drowsy"] > 0)
        if name == "lbw_tune":
            unit = d["stream"].astype(str)
            cls = np.full(len(unit), "LBW")
            awake = np.ones(len(unit), bool)
        else:
            units = {u[0]: u[2] for u in d["meta"]["units"]}
            unit = d["stream"].astype(str)
            segcls = {(u[0], sg["seg"]): sg["cls"] for u in d["meta"]["units"] for sg in u[2]["segs"]}
            cls = np.array([segcls.get((int(s), int(g)), "?") for s, g in zip(d["stream"], d["seg"])])
            awake = np.isin(cls, ["prefix", "Drive_Safe_heldout"])
        for u in np.unique(unit[m]):
            k = m & (unit == u)
            ka = k & awake
            if ka.sum() < 20:
                continue
            lr, ld = np.percentile(d["r_drowsy"][ka], 70), np.percentile(b["r_drowsy"][ka], 70)
            zr_all.append(1 - d["r_drowsy"][k] / lr)
            zd_all.append(1 - b["r_drowsy"][k] / ld)
            set_all.append(cls[k])
    zr, zd, cs = np.concatenate(zr_all), np.concatenate(zd_all), np.concatenate(set_all)
    out = {}
    for nm, sel in (("LBW", cs == "LBW"), ("Drive_Safe_heldout", cs == "Drive_Safe_heldout"), ("Sleep", cs == "Sleep"), ("Yawning", cs == "Yawning"),
                    ("Look_Down", cs == "Look_Down")):
        if sel.sum() < 50:
            continue
        a, b_ = zr[sel], zd[sel]
        share = float((a >= close_on).mean())
        thr = float(np.quantile(b_, 1 - share)) if share > 0 else None
        o = dict(frames=int(sel.sum()), rec_closed_share=share, dev_closed_share_at_close_on=float((b_ >= close_on).mean()),
                 dev_close_on_same_share=thr, dev_z_on_rec_closed=_q(b_[a >= close_on]), rec_z_on_rec_closed=_q(a[a >= close_on]))
        for t_ in (0.45, 0.35, 0.30, 0.25, 0.20):
            hit = b_ >= t_
            o[f"at_{t_:.2f}"] = dict(dev_share=float(hit.mean()), recall_of_rec_closed=float(hit[a >= close_on].mean()) if (a >= close_on).any() else None,
                                     dev_closed_not_rec=float((hit & (a < close_off)).mean()))
        out[nm] = o
        print(nm, json.dumps(o), flush=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["close_map" if src == "merged" else "close_map_mesh"] = out
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "replay", "ear", "closemap"))
    ap.add_argument("--variants", default="R,G,F,FL")
    ap.add_argument("--streams", default=",".join(GE.STREAM_NAMES))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--src", choices=("merged", "mesh"), default="merged", help="ear / closemap: device EAR from the merged or the mesh points")
    ap.add_argument("--close-on", type=float, default=None)
    ap.add_argument("--close-off", type=float, default=None)
    ap.add_argument("--seq", choices=("f4", "c"), default="f4", help="build / variant C: which devseq run (c = today's production path)")
    ap.add_argument("--e1", action="store_true", help="replay: E1 gaze for every variant")
    ap.add_argument("--right", type=float, default=0.0, help="replay: right yaw boundary (deg)")
    ap.add_argument("--classes", default="", help="replay: 100-Driver prefix + these classes only")
    ap.add_argument("--hold-max", choices=("1s", "short"), default="1s")
    ap.add_argument("--hold-ms", type=float, default=0.0, help="replay: sample-and-hold every stream onto this board tick (73.5 = F4 at 13.6 fps)")
    a = ap.parse_args()
    HOLD[0] = a.hold_ms / 1000.0
    HOLD_MAX[0] = a.hold_max
    SEQ[0] = a.seq
    RIGHT[0] = a.right
    E1GAZE[0] = a.e1
    SUBSET[:] = [c for c in a.classes.split(",") if c]
    CLOSE_FC[:] = [a.close_on, a.close_off]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.stage == "build":
        diag = build(a.streams.split(","))
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res.setdefault("build", {}).update(diag)
        tmp = OUT.with_name(OUT.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1) + "\n")
        os.replace(tmp, OUT)
    elif a.stage == "ear":
        ear(a.streams.split(","), a.src)
    elif a.stage == "closemap":
        close_map(a.streams.split(","), src=a.src)
    else:
        replay(a.variants.split(","), a.workers, a.streams.split(","))



if __name__ == "__main__":
    main()
