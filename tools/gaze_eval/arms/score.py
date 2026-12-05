"""Score the A3 arms from their stored held-out predictions (arms/run.py) and write results/a3/arms.json.

Every arm and the shipped model (control_s0, float ONNX predictions in results/preds/score_float) are scored on the SAME rows:
the pooled float rows that both predict. Labels:
  - "host float": CV (PROTOCOL 12.1), LOCO and LODO (12.2, 12.3); these decide the section 11 ranking;
  - "host device-path": the reference line on the cached validation subjects (current front end, PROTOCOL 4), each subject
    predicted by the CV model that held it out; SJTUgaze device-path also for LOCO (padding caveat, 12.3). Decides nothing.
Error = per-row angle in the camera frame; headline = mean over subjects. Absolute error only, no offsets.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.arms import data as D

OUT_DIR = D.WT / "build_models/gaze/arms"
RES = D.WT / "tools/models/gaze/results/a3"
CV_SETS = ("lbw", "mpiifacegaze", "sjtugaze", "columbia", "mobilepog", "gaze4hri", "rgbdgaze")


def _blk(pred, label, subject):
    e = G.ang_err(pred, label)
    b = S.error_block(e, subject)
    b.pop("per_subject", None)
    b.update(S.pitch_gain_r(pred, label))
    return b


def _pitch_to_mean(pred, label, subject, tpm):
    y, _ = G.yaw_pitch_deg(pred)
    return S.error_block(G.ang_err(G.vec_from_yaw_pitch(y, tpm), label), subject).get("subject_mean")


def score_arm(pred, d, ship, dev=None, devin=None):
    """pred: dict(cv, loco, lodo, dev_*) arrays over pool rows. ship: shipped float g_cam over pool rows."""
    lab = d["label"].astype(np.float64)
    out = dict(cv={}, loco={}, lodo={})
    sh = dict(cv={}, loco={}, lodo={})
    # CV per set
    for s in CV_SETS:
        m = (d["set"] == s) & (d["fold"] >= 0) & np.isfinite(pred["cv"]).all(1) & np.isfinite(ship).all(1)
        if not m.any():
            continue
        out["cv"][s] = _blk(pred["cv"][m].astype(np.float64), lab[m], d["subject"][m])
        sh["cv"][s] = _blk(ship[m], lab[m], d["subject"][m])
        if s == "lbw":     # PROTOCOL 6 / 12.5: pitch replaced by the training-fold mean pitch of the LBW training rows
            lp = G.yaw_pitch_deg(lab[d["set"] == "lbw"])[1]
            fl = d["fold"][d["set"] == "lbw"]
            tpm_f = {k: float(lp[fl != k].mean()) for k in np.unique(fl)}
            tpm = np.array([tpm_f[k] for k in d["fold"][m]])
            out["cv"][s]["subject_mean_with_pitch_set_to_training_mean"] = _pitch_to_mean(pred["cv"][m].astype(np.float64), lab[m],
                                                                                          d["subject"][m], tpm)
            sh["cv"][s]["subject_mean_with_pitch_set_to_training_mean"] = _pitch_to_mean(ship[m], lab[m], d["subject"][m], tpm)
        if s == "sjtugaze":
            for c in D.SJTU_CAMS:
                mc = m & (d["camera"] == c)
                out["cv"][s][f"pitch_{c}"] = S.pitch_gain_r(pred["cv"][mc].astype(np.float64), lab[mc])
                sh["cv"][s][f"pitch_{c}"] = S.pitch_gain_r(ship[mc], lab[mc])
    # LOCO (SJTUgaze, held-out camera and held-out subject half)
    allm = np.zeros(len(lab), bool)
    for c in D.SJTU_CAMS:
        m = (d["set"] == "sjtugaze") & (d["camera"] == c) & np.isfinite(pred["loco"]).all(1) & np.isfinite(ship).all(1)
        if not m.any():
            continue
        allm |= m
        out["loco"][c] = _blk(pred["loco"][m].astype(np.float64), lab[m], d["subject"][m])
        sh["loco"][c] = _blk(ship[m], lab[m], d["subject"][m])
    if len(out["loco"]) == 4:
        out["loco_aggregate"] = S.fold_aggregate({c: v["subject_mean"] for c, v in out["loco"].items()})
        sh["loco_aggregate"] = S.fold_aggregate({c: v["subject_mean"] for c, v in sh["loco"].items()})
        out["loco_pooled_pitch"] = S.pitch_gain_r(pred["loco"][allm].astype(np.float64), lab[allm])
        sh["loco_pooled_pitch"] = S.pitch_gain_r(ship[allm], lab[allm])
    # LODO
    for s in D.LODO_SETS:
        m = (d["set"] == s) & np.isfinite(pred["lodo"]).all(1) & np.isfinite(ship).all(1)
        if not m.any():
            continue
        out["lodo"][s] = _blk(pred["lodo"][m].astype(np.float64), lab[m], d["subject"][m])
        sh["lodo"][s] = _blk(ship[m], lab[m], d["subject"][m])
    if len(out["lodo"]) == len(D.LODO_SETS):
        out["lodo_aggregate"] = S.fold_aggregate({s: v["subject_mean"] for s, v in out["lodo"].items()})
        sh["lodo_aggregate"] = S.fold_aggregate({s: v["subject_mean"] for s, v in sh["lodo"].items()})
    for o in (out, sh):
        o["label"] = "host float"
        if "lbw" in o["cv"] and "mpiifacegaze" in o["cv"]:
            o["cv_validation_mean"] = S.validation_mean(o["cv"]["lbw"]["subject_mean"], o["cv"]["mpiifacegaze"]["subject_mean"])
        if "loco_aggregate" in o and "lodo_aggregate" in o:
            o["mount_generalisation"] = 0.5 * (o["loco_aggregate"] + o["lodo_aggregate"])
    # device-path reference
    if devin is not None:
        dv = {}
        for s, r in devin.items():
            k = f"dev_cv_{s}"
            if k not in pred:
                continue
            g = pred[k].astype(np.float64)
            lab_d = r["label"]
            lbl_ok = np.isfinite(lab_d).all(1)
            v = np.isfinite(g).all(1) & lbl_ok
            vs = r["shipped_valid"] & np.isfinite(r["shipped"]).all(1) & lbl_ok
            both = v & vs
            dv[s] = dict(label="host device-path (reference line; decides nothing)",
                         arm=_blk(g[v], lab_d[v], r["subject"][v]), arm_valid_share=float(v.sum() / lbl_ok.sum()),
                         shipped=_blk(r["shipped"][vs], lab_d[vs], r["subject"][vs]),
                         shipped_valid_share=float(vs.sum() / lbl_ok.sum()),
                         arm_common_rows=S.error_block(G.ang_err(g[both], lab_d[both]), r["subject"][both]).get("subject_mean"),
                         shipped_common_rows=S.error_block(G.ang_err(r["shipped"][both], lab_d[both]), r["subject"][both]).get("subject_mean"))
            if s == "sjtugaze":
                dv[s]["caveat"] = "224 px crops placed at protocol scale in replicate padding (device IOD about 39 px), PROTOCOL 12.3"
                gl = pred["dev_loco_sjtugaze"].astype(np.float64)
                loco = {}
                for c in D.SJTU_CAMS:
                    mc = np.isfinite(gl).all(1) & lbl_ok & (r["camera"] == c) & vs
                    if mc.any():
                        loco[c] = dict(arm=S.error_block(G.ang_err(gl[mc], lab_d[mc]), r["subject"][mc]).get("subject_mean"),
                                       shipped=S.error_block(G.ang_err(r["shipped"][mc], lab_d[mc]), r["subject"][mc]).get("subject_mean"))
                dv[s]["loco_validation_subjects"] = loco
        out["device_reference"] = dv
    return out, sh


def glasses_check(nm, pr, d):
    """Hybrid glasses check (orchestrator): full patch / patch outside the central eye box flattened (mask) / no patch, on LBW and
    MPIIFaceGaze CV rows, and on LBW from the fold that holds every LBW subject out (preds_<nm>_lodo_lbw.npz) when it exists."""
    lab = d["label"].astype(np.float64)
    out = {}
    srcs = {"cv": pr}
    f = OUT_DIR / f"preds_{nm}_lodo_lbw.npz"
    if f.exists():
        srcs["lodo_lbw"] = dict(np.load(f))
    for src, z in srcs.items():
        for k, name in (("cv", "full"), ("cv_mask", "mask"), ("cv_none", "no_patch")):
            if k not in z:
                continue
            for s in (("lbw", "mpiifacegaze") if src == "cv" else ("lbw",)):
                m = (d["set"] == s) & np.isfinite(z[k]).all(1)
                if not m.any():
                    continue
                pk = z[k][m].astype(np.float64)
                out.setdefault(src, {}).setdefault(s, {})[name] = dict(
                    subject_mean=S.error_block(G.ang_err(pk, lab[m]), d["subject"][m])["subject_mean"],
                    **{q: v for q, v in S.pitch_gain_r(pk, lab[m]).items() if q in ("pitch_gain", "pitch_r")})
    return out


def main(names=None, extra=None):
    p = load_protocol()
    d, info = D.load_pool()
    subs = D.check_pool(d, p)
    ship = np.full((len(d["F"]), 3), np.nan)
    for s in D.TRAIN_SETS:
        m = d["set"] == s
        ship[m] = D.shipped_float(s, d["row_index"][m])
    from tools.gaze_eval.arms.run import device_inputs
    devin = device_inputs(p)
    names = names or sorted(f.stem[6:] for f in OUT_DIR.glob("preds_*.npz") if "lodo_lbw" not in f.stem)   # lodo_lbw: glasses check only
    res = dict(what="A3 landmark arms: held-out scores (PROTOCOL 7, 10, 11, 12). Arms and the shipped model on the same rows.",
               labels={"cv/loco/lodo": "host float", "device_reference": "host device-path"},
               git_commit=subprocess.run(["git", "-C", str(D.WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               protocol="docs/gaze_eval/PROTOCOL.md (A0 + amendments 1-3)", subjects_used=subs, rows=info, arms={})
    for nm in names:
        pr = dict(np.load(OUT_DIR / f"preds_{nm}.npz"))
        a, sh = score_arm(pr, d, ship, devin=devin)
        if nm.startswith("arm_d"):
            a["glasses_check"] = glasses_check(nm, pr, d)
        res["arms"][nm] = a
        res.setdefault("shipped_same_rows", {})[nm] = sh
        print(nm, {k: round(a[k], 3) for k in ("cv_validation_mean", "loco_aggregate", "lodo_aggregate") if k in a},
              {s: round(v["subject_mean"], 2) for s, v in a["cv"].items()}, flush=True)
    if extra:
        res.update(extra)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "arms_raw.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


# ------------------------------------------------------------------------------------------------ section 11 ranking
MS_PER_100KB = 3.6        # board rule of thumb from dashpal-impl's measurements (weights read from flash); label "estimate"
GAZE_BUDGET_MS = 8.0      # orchestrator's gaze budget on the board (design choice, L0 frame budget)
SHIPPED_GRAPHS = dict(params=810377, weight_bytes_int8_approx=810377, vela_ms_npu_only=6.3 + 8.0, board_ms=14.84 + 19.06, cpu_ops=8,
                      source="build_orch/REPORTS.md L0 (gaze A 14.84 ms + gaze B 19.06 ms on the board, Vela 6.3 / 8.0 ms NPU only, "
                             "4 CPU ops each)")


def vela_for(name, vela):
    if name.startswith("arm_d"):     # arm_d2 (v2, 83.5 K params incl. the ridge) uses the v1 graph (88.5 K) as an upper bound
        g = vela["graphs"]["hybrid"]
        return dict(params=g["params"], weight_bytes_int8_approx=g["params"], vela_ms_flash=g["flash"]["time_ms"],
                    vela_ms_sram_only=g["sram_only"]["time_ms"], cpu_ops=g["flash"]["cpu_ops"], npu_ops=g["flash"]["npu_ops"],
                    board_ms_estimate_flash=round(max(g["flash"]["time_ms"], MS_PER_100KB * g["params"] / 1000.0 / 100.0), 2),
                    vela_flash_kib=g["flash"]["flash_kib"])
    if name == "arm_a":
        return dict(SHIPPED_GRAPHS, note="same graphs as the shipped model (fine-tune changes weights only)")
    g = vela["graphs"]["linear" if name.startswith("ridge") else f"fc{name.split('_')[1][1:]}"]
    kb = g["params"] / 1000.0
    return dict(params=g["params"], weight_bytes_int8_approx=g["params"], vela_ms_flash=g["flash"]["time_ms"],
                vela_ms_sram_only=g["sram_only"]["time_ms"], cpu_ops=g["flash"]["cpu_ops"], npu_ops=g["flash"]["npu_ops"],
                board_ms_estimate_flash=round(MS_PER_100KB * kb / 100.0, 2), vela_flash_kib=g["flash"]["flash_kib"])


def rank(raw=None):
    raw = raw or json.loads((RES / "arms_raw.json").read_text())
    vela = json.loads((RES / "vela.json").read_text())
    arms, rows = {}, []
    first = next(k for k, v in raw["arms"].items() if v.get("device_reference"))   # an arm with the device line (arm_d has none)
    shs = raw["shipped_same_rows"][first]
    for nm, a in raw["arms"].items():
        arms[nm] = dict(tier="hybrid" if nm.startswith("arm_d") else "landmark", lbw_val=a["cv"]["lbw"]["subject_mean"], mpii_val=a["cv"]["mpiifacegaze"]["subject_mean"],
                        loco=a["loco_aggregate"], lodo=a["lodo_aggregate"], loco_pitch_gain=a["loco_pooled_pitch"]["pitch_gain"])
    dec = S.ship_order(arms, dict(loco=shs["loco_aggregate"], lodo=shs["lodo_aggregate"]))
    for nm, a in raw["arms"].items():
        v = vela_for(nm, vela)
        t = v.get("board_ms") or v.get("board_ms_estimate_flash")
        d = dec["arms"][nm]
        cv = a["cv"]
        rows.append(dict(
            arm=nm, step1_landmark_qualifies_and_reads_pitch=bool(d["qualifies"] and d["reads_pitch"]), qualifies=d["qualifies"],
            lbw_cv=cv["lbw"]["subject_mean"], mpii_cv=cv["mpiifacegaze"]["subject_mean"],
            lbw_le_6_3=cv["lbw"]["subject_mean"] <= S.QUALIFY_DEG, mpii_le_6_3=cv["mpiifacegaze"]["subject_mean"] <= S.QUALIFY_DEG,
            loco=a["loco_aggregate"], loco_guard=a["loco_aggregate"] <= shs["loco_aggregate"] + S.GUARD_DEG,
            lodo=a["lodo_aggregate"], lodo_guard=a["lodo_aggregate"] <= shs["lodo_aggregate"] + S.GUARD_DEG,
            reads_pitch=d["reads_pitch"], loco_pooled_pitch_gain=a["loco_pooled_pitch"]["pitch_gain"],
            mount_generalisation=d["mount_generalisation"], validation_mean_cv=d["validation_mean"],
            lbw_pitch_set_to_mean=cv["lbw"]["subject_mean_with_pitch_set_to_training_mean"],
            lbw_pitch_gain=cv["lbw"]["pitch_gain"], lbw_pitch_r=cv["lbw"]["pitch_r"],
            device_ref_lbw=a.get("device_reference", {}).get("lbw", {}).get("arm", {}).get("subject_mean"),
            device_ref_mpii=a.get("device_reference", {}).get("mpiifacegaze", {}).get("arm", {}).get("subject_mean"),
            gaze_ms=t, gaze_ms_label="board (measured, L0)" if nm == "arm_a" else "estimate (3.6 ms per 100 KB of int8 weights from flash)",
            fits_8ms=bool(t <= GAZE_BUDGET_MS), vela=v,
            pitch_per_set={s: {k: cv[s].get(k) for k in ("pitch_gain", "pitch_r")}
                           for s in ("mpiifacegaze", "gaze4hri", "rgbdgaze", "mobilepog", "sjtugaze") if s in cv},
            pitch_sjtu_per_camera={c: cv["sjtugaze"][f"pitch_{c}"]["pitch_gain"] for c in D.SJTU_CAMS}))
    rows.sort(key=lambda r: (not r["step1_landmark_qualifies_and_reads_pitch"], not r["qualifies"], not r["reads_pitch"],
                             r["mount_generalisation"] if r["qualifies"] else r["validation_mean_cv"]))
    shipped = dict(lbw_cv=shs["cv"]["lbw"]["subject_mean"], mpii_cv=shs["cv"]["mpiifacegaze"]["subject_mean"],
                   validation_mean_cv=shs["cv_validation_mean"], loco=shs["loco_aggregate"], lodo=shs["lodo_aggregate"],
                   mount_generalisation=shs["mount_generalisation"], loco_pooled_pitch_gain=shs["loco_pooled_pitch"]["pitch_gain"],
                   lbw_pitch_set_to_mean=shs["cv"]["lbw"]["subject_mean_with_pitch_set_to_training_mean"],
                   lbw_pitch_gain=shs["cv"]["lbw"]["pitch_gain"],
                   pitch_sjtu_per_camera={c: shs["cv"]["sjtugaze"][f"pitch_{c}"]["pitch_gain"] for c in D.SJTU_CAMS},
                   device_ref_lbw=raw["arms"][first]["device_reference"]["lbw"]["shipped"].get("subject_mean"),
                   device_ref_mpii=raw["arms"][first]["device_reference"]["mpiifacegaze"]["shipped"].get("subject_mean"),
                   label="host float (shipped control_s0 float ONNX on the same rows); device_ref = host device-path")
    out = dict(what="A3 ranked table under PROTOCOL section 11 (selection numbers: host float, subject-grouped CV / LOCO / LODO, "
                    "PROTOCOL 12.1-12.3). dashpal-impl decides the ship; this file only applies the written order.",
               labels=raw["labels"], git_commit=raw["git_commit"],
               ship_order_result=dict(step=dec["step"], arm=dec["ship"], notes=dec["notes"]),
               time_rule="orchestrator: gaze <= 8 ms on the board; FC arms estimated at 3.6 ms per 100 KB of weights from flash",
               shipped_reference=shipped, ranked=rows,
               evidence=dict(raw="tools/models/gaze/results/a3/arms_raw.json", vela="tools/models/gaze/results/a3/vela.json",
                             noise="tools/models/gaze/results/a3/noise.json", ablation="tools/models/gaze/results/a3/ablation.json",
                             pooling_diag="tools/models/gaze/results/a3/pooling_diag.json"))
    (RES / "arms.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    rank(main())
