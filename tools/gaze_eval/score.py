"""Scoring of the gaze evaluation harness (PROTOCOL.md sections 5, 6, 10.2 and 11).

Absolute error only: no offset or median removal, no per-subject calibration, no gain fit.

Paths scored from a device-path cache (devpath.py), all on the same labelled rows:
  device       host device-path: device landmarks, device gaze stage, device ray (FRAME gaze; valid = FF_GAZE)
  device_annot device g_ray converted with the annotated ray instead of the device ray (stage swap: ray)
  quant_float  device gaze stage on the float-cache landmarks with their own landmark ray (stage swap: landmarks)
  float        host float: control_s0 float model on the float-cache landmarks (stored g_ray), landmark ray in the dataset camera
The loss decomposition is float -> quant_float (model quantisation) -> device (front end: landmarks, crop, ray).

Ship order (section 11) helpers take per-arm summaries; they compute nothing from sealed rows.
"""
from __future__ import annotations

import numpy as np

from tools.gaze_eval import geometry as G

SEED = 20261205
N_BOOT = 10000
STAGE_BIAS_CANCEL_DEG = 2.0    # PROTOCOL 6: a headline is invalid if stage biases larger than 2 deg cancel each other
PITCH_GAIN_READS = 0.5         # PROTOCOL 10.2 (orchestrator design choice)
QUALIFY_DEG = 6.3              # PROTOCOL 7 / A8 (orchestrator design choice)
GUARD_DEG = 0.3                # PROTOCOL 7 guard


# ------------------------------------------------------------------------------------------------ basic statistics
def boot_ci(subject_means, seed=SEED, n=N_BOOT):
    v = np.asarray(subject_means, np.float64)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    s = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def pitch_gain_r(pred, label):
    """OLS slope of predicted pitch on true pitch, and the Pearson r (PROTOCOL 6 / 10.2)."""
    ok = np.isfinite(pred).all(1) & np.isfinite(label).all(1)
    if ok.sum() < 3:
        return dict(pitch_gain=float("nan"), pitch_r=float("nan"), n=int(ok.sum()))
    _, pp = G.yaw_pitch_deg(pred[ok])
    _, lp = G.yaw_pitch_deg(label[ok])
    if np.std(lp) < 1e-9:
        return dict(pitch_gain=float("nan"), pitch_r=float("nan"), n=int(ok.sum()))
    return dict(pitch_gain=float(np.polyfit(lp, pp, 1)[0]), pitch_r=float(np.corrcoef(lp, pp)[0, 1]), n=int(ok.sum()),
                pitch_sd_label=float(np.std(lp)), pitch_sd_pred=float(np.std(pp)))


def error_block(err, subject):
    """Headline block over the rows given: subject mean, frame mean, median, p90, bootstrap interval, per subject."""
    ok = np.isfinite(err)
    err, subject = err[ok], subject[ok]
    if len(err) == 0:
        return dict(n_frames=0)
    subs = sorted(set(subject.tolist()))
    sm = {s: float(err[subject == s].mean()) for s in subs}
    return dict(subject_mean=float(np.mean(list(sm.values()))), frame_mean=float(err.mean()), median=float(np.median(err)),
                p90=float(np.percentile(err, 90)), ci95_subject_bootstrap=boot_ci(list(sm.values())), per_subject=sm,
                n_frames=int(len(err)), n_subjects=len(subs))


def constant_pred(ray_annot, ray_fallback=None):
    """All-frames constant (PROTOCOL 5): g = -r, r = annotated camera -> eye ray; else the float-cache landmark ray; else (0, 0, 1)."""
    r = np.array(ray_annot, np.float64)
    if ray_fallback is not None:
        bad = ~np.isfinite(r).all(1)
        r[bad] = ray_fallback[bad]
    bad = ~np.isfinite(r).all(1)
    r[bad] = (0.0, 0.0, 1.0)
    return -G.unit(r)


def score_path(pred, valid, label, subject, const, camera=None, train_pitch_mean=None, per_camera=False):
    """Everything PROTOCOL 5/6/10.2 asks for one prediction path on one set's rows."""
    labelled = np.isfinite(label).all(1)
    pred = np.asarray(pred, np.float64)
    valid = valid & labelled & np.isfinite(pred).all(1)
    e = np.full(len(label), np.nan)
    e[valid] = G.ang_err(pred[valid], label[valid])
    out = dict(labelled=int(labelled.sum()), valid=int(valid.sum()), valid_share=float(valid.sum() / max(1, labelled.sum())))
    out["valid_frames"] = error_block(e, subject)
    allp = np.where(valid[:, None], pred, const)
    ea = np.full(len(label), np.nan)
    ea[labelled] = G.ang_err(allp[labelled], label[labelled])
    out["all_frames"] = error_block(ea, subject)
    if valid.any():
        py, pp = G.yaw_pitch_deg(pred[valid])
        ly, lp = G.yaw_pitch_deg(label[valid])
        out["yaw_bias"] = float(np.mean(py - ly))
        out["pitch_bias"] = float(np.mean(pp - lp))
        out.update(pitch_gain_r(pred[valid], label[valid]))
        if train_pitch_mean is not None and np.isfinite(train_pitch_mean):
            ep = G.ang_err(G.vec_from_yaw_pitch(py, np.full_like(py, train_pitch_mean)), label[valid])
            e2 = np.full(len(label), np.nan)
            e2[valid] = ep
            out["pitch_set_to_training_mean"] = dict(training_mean_pitch_deg=float(train_pitch_mean),
                                                     subject_mean=error_block(e2, subject).get("subject_mean"))
    if per_camera and camera is not None:
        out["per_camera"] = {}
        for c in sorted(set(camera.tolist())):
            m = camera == c
            blk = error_block(np.where(m, e, np.nan), subject)
            out["per_camera"][c] = dict(subject_mean=blk.get("subject_mean"), n_frames=blk.get("n_frames"),
                                        valid_share=float((valid & m).sum() / max(1, (labelled & m).sum())),
                                        **pitch_gain_r(pred[valid & m], label[valid & m]))
    return out


# ------------------------------------------------------------------------------------------------ device-path cache
def paths_from_cache(c, float_g_ray=None, ray_policy="device"):
    """Prediction arrays and validity of every path, from a devpath cache dict (devpath.load_cache). ray_policy 'annot' (IVGaze,
    no intrinsics): every path is converted with the annotated ray, and the device headline is the device g_ray so converted."""
    flags = c["flags"].astype(int)
    out = {}
    out["device"] = (c["gaze"].astype(np.float64), (flags & 2) > 0)
    ra = c["ray_annot"].astype(np.float64)
    ok_ra = np.isfinite(ra).all(1) & np.isfinite(c["g_ray"]).all(1)
    g_annot = np.full_like(ra, np.nan)
    if ok_ra.any():
        g_annot[ok_ra] = G.cam_from_ray(G.unit(c["g_ray"][ok_ra].astype(np.float64)), ra[ok_ra])
    out["device_annot"] = (g_annot, ((flags & 2) > 0) & ok_ra)
    out["quant_float"] = (c["fl_gcam"].astype(np.float64), c["fl_valid"].astype(bool))
    if ray_policy == "annot":
        out["device"] = out["device_annot"]
        okq = c["fl_valid"].astype(bool) & np.isfinite(ra).all(1) & np.isfinite(c["fl_g_ray"]).all(1)
        gq = np.full_like(ra, np.nan)
        gq[okq] = G.cam_from_ray(G.unit(c["fl_g_ray"][okq].astype(np.float64)), ra[okq])
        out["quant_float"] = (gq, okq)
    if float_g_ray is not None:
        rf = c["ray_float"].astype(np.float64)
        ok = np.isfinite(rf).all(1) & np.isfinite(float_g_ray).all(1)
        g = np.full_like(rf, np.nan)
        g[ok] = G.cam_from_ray(G.unit(float_g_ray[ok]), rf[ok])
        out["float"] = (g, ok)
    return out


def stage_bias_check(scores):
    """PROTOCOL 6: stage biases (signed yaw / pitch change caused by each stage) larger than 2 deg that cancel each other."""
    st = {}
    if "float" in scores and "quant_float" in scores:
        st["quantisation"] = (scores["quant_float"], scores["float"])
    if "quant_float" in scores and "device" in scores:
        st["front_end"] = (scores["device"], scores["quant_float"])
    if "device_annot" in scores and "device" in scores:
        st["device_ray_vs_annotated"] = (scores["device"], scores["device_annot"])
    out, flag = {}, []
    for ax in ("yaw_bias", "pitch_bias"):
        d = {k: (a.get(ax, np.nan) - b.get(ax, np.nan)) for k, (a, b) in st.items()}
        out[ax] = d
        big = [v for v in d.values() if np.isfinite(v) and abs(v) > STAGE_BIAS_CANCEL_DEG]
        if any(v > 0 for v in big) and any(v < 0 for v in big):
            flag.append(ax)
    out["cancelling_axes"] = flag
    out["headline_invalid"] = bool(flag)
    return out


def common_rows_block(paths, label, subject):
    """Subject-mean error of every path on the rows valid in all of them (the like-for-like loss decomposition)."""
    labelled = np.isfinite(label).all(1)
    paths = {k: (g, v) for k, (g, v) in paths.items() if (v & np.isfinite(g).all(1)).any()}   # a path with no valid row is left out
    common = labelled.copy()
    for g, v in paths.values():
        common &= v & np.isfinite(g).all(1)
    out = dict(rows=int(common.sum()), paths=sorted(paths))
    for k, (g, _) in paths.items():
        e = np.full(len(label), np.nan)
        e[common] = G.ang_err(g[common], label[common])
        out[k] = error_block(e, subject).get("subject_mean")
    if "float" in out and "quant_float" in out and "device" in out and out["rows"]:
        out["delta_quantisation"] = out["quant_float"] - out["float"]
        out["delta_front_end"] = out["device"] - out["quant_float"]
        out["delta_total"] = out["device"] - out["float"]
    return out


# ------------------------------------------------------------------------------------------------ ship order (section 11)
def validation_mean(lbw_val, mpii_val):
    """Equal-weight mean of the host device-path subject-mean error on LBW and MPIIFaceGaze validation (section 7)."""
    return 0.5 * (lbw_val + mpii_val)


def fold_aggregate(fold_errors):
    """LOCO / LODO aggregate: mean over folds (section 7)."""
    v = [float(x) for x in fold_errors.values()] if isinstance(fold_errors, dict) else [float(x) for x in fold_errors]
    return float(np.mean(v))


def pooled_pitch_gain(preds, labels):
    """Pooled pitch gain over the held-out LOCO camera folds (rows of the held-out camera only), section 10.2."""
    return pitch_gain_r(np.concatenate(preds), np.concatenate(labels))


def ship_order(arms, shipped):
    """arms: {name: dict(tier='landmark'|'hybrid', lbw_val, mpii_val, loco, lodo, loco_pitch_gain)}; shipped: dict(loco, lodo).
    Returns the decision per PROTOCOL section 11 with every intermediate."""
    rows = {}
    for n, a in arms.items():
        q = (a["lbw_val"] <= QUALIFY_DEG and a["mpii_val"] <= QUALIFY_DEG and a["loco"] <= shipped["loco"] + GUARD_DEG
             and a["lodo"] <= shipped["lodo"] + GUARD_DEG)
        rows[n] = dict(qualifies=bool(q), reads_pitch=bool(a["loco_pitch_gain"] >= PITCH_GAIN_READS),
                       mount_generalisation=0.5 * (a["loco"] + a["lodo"]), validation_mean=validation_mean(a["lbw_val"], a["mpii_val"]),
                       tier=a["tier"])
    pick = lambda c, key: min(c, key=lambda n: rows[n][key]) if c else None  # noqa: E731
    s1 = [n for n, r in rows.items() if r["tier"] == "landmark" and r["qualifies"] and r["reads_pitch"]]
    if s1:
        return dict(step=1, ship=pick(s1, "mount_generalisation"), arms=rows, notes=[])
    s2 = [n for n, r in rows.items() if r["qualifies"]]
    if s2:
        n = pick(s2, "mount_generalisation")
        return dict(step=2, ship=n, arms=rows, notes=[] if rows[n]["reads_pitch"] else ["does not read pitch across mounts"])
    s3 = [n for n, r in rows.items() if r["reads_pitch"]]
    if s3:
        return dict(step=3, ship=pick(s3, "validation_mean"), arms=rows, notes=["miss: no arm qualifies"])
    return dict(step=4, ship=pick(list(rows), "validation_mean"), arms=rows,
                notes=["miss: no arm qualifies", "miss: no arm reads pitch"])


# ------------------------------------------------------------------------------------------------ head / eye-in-head split (PROTOCOL 6)
SIGNS = [np.diag([a, b, a * b]) for a in (1.0, -1.0) for b in (1.0, -1.0)]   # axis-sign conventions with det +1


def head_convention(H):
    """The dataset head rotation re-expressed in the gaze model's convention (gdref.geometry.head_rotation: a frontal head facing
    the camera is the identity, forward = R (0, 0, -1)): H C with C the axis-sign matrix (det +1) under which the heads are closest
    to frontal on average (largest mean trace). Signs only, chosen from the head annotations alone, never from an error."""
    ok = np.isfinite(H).all((1, 2))
    tr = [float(np.mean(np.trace(H[ok] @ C, axis1=1, axis2=2))) for C in SIGNS]
    k = int(np.argmax(tr))
    return SIGNS[k], dict(sign_diag=np.diag(SIGNS[k]).tolist(), mean_trace=tr[k], rows=int(ok.sum()))


def head_split(c, label, subject, valid, ray_dev):
    """Signed yaw / pitch bias of the head rotation (device model head R against the ground-truth head, forward axes) and of the
    eye-in-head direction (device e against H^T label), and the stage swap 'model head rotation -> ground-truth head' g = H e."""
    H = c["head_R_truth"].astype(np.float64)
    okH = np.isfinite(H).all((1, 2))
    if not okH.any():
        return None
    C, conv = head_convention(H)
    Hc = H @ C
    R = c["R"].astype(np.float64).reshape(-1, 3, 3)
    e = c["e"].astype(np.float64)
    ok = valid & okH & np.isfinite(R).all((1, 2)) & np.isfinite(e).all(1) & np.isfinite(ray_dev).all(1) & np.isfinite(label).all(1)
    fwd = np.array([0.0, 0.0, -1.0])
    Rn = G.ray_rotation(ray_dev[ok])
    f_dev = np.einsum("nji,nj->ni", Rn, R[ok] @ fwd)          # Rn^T R fwd: device head forward in the camera frame
    f_tru = Hc[ok] @ fwd
    dy, dp = G.yaw_pitch_deg(f_dev)
    ty, tp = G.yaw_pitch_deg(f_tru)
    e_tru = np.einsum("nji,nj->ni", Hc[ok], label[ok])        # H^T g: eye-in-head truth
    ey, ep = G.yaw_pitch_deg(e[ok])
    eyt, ept = G.yaw_pitch_deg(e_tru)
    g_swap = np.full_like(label, np.nan)
    g_swap[ok] = np.einsum("nij,nj->ni", Hc[ok], e[ok])
    sw = score_path(g_swap, ok, label, subject, -G.unit(np.where(np.isfinite(ray_dev), ray_dev, [0, 0, 1.0])))
    return dict(convention=conv, rows=int(ok.sum()),
                head_yaw_bias=float(np.mean(dy - ty)), head_pitch_bias=float(np.mean(dp - tp)),
                head_forward_err_mean=float(np.mean(G.ang_err(f_dev, f_tru))),
                eye_in_head_yaw_bias=float(np.mean(ey - eyt)), eye_in_head_pitch_bias=float(np.mean(ep - ept)),
                eye_in_head_err_mean=float(np.mean(G.ang_err(e[ok], e_tru))),
                swap_truth_head=dict(subject_mean=sw["valid_frames"].get("subject_mean"), yaw_bias=sw.get("yaw_bias"),
                                     pitch_bias=sw.get("pitch_bias"), pitch_gain=sw.get("pitch_gain")))
