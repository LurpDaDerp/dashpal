"""F4 gate (two-stage landmark stage, firmware 'x lm 192', dpv_f4.h) on the host device path. Label: host device-path.

Caches: build_models/gaze/devpath/pool_k (configuration C) and pool_k_f4 (devcache --name pool_k_f4, variant "f4": R192 parts
a/b/h + E64m a16w8, early release), the same non-sealed pool_k rows of LBW, MPIIFaceGaze and SJTUgaze (validation subjects
rebuilt at the subsample rows). Sealed subjects are never read (devcache.plan asserts).

  ref    (.venv-models: OpenCV 4.13, the eye net's crop library) 200 valid F4 rows per set (seeded): the Python reference of the
         same chain as rt3_r192.work: ROI = tracking ROI of C's landmarks of the row, R192 (whole model, LiteRT, firmware decoder
         via mpgraph) run twice (self-tracked once), E64m crops by build_data's rule, points merged by rt3_eyenet's rule.
         Writes build_models/gaze/f4/ref200.npz.
  table  (.venv: torch) on the rows present in both caches:
         (iii) face-found share, valid share; shipped head error (the cache's device gaze) and V9 (each subject by its CV fold's
               W_ridge_v9 model on the cache's own features and head), subject mean, pitch gain; per set and per SJTUgaze camera;
         (ii)  EAR (cache lid, both eyes): finite share, median, r of F4 against C per row, and the slope of EAR on label pitch;
         (i)   twin vs reference on the ref rows: V9 on the twin's features and on the reference landmarks' features
               (mpg_gaze_tokens, the twin's head and ray), the per-row gaze difference, subject-mean error and pitch gain of each;
               landmark differences (px) of the merged eye points and of the mesh.
         Writes tools/models/gaze/results/f4/f4_gate.json.

    .venv-models/bin/python -B -m tools.gaze_eval.arms.f4_gate ref
    .venv/bin/python -B -m tools.gaze_eval.arms.f4_gate table
"""
from __future__ import annotations

import ctypes as C
import json
import sys

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D

SETS = ("lbw", "mpiifacegaze", "sjtugaze")
REF = D.WT / "build_models/gaze/f4/ref200.npz"
RES = D.WT / "tools/models/gaze/results/f4/f4_gate.json"
N_REF = 200
REF_BATCH = 3   # subjects per A.load call in cmd_ref (memory bound, design choice)
SEED = 20261205
EYE_IDS = None   # filled from build_data (contour + iris)


def cache_dir(name):
    return D.WT / "build_models/gaze/devpath" / name


def subjects(p, s):
    return sorted(x for x in p["sets"][s]["subjects"]["train_pool"] if (cache_dir("pool_k_f4") / s / f"{x}.npz").exists()
                  and (cache_dir("pool_k") / s / f"{x}.npz").exists() and x not in p["sets"][s]["subjects"]["sealed"])


def load_pair(s, sub):
    a = np.load(cache_dir("pool_k") / s / f"{sub}.npz", allow_pickle=False)
    b = np.load(cache_dir("pool_k_f4") / s / f"{sub}.npz", allow_pickle=False)
    assert np.array_equal(a["row_index"], b["row_index"])
    return a, b


# ------------------------------------------------------------------------------------------------ ref (.venv-models)
def cmd_ref():
    sys.path.insert(0, str(D.WT / "tools/models/student"))
    sys.path.insert(0, str(D.WT / "tools/models"))
    sys.path.insert(0, str(D.WT / "tools/models/eye"))
    import build_data as BD
    import common as CM
    from tools.gaze_eval.arms import rt3_eyenet as EN
    from tools.gaze_eval.arms import rt3_feats as F
    from tools.gaze_eval.arms.rt3_r192 import R192
    from tools.models.student import frontend as FE
    p = load_protocol()
    rng = np.random.default_rng(SEED)
    net = FE.Mesh(R192)
    it = CM.interpreter(EN.MODEL)
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    out = {k: [] for k in ("set", "subject", "row_index", "lm_ref", "lm_r192", "ok")}
    for s in SETS:
        keys = []
        for sub in subjects(p, s):
            _, b = load_pair(s, sub)
            keys += [(sub, int(i)) for i in EN.valid_rows(b)]
        pick = sorted(rng.choice(len(keys), min(N_REF, len(keys)), replace=False))
        by_sub = {}
        for k in pick:
            by_sub.setdefault(keys[k][0], []).append(keys[k][1])
        # A.load REF_BATCH subjects per call (each call reads the whole set record, ~1.2 GB peak; one call per subject repeated
        # that read, one call per set goes past 2 GB on SJTUgaze); keep only the per-row columns used, per subject
        ads, subs_l = {}, list(by_sub)
        for b0 in range(0, len(subs_l), REF_BATCH):
            ad_all = A.load(s, subs_l[b0:b0 + REF_BATCH])
            ad_sub = np.asarray(ad_all["subject"]).astype(str)
            for sub in subs_l[b0:b0 + REF_BATCH]:
                m = np.flatnonzero(ad_sub == str(sub))
                ads[sub] = dict(set=ad_all["set"], **{k: np.asarray(ad_all[k])[m].copy() for k in ("row_index", "src", "K", "dist")})
            del ad_all, ad_sub
        for sub, rows in by_sub.items():
            a, b = load_pair(s, sub)
            a_lm, b_ri, b_sim = a["lm"], b["row_index"], b["sim"]     # each cache member read once, not once per row
            ad = ads.pop(sub)
            pos = {int(r): j for j, r in enumerate(ad["row_index"])}
            for ii in rows:
                j = pos[int(b_ri[ii])]
                sim = G.Similarity(*b_sim[ii])
                frame = G.render(A.read_src(ad["set"], str(ad["src"][j])), np.asarray(ad["K"][j], np.float64),
                                 np.asarray(ad["dist"][j], np.float64), sim)
                im = FE.i420_image(frame)
                lm_c = a_lm[ii].astype(np.float64)
                ok = np.isfinite(lm_c).all()
                lmn, pres = None, 0.0
                if ok:
                    roi = FE.track_roi(lm_c)
                    for _ in range(2):
                        o, logit = net.lm(FE.crop(im, roi, net.px))
                        lmn, pres = FE.decode(o, logit, roi)
                        if pres < FE.MIN_PRESENCE or not np.isfinite(lmn).all():
                            break
                        roi = FE.track_roi(lmn)
                    ok = pres >= FE.MIN_PRESENCE and np.isfinite(lmn).all()
                lm_r = np.full((478, 3), np.nan)
                new_lm = np.full((478, 3), np.nan)
                if ok:
                    lm_r = np.asarray(lmn, np.float64)
                    yp = BD.y_of(frame)
                    dv = lm_r[:, :2] * [G.DEV_W, G.DEV_H] - 0.5
                    new_lm = lm_r.copy()
                    for side, e in EN.SIDES:
                        cc, ex, w = BD.eye_frame(dv, side)
                        mirror = side == "R"
                        crop, _ = BD.crop(yp, cc, ex, w, mirror)
                        it.set_tensor(di["index"], CM.quantize_input(crop[None, :, :, None].astype(np.float32) / 255.0, di))
                        it.invoke()
                        t = CM.dequant(it.get_tensor(do["index"]), do).reshape(21, 2).astype(np.float64)
                        fp = EN.to_frame(t, cc, ex, w, mirror)
                        iris = F.EYES[e]["iris"]
                        nw = np.empty((21, 2))
                        nw[:17] = fp[:17]
                        mo = EN.edge_order(BD.to_crop_units(dv[iris], cc, ex, w, mirror))
                        for q in range(4):
                            nw[17 + mo[q]] = fp[17 + q]
                        ids = list(BD.EYE_R if side == "R" else BD.EYE_L) + list(iris)
                        new_lm[ids, 0] = (nw[:, 0] + 0.5) / G.DEV_W
                        new_lm[ids, 1] = (nw[:, 1] + 0.5) / G.DEV_H
                for k, v in (("set", s), ("subject", str(sub)), ("row_index", int(b_ri[ii])), ("lm_ref", new_lm),
                             ("lm_r192", lm_r), ("ok", bool(ok))):
                    out[k].append(v)
        print("ref", s, len(pick), flush=True)
    REF.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(REF, **{k: np.array(v) for k, v in out.items()},
                        meta=np.array(json.dumps(dict(what="F4 Python reference rows", n_per_set=N_REF, seed=SEED,
                                                      cv2=__import__("cv2").__version__, label="host device-path"))))


# ------------------------------------------------------------------------------------------------ table (.venv)
def cmd_table():
    import torch
    from tools.gaze_eval import score as S
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import ablate as AB
    from tools.gaze_eval.arms.v9_refs import _Std
    import tests.we2app_lib as WL
    sys.path.insert(0, str(D.WT / "tools/models/eye"))
    import build_data as BD
    p = load_protocol()
    ft = D.fold_table(p)
    z9 = np.load(D.WT / "build_models/gaze/arms/W_ridge_v9.npz")
    std = _Std(z9["mu"], z9["sd"])
    lib_path = sorted((cache_dir("pool_k_f4") / "lib").glob("*.so"))[0]
    WL.SO, WL.build = lib_path, (lambda: None)
    lib = WL.load()
    lib.dpvh_mpg_tokens.argtypes = [C.POINTER(C.c_float), C.c_int, C.c_int, C.POINTER(C.c_float)]

    def FH(c):
        feat = c["feat"].reshape(-1, 98, 4)
        ray = c["ray"].astype(np.float64)
        hR = c["head_R"].reshape(-1, 3, 3).astype(np.float64)
        okr = np.isfinite(ray).all(1) & np.isfinite(hR).all((1, 2))
        H = np.full_like(hR, np.nan)
        H[okr] = ray_rotation(ray[okr]) @ hR[okr]
        valid = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(feat).all((1, 2)) & np.isfinite(H).all((1, 2)) & okr
        return feat[..., :2].astype(np.float32), H.reshape(-1, 9).astype(np.float32), ray, valid

    def v9(F, H, ray, fold, valid):
        pred = np.full((len(F), 3), np.nan)
        for f in np.unique(fold):
            m = (fold == f) & valid
            if m.any():
                W = torch.as_tensor(z9[f"cv{f}"], dtype=torch.float32)
                pred[m] = AB.to_cam(AB.g_ray(std, W, F[m], H[m]), ray[m])
        return pred

    def score(pred, valid, c):
        lab = c["label"].astype(np.float64)
        const = S.constant_pred(c["ray_annot"], c["ray_float"])
        sc = S.score_path(pred, valid, lab, c["subject"], const)
        return dict(subject_mean=sc["valid_frames"].get("subject_mean"), frame_mean=sc["valid_frames"].get("frame_mean"),
                    all_frames_subject_mean=sc["all_frames"].get("subject_mean"), valid_share=sc["valid_share"],
                    pitch_gain=sc.get("pitch_gain"), pitch_r=sc.get("pitch_r"), frames=sc["valid"])

    def cat(cs):
        return {k: np.concatenate([c[k] for c in cs]) for k in cs[0].files if k != "meta" and cs[0][k].ndim >= 1}

    res = dict(what=__doc__.split("\n")[0], label="host device-path", lib=str(lib_path.relative_to(D.WT)), sets={})
    pooled = {}
    for s in SETS:
        subs = subjects(p, s)
        if not subs:
            continue
        pairs = [load_pair(s, x) for x in subs]
        cc, cf = cat([a for a, _ in pairs]), cat([b for _, b in pairs])
        pooled[s] = (cc, cf)
        fold = np.array([ft[s][x] for x in cc["subject"]])
        lab = cc["label"].astype(np.float64)
        rows = {}
        for nm, c in (("C", cc), ("F4", cf)):
            F, H, ray, valid = FH(c)
            face = (c["flags"].astype(int) & 1) > 0
            shipped = score(c["gaze"].astype(np.float64), (c["flags"].astype(int) & 2) > 0, c)
            pv = v9(F, H, ray, fold, valid)
            r = dict(rows=int(len(face)), face_share=float(face.mean()), shipped=shipped, V9=score(pv, valid, c))
            ear = c["lid"].astype(np.float64)
            fin = np.isfinite(ear).all(1) & face
            _, lp = G.yaw_pitch_deg(np.where(np.isfinite(lab), lab, [0, 0, 1]))
            m = fin & np.isfinite(lab).all(1)
            r["ear"] = dict(finite_share_of_face=float(fin.sum() / max(face.sum(), 1)), median=np.median(ear[fin], 0).tolist(),
                            slope_on_label_pitch_per_deg=[float(np.polyfit(lp[m], ear[m, k], 1)[0]) for k in range(2)])
            if s == "sjtugaze":
                r["per_camera"] = {}
                for cam in np.unique(c["camera"]):
                    mm = c["camera"] == cam
                    sub_c = {k: v[mm] for k, v in c.items()}
                    Fc, Hc, rc, vc = FH(sub_c)
                    r["per_camera"][str(cam)] = dict(face_share=float(face[mm].mean()),
                                                     shipped=score(sub_c["gaze"].astype(np.float64), (sub_c["flags"].astype(int) & 2) > 0, sub_c),
                                                     V9=score(v9(Fc, Hc, rc, fold[mm], vc), vc, sub_c))
            rows[nm] = r
        ea, eb = cc["lid"].astype(np.float64), cf["lid"].astype(np.float64)
        both = np.isfinite(ea).all(1) & np.isfinite(eb).all(1)
        rows["ear_F4_vs_C_r"] = [float(np.corrcoef(ea[both, k], eb[both, k])[0, 1]) for k in range(2)]
        res["sets"][s] = rows
        print(s, {nm: (round(rows[nm]["face_share"], 3), round(rows[nm]["shipped"]["valid_share"], 3),
                       round(rows[nm]["shipped"]["subject_mean"], 2), round(rows[nm]["V9"]["subject_mean"], 2),
                       round(rows[nm]["V9"]["pitch_gain"], 3)) for nm in ("C", "F4")}, flush=True)

    # (i) twin vs Python reference
    if REF.exists():
        rf = np.load(REF, allow_pickle=False)
        eye_ids = list(BD.EYE_R) + list(BD.EYE_L) + list(range(468, 478))
        res["twin_vs_reference"] = {"meta": json.loads(str(rf["meta"]))}
        for s in SETS:
            m = (rf["set"] == s) & rf["ok"]
            if s not in pooled or not m.any():
                continue
            cc, cf = pooled[s]
            key = {(str(a), int(b)): k for k, (a, b) in enumerate(zip(cf["subject"], cf["row_index"]))}
            idx = np.array([key[(str(a), int(b))] for a, b in zip(rf["subject"][m], rf["row_index"][m])])
            sub = {k: v[idx] for k, v in cf.items()}
            F, H, ray, valid = FH(sub)
            lm_t, lm_r = sub["lm"].astype(np.float32), rf["lm_ref"][m].astype(np.float32)
            tok_t, tok_r = np.zeros((len(idx), 98, 4), np.float32), np.zeros((len(idx), 98, 4), np.float32)
            for k in range(len(idx)):
                for lmx, tok in ((lm_t, tok_t), (lm_r, tok_r)):
                    a = np.ascontiguousarray(lmx[k])
                    lib.dpvh_mpg_tokens(a.ctypes.data_as(C.POINTER(C.c_float)), G.DEV_W, G.DEV_H,
                                        tok[k].ctypes.data_as(C.POINTER(C.c_float)))
            tok_match = float(np.nanmax(np.abs(tok_t[valid, :, :2] - F[valid]))) if valid.any() else None
            fold = np.array([ft[s][x] for x in sub["subject"]])
            pt = v9(F, H, ray, fold, valid)
            pr = v9(tok_r[..., :2], H, ray, fold, valid & np.isfinite(tok_r).all((1, 2)))
            ok = valid & np.isfinite(pr).all(1) & np.isfinite(pt).all(1)
            d = G.ang_err(pt[ok], pr[ok])
            px = np.array([G.DEV_W, G.DEV_H], np.float32)
            dl = np.linalg.norm((lm_t[:, :, :2] - lm_r[:, :, :2]) * px, axis=2)
            st, sr = score(pt, ok, sub), score(pr, ok, sub)
            res["twin_vs_reference"][s] = dict(rows=int(m.sum()), both_valid=int(ok.sum()), token_layout_check_max=tok_match,
                                               gaze_diff_deg=dict(mean=float(d.mean()), p50=float(np.median(d)), p95=float(np.percentile(d, 95))),
                                               V9_twin=st, V9_reference=sr,
                                               subject_mean_diff=float(st["subject_mean"] - sr["subject_mean"]),
                                               pitch_gain_diff=float(st["pitch_gain"] - sr["pitch_gain"]),
                                               landmark_px_eye=dict(mean=float(np.nanmean(dl[:, eye_ids])), p95=float(np.nanpercentile(dl[:, eye_ids], 95))),
                                               landmark_px_mesh=dict(mean=float(np.nanmean(dl)), p95=float(np.nanpercentile(dl, 95))))
            r = res["twin_vs_reference"][s]
            print("ref", s, r["both_valid"], round(r["gaze_diff_deg"]["mean"], 3), round(r["subject_mean_diff"], 3),
                  round(r["pitch_gain_diff"], 3), round(r["landmark_px_eye"]["mean"], 2), flush=True)
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"ref": cmd_ref, "table": cmd_table}[sys.argv[1]]()
