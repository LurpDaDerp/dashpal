#!/usr/bin/env python3
"""Amendment 4 gate evaluation (PROTOCOL.md 13.1 / 13.2): G1-G4 and G6 for the reference R and for landmark students.

Gate set: the section 2 validation subjects of LBW, MPIIFaceGaze, SJTUgaze, Gaze4HRI and RGBDGaze (sources.GATE_SETS), at most
--per-subject rows each (evenly spaced), rendered at protocol scale and at outer-corner IOD 45, 60 and 120 px. Each render goes
through the device front end (frontend.py, the firmware's C) with the SHIPPED detector; a detector miss means "no face" for G6
and the landmark nets then get the tracking ROI of the float-cache landmarks (what the device would use from the previous
frame), so G1-G4 compare every model on the identical crop. Models:
  teacher   float FaceLandmarker v2 (fp32 widening of models/face_landmarks_detector.tflite) on the 256 px crop;
  R         the shipped quantised graph firmware/we2/models/face_landmarks_v2_dp_a16w8.tflite on the same 256 px crop;
  students  192 px crops of the same ROI: a quantised .tflite (the graph that would be flashed: the deciding figures) or
            train.py float weights (.npz, host float: monitoring only, 13.3).
R and the students go through the SAME code (gates.summary); verdicts use gates.verdict. G5 is not computed here.

    PYTHONPATH=$WT .venv/bin/python -B tools/models/student/gate_eval.py --students R192_int8=build_models/student/export/x.tflite

Teacher and R outputs are cached per subject (<out>/base/); students are recomputed. Numbers are "host device-path".
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WT))

CELLS = {"protocol": None, "iod45": 45.0, "iod60": 60.0, "iod120": 120.0}
SEED = 20261205
_W = {}


def _init(students: dict, work: str):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2
    cv2.setNumThreads(1)
    import frontend as F
    _W.update(F=F, det=F.Detector(F.DET_SHIPPED), teacher=F.Mesh(Path(work) / "teacher_f32.tflite"), R=F.Mesh(F.LMK_SHIPPED),
              students={k: _student(v, work) for k, v in students.items()})


class _TorchStudent:
    """train.py float weights through the PyTorch graph (host float)."""

    def __init__(self, npz: str, work: str):
        import torch
        import graph
        z = np.load(npz)
        name = "P192" if any("p_re_lu" in k for k in z.files) and not str(npz).count("R192") else "R192"
        name = os.environ.get("STUDENT_NAME", name)
        raw, _ = graph.student_raw(name, Path(work))
        self.net = graph.GraphNet(graph.graph_spec(raw), init="graph").eval()
        with torch.no_grad():
            for k, (kind, tname, dw) in self.net.kind.items():
                a = z[f"w:{tname}"]
                self.net.p[k].copy_(torch.tensor(graph._conv_to_torch(a, dw) if kind == "conv_w" else a))
        self.px, self.torch = 192, torch

    def lm(self, crop):
        with self.torch.no_grad():
            y = self.net(self.torch.tensor(crop[None].astype(np.float32)))
        return (y["Identity"].numpy().reshape(478, 3) * (256.0 / 192.0)).astype(np.float32), float(y["Identity_1"].numpy().ravel()[0])


class _Upsampled:
    """'up<N>:<model.tflite>': the model fed the N px device crop upsampled (bilinear) to its own input size; with the float
    teacher this is the floor of any N px student (the teacher's function on the information an N px crop holds)."""

    def __init__(self, n: int, path: str):
        import frontend as F
        self.m, self.px = F.Mesh(path), n

    def lm(self, crop):
        import cv2
        return self.m.lm(cv2.resize(crop, (self.m.px, self.m.px), interpolation=cv2.INTER_LINEAR))


def _student(path: str, work: str):
    import frontend as F
    p = str(path)
    if p.startswith("up") and ":" in p:
        n, f = p[2:].split(":", 1)
        return _Upsampled(int(n), f)
    return F.Mesh(path) if p.endswith(".tflite") else _TorchStudent(path, work)


def _models_on(im, roi, models, F):
    out = {}
    crops = {}
    for k, net in models.items():
        px = net.px
        if px not in crops:
            crops[px] = F.crop(im, roi, px)
        lm256, logit = net.lm(crops[px])
        lmn, pres = F.decode(lm256, logit, roi)
        out[k] = (lmn, pres)
    return out


def _job(job):
    import sources as S
    from tools.gaze_eval import geometry as G
    F = _W["F"]
    t0 = time.time()
    d = job["rows"]
    base_f = Path(job["base"])
    base = dict(np.load(base_f)) if base_f.exists() else None
    names = (["teacher", "R"] if base is None else []) + list(_W["students"])
    models = {k: (_W[k] if k in ("teacher", "R") else _W["students"][k]) for k in names}
    acc = {}
    meta = {"cell": [], "row": [], "face": [], "det_score": []}
    for i in range(len(d["src"])):
        row = {k: d[k][i] for k in ("K", "dist", "w", "h", "lm")}
        try:
            img = S.read_image(job["set"], str(d["src"][i]))
        except Exception:      # noqa: BLE001
            continue
        for cell, iod in CELLS.items():
            plan = F.plan_similarity(row, iod)
            if plan[0] is None:
                continue
            sim, Kd, K, dist = plan
            im = F.i420_image(F.device_frame(img, K, dist, sim), grey=job["grey"])
            roi, sc = F.detect(im, _W["det"])
            face = roi is not None
            if not face:
                roi = F.track_roi(G.device_landmarks(row["lm"], int(row["w"]), int(row["h"]), K, dist, sim))
            res = _models_on(im, roi, models, F)
            meta["cell"].append(cell)
            meta["row"].append(int(d["index"][i]))
            meta["face"].append(face)
            meta["det_score"].append(sc)
            for k, (lmn, pres) in res.items():
                m = F.measure(lmn, Kd)
                a = acc.setdefault(k, {"lm": [], "pres": [], "ear": [], "R": []})
                a["lm"].append(lmn[:, :2] * [G.DEV_W, G.DEV_H])
                a["pres"].append(pres)
                a["ear"].append(m["ear"] if m else np.full(2, np.nan))
                a["R"].append(m["head_R"] if m else np.full((3, 3), np.nan))
    arr = {f"{k}:{f}": np.asarray(v[f], np.float32) for k, v in acc.items() for f in v}
    arr.update({k: np.asarray(v) for k, v in meta.items()})
    if base is None:
        base_f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(base_f, **{k: v for k, v in arr.items() if not k.split(":")[0] in _W["students"]})
    else:
        if len(base["row"]) != len(arr["row"]) or not (base["row"] == arr["row"]).all():
            raise RuntimeError(f"{base_f}: cached rows differ from this run")
        arr.update({k: v for k, v in base.items() if k.split(":")[0] in ("teacher", "R")})
    arr["set"] = np.full(len(arr["row"]), job["set"])
    arr["subject"] = np.full(len(arr["row"]), job["subject"])
    return arr, round(time.time() - t0, 1)


def plan(per_subject: int, out: Path, sets=None, grey: bool = False):
    import sources as S
    jobs = []
    for s in sets or S.GATE_SETS:
        subs = S.gate_subjects(s)
        bad = set(subs) & S.sealed(s)
        if bad:
            raise S.Refused(f"{s}: sealed {sorted(bad)} in the gate set")
        d = S.rows(s, subs)
        ok = np.isfinite(d["lm"][:, :, :2]).all(axis=(1, 2))
        for j, sub in enumerate(subs):
            idx = np.flatnonzero((d["subject"] == sub) & ok)
            if not len(idx):
                continue
            sel = idx[S.subsample({"subject": d["subject"][idx]}, per_subject, SEED + j)]
            sel = sel[np.argsort(d["src"][sel], kind="stable")]
            rows = {k: d[k][sel] for k in ("src", "K", "dist", "w", "h", "lm")}
            rows["index"] = sel
            jobs.append(dict(set=s, subject=sub, rows=rows, grey=grey,
                             base=str(out / ("base_grey" if grey else "base") / s / f"{sub}.npz")))
    return jobs


def report(all_rows: dict, students: list[str]) -> dict:
    import gates as GT
    sets, cell, face = all_rows["set"], all_rows["cell"], all_rows["face"].astype(bool)
    groups = np.char.add(np.char.add(sets, ":"), all_rows["subject"])
    T = {f: all_rows[f"teacher:{f}"] for f in ("lm", "ear", "R")}
    out = {"rows": int(len(sets)), "per_set_rows": {s: int((sets == s).sum()) for s in np.unique(sets)}}
    scopes = {"pooled": np.ones(len(sets), bool), "lbw": sets == "lbw", "mpiifacegaze": sets == "mpiifacegaze"}
    for model in ["R"] + students:
        res = {}
        for sc, ms in scopes.items():
            for cn in ["all"] + list(CELLS):
                m = ms if cn == "all" else ms & (cell == cn)
                if not m.any():
                    continue
                ok = m & np.isfinite(all_rows[f"{model}:lm"]).all(axis=(1, 2)) & np.isfinite(T["lm"]).all(axis=(1, 2))
                # EAR open level per subject, eye and render cell (one open level per driver and viewing geometry)
                res[f"{sc}/{cn}"] = GT.summary(all_rows[f"{model}:lm"][ok], T["lm"][ok], all_rows[f"{model}:ear"][ok], T["ear"][ok],
                                               all_rows[f"{model}:R"][ok], T["R"][ok], np.char.add(groups[ok], cell[ok]),
                                               all_rows[f"{model}:pres"][m], face[m])
        out[model] = res
    for model in students:
        v = {}
        for key in out[model]:
            if key in out["R"]:
                v[key] = GT.verdict(out[model][key], out["R"][key])
        for cn in ("iod45", "iod60"):
            for sc in scopes:
                k = f"{sc}/{cn}"
                if k in out[model]:
                    v.setdefault(k, {})["G6_found"] = out[model][k]["G6_found"] >= out["R"][k]["G6_found"] - GT.GATE["G6_found_pts"] / 100
        lbw = out[model].get("lbw/all", {})
        if lbw:
            v["lbw/all"]["G6_drop"] = lbw["G6_drop"] <= out["R"]["lbw/all"]["G6_drop"] + GT.GATE["G6_drop_pts"] / 100
        need = ["pooled/all", "lbw/all", "mpiifacegaze/all"]
        gate_pass = all(all(v[k].get(g, True) for g in ("G1", "G2", "G3", "G4")) for k in need if k in v)
        gate_pass &= v.get("lbw/all", {}).get("G6_drop", True)
        gate_pass &= all(v[f"{sc}/{cn}"].get("G6_found", True) for sc in ("pooled", "lbw", "mpiifacegaze") for cn in ("iod45", "iod60")
                         if f"{sc}/{cn}" in v)
        out[f"verdict:{model}"] = {"all_g1_g4_g6_pass": bool(gate_pass), "by_scope": v,
                                   "note": "G5 (end to end) not computed here; quantised exports decide, host float only monitors"}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", nargs="*", default=[], help="tag=path (.tflite quantised student or train.py .npz)")
    ap.add_argument("--out", default=str(WT / "build_models/student/gates"))
    ap.add_argument("--work", default=str(WT / "build_models/student/work"))
    ap.add_argument("--per-subject", type=int, default=50)
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tag", default="report")
    ap.add_argument("--grey", action="store_true", help="grey frames (U = V = 128) for every model, teacher included")
    a = ap.parse_args()
    import graph
    graph.teacher_f32(Path(a.work))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    students = dict(s.split("=", 1) for s in a.students)
    jobs = plan(a.per_subject, out, a.sets, a.grey)
    print(f"{len(jobs)} gate subjects, {sum(len(j['rows']['src']) for j in jobs)} rows x {len(CELLS)} renders", flush=True)
    parts = []
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn"), initializer=_init, initargs=(students, a.work)) as ex:
        for arr, s in ex.map(_job, jobs):
            parts.append(arr)
            print(arr["set"][0] if len(arr["set"]) else "-", arr["subject"][0] if len(arr["subject"]) else "-", len(arr["row"]), s,
                  flush=True)
    keys = set.intersection(*[set(p) for p in parts if len(p["row"])])
    allr = {k: np.concatenate([p[k] for p in parts if len(p["row"])]) for k in keys}
    rep = report(allr, list(students))
    rep["students"] = students
    rep["label"] = "host device-path; R = shipped a16w8 graph vs float teacher, same code" + ("; grey frames (U = V = 128)" if a.grey else "")
    (out / f"{a.tag}.json").write_text(json.dumps(rep, indent=1, default=float))
    for model in ["R"] + list(students):
        r = rep[model].get("pooled/all", {})
        print(model, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
    for model in students:
        print(model, "pass" if rep[f"verdict:{model}"]["all_g1_g4_g6_pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
