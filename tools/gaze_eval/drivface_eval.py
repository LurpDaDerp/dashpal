"""DrivFace (606 in-car 640x480 frames, 4 drivers, head-angle classes lr / f / lf): E1 as shipped on the host device path, frames
used as they are (device K = the firmware default lens; the real lens is unknown). Report only: face found, eye_ok, and whether
the device head yaw separates the three head classes. Stages: float (.venv), device (.venv-models), score."""
import json, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/lurpd/dev/dashpal/.claude/worktrees/firmware-4.0-gaze")
from tools.gaze_eval import rtgene_eval as R
WT = Path("/home/lurpd/dev/dashpal/.claude/worktrees/firmware-4.0-gaze")
IMG = sorted(Path("/home/lurpd/DevelopmentWSL2/Datasets/DrivFace/x/DrivImages").glob("*.jpg"))
OUT = WT / "build_models/gaze/drivface"; RES = WT / "tools/models/gaze/results/a4/drivface.json"

def meta(p):
    m = re.match(r"(\d+)_(\d+)_Driv_(\d+)_(lr|f|ll)\s*\.jpg", p.name)
    return m.group(2), m.group(4)

def stage_float():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8, mp_context=get_context("spawn"), initializer=R._finit) as ex:
        res = list(ex.map(R._fjob, IMG, chunksize=8))
    lm = np.full((len(IMG), 478, 3), np.nan, np.float32)
    for k, r in enumerate(res):
        if r is not None: lm[k] = r[0]
    np.savez_compressed(OUT / "float.npz", lm=lm)
    print("float found %.3f" % np.isfinite(lm[:, 0, 0]).mean())

def stage_device():
    from tools.gaze_eval import a4_curve as AC, devpath as D, sealed_e1 as SE, geometry as G
    lm = np.load(OUT / "float.npz")["lm"]; n = len(IMG)
    K = np.tile([G.DEV_F, G.DEV_F, G.DEV_C_CV[0], G.DEV_C_CV[1]], (n, 1))
    d = dict(set="drivface", subject=np.array([meta(p)[0] for p in IMG]), src=np.array([str(p) for p in IMG]), K=K,
             dist=np.zeros((n, 5)), w=np.full(n, 640), h=np.full(n, 480), lm=lm, eye_mm=np.full((n, 3), np.nan), flags={})
    jobs, _ = D.plan_rows(d, None, iod=None)
    for i, j in enumerate(jobs): j["arm"], j["seed"] = "ideal", (0, 0, i)
    variant = dict(SE.variant(True), name="drivface")
    with ProcessPoolExecutor(12, mp_context=get_context("spawn"), initializer=AC._winit, initargs=(variant,)) as ex:
        o = D._stack(list(ex.map(AC._wjob, jobs, chunksize=4)))
    np.savez_compressed(OUT / "dev.npz", **o)
    print("device face %.3f" % (o["flags"] & 1).astype(bool).mean())

def stage_score():
    z = np.load(OUT / "dev.npz"); fl = np.load(OUT / "float.npz")["lm"]
    face = (z["flags"] & 1).astype(bool)
    eok = z["eye_ok"].astype(bool).all(1) if "eye_ok" in z.files else np.zeros(len(face), bool)
    subj = np.array([meta(p)[0] for p in IMG]); cls = np.array([meta(p)[1] for p in IMG])
    yaw = z["head_ypr_deg"][:, 0].astype(float)
    out = dict(source="DrivFace (UCI 378); academic use only; evaluation only", frames=len(IMG),
               float_found=round(float(np.isfinite(fl[:, 0, 0]).mean()), 3), device_face=round(float(face.mean()), 3),
               eye_ok_of_face=round(float(eok[face].mean()), 3), iod_px_p5_p50_p95=[round(float(np.percentile(z["iod_px"][face], q)), 1) for q in (5, 50, 95)],
               by_class={}, by_driver={})
    for c in ("lr", "f", "ll"):
        s = face & (cls == c)
        out["by_class"][c] = dict(n=int((cls == c).sum()), face=round(float(face[cls == c].mean()), 3),
                                  eye_ok=round(float(eok[s].mean()), 3) if s.any() else None,
                                  head_yaw_p5_p50_p95=[round(float(np.percentile(yaw[s], q)), 1) for q in (5, 50, 95)] if s.any() else None)
    for u in sorted(set(subj)):
        r = {}
        for c in ("lr", "f", "ll"):
            s = face & (cls == c) & (subj == u)
            r[c] = round(float(np.median(yaw[s])), 1) if s.sum() else None
        # separation: share of face frames whose yaw is nearer their own class median than another class's (per driver)
        med = {c: v for c, v in r.items() if v is not None}
        s = face & (subj == u)
        hit = [min(med, key=lambda c: abs(yaw[i] - med[c])) == cls[i] for i in np.flatnonzero(s)]
        r["nearest_median_correct"] = round(float(np.mean(hit)), 3) if hit else None
        r["n_face"] = int(s.sum())
        out["by_driver"][u] = r
    # one threshold pair for all drivers: |yaw| beyond the midpoint between the frontal and turned medians
    RES.write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))

if __name__ == "__main__":
    {"float": stage_float, "device": stage_device, "score": stage_score}[sys.argv[1]]()
