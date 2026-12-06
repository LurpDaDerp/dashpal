"""Device-path training caches for V8 (PROTOCOL amendment 6, section 15.4). Label: host device-path.

The shipped front end (devpath variant "shipped") on a fixed subsample of the non-sealed training pool of LBW, MPIIFaceGaze,
SJTUgaze and Columbia: per subject, in the adapter's row order, rows offset, offset + k, ... with
offset = numpy.random.default_rng([20261205, zlib.crc32(set_name), zlib.crc32(subject)]).integers(k); k = 5 for LBW,
MPIIFaceGaze, SJTUgaze, k = 1 for Columbia. Validation subjects (cached in full by devpath) are not re-run: subsample(...) picks
the same rows from their full caches. Output build_models/gaze/devpath/pool_k/<set>/<subject>.npz (same keys as devpath caches).

Usage: nice -n 19 .venv/bin/python -B -m tools.gaze_eval.arms.devcache [--procs 8] [--sets lbw,...] [--dry]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import zlib
from pathlib import Path

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import devpath as DP
from tools.gaze_eval import load_protocol

SEED = 20261205
K = {"lbw": 5, "mpiifacegaze": 5, "sjtugaze": 5, "columbia": 1}
NAME = "pool_k"


def offset(set_name, subject, k):
    return int(np.random.default_rng([SEED, zlib.crc32(set_name.encode()), zlib.crc32(str(subject).encode())]).integers(k))


def pick(n, set_name, subject):
    k = K[set_name]
    return np.arange(offset(set_name, subject, k), n, k)


def path(set_name, subject):
    return DP.CACHE / _NAME[0] / set_name / f"{subject}.npz"


_NAME = [NAME]   # --name: another cache folder for a front-end variant on the same rows


def pinned_variant(lib, extra=None):
    """The shipped variant with the host library copied into the cache folder (sha256 recorded), so a rebuild of build_we2app
    cannot change the front end in the middle of a run."""
    src = Path(lib)
    h = hashlib.sha256(src.read_bytes()).hexdigest()
    dst = DP.CACHE / _NAME[0] / "lib" / f"{src.stem}_{h[:12]}.so"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
    v = dict(DP.SHIPPED, **(extra or {}))
    v.update(name=(extra or {}).get("name", NAME), lib=str(dst), lib_source=str(src), lib_sha256=h)
    return v


def build_subject(set_name, subject, procs, variant=None):
    variant = variant or DP.SHIPPED
    out_path = path(set_name, subject)
    if out_path.exists():
        return "cached", 0, 0.0
    d = A.load(set_name, [subject])
    n0 = len(d["subject"])
    keep = pick(n0, set_name, subject)
    d = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n0 else v) for k, v in d.items()}
    t0 = time.time()
    jobs, meta = DP.plan_rows(d)
    out = DP._stack(DP.run_jobs(jobs, variant, procs))
    n = len(jobs)
    ray_fl = np.array([DP.float_ray(d, i) for i in range(n)], np.float64)
    out.update(subject=d["subject"], unit=d["unit"], camera=d["camera"], row_index=d["row_index"], src=d["src"],
               label=d["label"], label_pub=d["label_pub"], ray_annot=d["ray_annot"], eye_mm=d["eye_mm"], head_R_truth=d["head_R"],
               K=d["K"], ray_float=ray_fl, sim=np.array([m["sim"] for m in meta]), shift=np.array([m["shift"] for m in meta]),
               lens=np.array([m["lens"] for m in meta], np.float32), box_src=np.array([m["box_src"] for m in meta]))
    info = dict(set=set_name, subject=subject, variant=variant, subsample=dict(k=K[set_name], offset=offset(set_name, subject, K[set_name]),
                seed=SEED, rows_full=n0), rows=n, seconds=round(time.time() - t0, 1), procs=procs, label="host device-path",
                protocol="docs/gaze_eval/PROTOCOL.md section 15.4")
    out["meta"] = np.array(json.dumps(info))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(out_path)
    return "built", n, info["seconds"]


def subsample_validation(set_name, subject):
    """Rows of a full devpath cache picked by the same rule (adapter order = cache order: devpath caches every adapter row)."""
    c = np.load(DP.cache_path("shipped", set_name, subject), allow_pickle=False)
    n = len(c["row_index"])
    keep = pick(n, set_name, subject)
    return {k: (c[k][keep] if c[k].ndim >= 1 and len(c[k]) == n else c[k]) for k in c.files if k != "meta"}


def plan(p):
    out = []
    for s in K:
        val = set(p["sets"][s]["subjects"]["validation"])
        sealed = set(p["sets"][s]["subjects"]["sealed"])
        for sub in p["sets"][s]["subjects"]["train_pool"]:
            assert sub not in sealed
            out.append((s, sub, sub in val))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--sets", default=",".join(K))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--lib", default="", help="host library to pin (copied, sha256 in every meta)")
    ap.add_argument("--variant-json", default="", help="devpath variant overrides, e.g. the association settings")
    ap.add_argument("--name", default=NAME, help="cache folder (default pool_k); another name for a front-end variant")
    ap.add_argument("--subjects", default="", help="only these subjects (comma list)")
    ap.add_argument("--rebuild-validation", action="store_true", help="validation subjects rebuilt at the subsample rows")
    a = ap.parse_args(argv)
    p = load_protocol()
    _NAME[0] = a.name
    todo = [(s, sub, v) for s, sub, v in plan(p) if s in a.sets.split(",") and (not a.subjects or sub in a.subjects.split(","))]
    print(f"{len(todo)} subjects ({sum(v for *_, v in todo)} validation, from full caches)", flush=True)
    if a.dry:
        return
    variant = pinned_variant(a.lib, json.loads(a.variant_json) if a.variant_json else None) if a.lib else None
    if variant:
        print("variant", json.dumps(variant), flush=True)
    t0 = time.time()
    total = 0
    for s, sub, is_val in todo:
        if is_val and not a.rebuild_validation:
            continue
        st, n, sec = build_subject(s, sub, a.procs, variant)
        total += n
        print(f"{s} {sub}: {st} {n} rows {sec} s; total {total} rows, {round((time.time() - t0) / 60, 1)} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
