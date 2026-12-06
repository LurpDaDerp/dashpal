"""F2 check: the firmware's C gaze head (host twin library built with -DDPV_GAZE_CHEAD=1, head switched at run time with
dpvh_gaze_head(1)) against the numpy reference sealed_c.v9_device on the same frames. Label: host device-path.

Per set, rows of the pool_k subsample (non-sealed subjects only) go through the device path (devpath._still, C's front end
settings); the FRAME gaze of the C head is compared with v9_device computed from that frame's own features, ray and head_R.
Also run with head 0 on the same library: its rows must equal the pinned C library's pool_k cache rows (the switch off changes
nothing).

Usage: python -m tools.gaze_eval.f2_head --lib build_we2app_gz/libdpv_host.so [--rows 60] [--procs 8]
Writes tools/models/gaze/results/m1/f2_head_check.json.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import adapters as A
from tools.gaze_eval import devpath as DP
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import sealed_c as SC
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.cli import M1

SETS = ("lbw", "mpiifacegaze", "sjtugaze")


def _init(variant, head):
    DP._init(variant)
    assert DP._W["s"].lib.dpvh_gaze_head(int(head)) == 0


def _rows(set_name, per_subject):
    p = load_protocol()
    sealed = set(p["sets"][set_name]["subjects"]["sealed"])
    jobs, idx = [], []
    for sub in p["sets"][set_name]["subjects"]["train_pool"]:
        assert sub not in sealed
        d = A.load(set_name, [sub])
        n0 = len(d["subject"])
        keep = DC.pick(n0, set_name, sub)
        sel = np.linspace(0, len(keep) - 1, min(per_subject, len(keep))).round().astype(int)
        d2 = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n0 else v) for k, v in d.items()}
        js, _ = DP.plan_rows(d2, sel)
        jobs += js
        idx += [(sub, int(i)) for i in sel]
    return jobs, idx


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--rows", type=int, default=30, help="rows per subject")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    v = dict(DP.SHIPPED, name="f2_check", lib=str(a.lib))
    out = dict(what=__doc__.split("\n")[0], label="host device-path", lib=str(a.lib), sets={})
    for set_name in SETS:
        jobs, idx = _rows(set_name, a.rows)
        res = {}
        for head in (1, 0):
            with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn"), initializer=_init, initargs=(v, head)) as ex:
                res[head] = DP._stack(list(ex.map(DP._still, jobs, chunksize=4)))
        c = res[1]
        g_ref, ok_ref = SC.v9_device(dict(c, ray_annot=np.full((len(jobs), 3), np.nan)), "device")
        valid = (c["flags"].astype(int) & 2) > 0
        both = valid & ok_ref
        d = G.ang_err(c["gaze"][both].astype(np.float64), g_ref[both]) if both.any() else np.array([np.nan])
        # head 0 against the pinned C cache rows
        same = total = 0
        for (sub, i), r in zip(idx, range(len(jobs))):
            cc = np.load(DP.cache_path("pool_k", set_name, sub))
            g0, gc = res[0]["gaze"][r], cc["gaze"][i]
            total += 1
            same += bool(np.all((g0 == gc) | (np.isnan(g0) & np.isnan(gc))))
        out["sets"][set_name] = dict(rows=len(jobs), chead_valid=int(valid.sum()), ref_valid=int(ok_ref.sum()), compared=int(both.sum()),
                                     valid_disagree=int((valid != ok_ref).sum()), max_diff_deg=float(d.max()),
                                     median_diff_deg=float(np.median(d)), head0_rows_identical_to_C=same, head0_rows=total)
        print(set_name, json.dumps(out["sets"][set_name]), flush=True)
    (M1 / "f2_head_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
