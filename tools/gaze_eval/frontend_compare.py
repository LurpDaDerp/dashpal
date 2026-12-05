"""Old vs new front end on the same rows (host device-path): face found, track drop, false faces, and the shipped gaze model's
error two ways: on the frames valid under BOTH front ends (common), and on every frame each front end finds valid (own).
Subject-mean absolute error (score.error_block), device gaze path (score.paths_from_cache "device").

Usage: python -m tools.gaze_eval.frontend_compare --old shipped --new shipped_<tag> [--set lbw mpiifacegaze]
Writes tools/models/gaze/results/m1/frontend_<new>_vs_<old>.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from tools.gaze_eval import devpath as D
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.cli import M1, float_g_ray_for


def _err(g, lab, sub, m):
    m = m & np.isfinite(g).all(1) & np.isfinite(lab).all(1)
    return dict(subject_mean=S.error_block(G.ang_err(g[m], lab[m]), sub[m])["subject_mean"], frames=int(m.sum())) if m.any() else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="shipped")
    ap.add_argument("--new", required=True)
    ap.add_argument("--set", nargs="+", default=["lbw", "mpiifacegaze"])
    a = ap.parse_args(argv)
    p = load_protocol()
    out = dict(what=__doc__.split("\n")[0], label="host device-path", old=a.old, new=a.new, sets={})
    for s in a.set:
        subs = p["sets"][s]["subjects"]["validation"]
        c = {k: D.load_cache(v, s, subs) for k, v in (("old", a.old), ("new", a.new))}
        assert np.array_equal(c["old"]["row_index"], c["new"]["row_index"]), "rows differ"
        lab, sub = c["old"]["label"].astype(np.float64), c["old"]["subject"]
        g, v, row = {}, {}, {}
        for k in ("old", "new"):
            fg = float_g_ray_for(s, c[k]["row_index"])
            gk, vk = S.paths_from_cache(c[k], fg, ray_policy="device")["device"]
            g[k], v[k] = np.asarray(gk, np.float64), np.asarray(vk, bool)
            fl = c[k]["flags"].astype(int)
            found = c[k]["face_feed"].astype(int) > 0
            row[k] = dict(face_share=float(((fl & 1) > 0).mean()), valid_share=float(v[k].mean()),
                          track_drop_share=float((found & ((fl & 1) == 0)).mean()),
                          error_own_valid=_err(g[k], lab, sub, v[k]))
        both = v["old"] & v["new"]
        for k in ("old", "new"):
            row[k]["error_common"] = _err(g[k], lab, sub, both)
        d = {key: row["new"][key] - row["old"][key] for key in ("face_share", "valid_share", "track_drop_share")}
        d["error_common_deg"] = row["new"]["error_common"]["subject_mean"] - row["old"]["error_common"]["subject_mean"]
        d["error_own_deg"] = row["new"]["error_own_valid"]["subject_mean"] - row["old"]["error_own_valid"]["subject_mean"]
        d["rows_new_only_valid"] = int((v["new"] & ~v["old"]).sum())
        d["rows_old_only_valid"] = int((v["old"] & ~v["new"]).sum())
        out["sets"][s] = dict(rows=int(len(lab)), old=row["old"], new=row["new"], new_minus_old=d)
        print(s, json.dumps(d))
    (M1 / f"frontend_{a.new}_vs_{a.old}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
