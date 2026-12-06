"""G5 fixed head combinations (M7.20 item A; no fitting): per frame, from cached gaze channels of V9_R192 and bins_gate (100-Driver:
V9_R192 'all' and the bins_gate ship C head 659a0707; LBW: each head's CV fold models), camera-frame unit vectors g.
Convention (g5_engine._yp): yaw = atan2(g_x, -g_z), pitch = asin(-g_y), degrees, camera frame.
  E1  unit mean: normalise(g_V9 + g_bins) (each prediction as a unit vector, equal weights), angles read back by the same convention
  E2  yaw of V9_R192, pitch of bins_gate: g = (cos p sin y, -sin p, -cos p cos y)
Validity (product rule): bins_gate invalid -> V9_R192 alone; V9_R192 invalid -> the frame is invalid. Writes build_engine/g5/gaze_E1_<v>.npz, gaze_E2_<v>.npz for v in dp (host device-path),
fl (host float); then g5_engine replay --models E1_dp,E2_dp,E1_fl,E2_fl.

    .venv/bin/python -B -m tools.gaze_eval.g5_combo
"""
from __future__ import annotations

import os

import numpy as np

from tools.gaze_eval import g5_engine as GE

G5 = GE.G5


def combine(gv, gb):
    okv = np.isfinite(gv).all(1)
    ok = okv & np.isfinite(gb).all(1)
    e1 = np.full_like(gv, np.nan)
    e2 = np.full_like(gv, np.nan)
    solo = okv & ~ok                              # ridge valid, per-eye head invalid: the ridge alone
    e1[solo] = gv[solo] / np.linalg.norm(gv[solo], axis=1, keepdims=True)
    e2[solo] = e1[solo]
    a = gv[ok] / np.linalg.norm(gv[ok], axis=1, keepdims=True)
    b = gb[ok] / np.linalg.norm(gb[ok], axis=1, keepdims=True)
    s = a + b
    e1[ok] = s / np.linalg.norm(s, axis=1, keepdims=True)
    yw = np.radians(GE._yp(a)[0])
    pt = np.radians(GE._yp(b)[1])
    e2[ok] = np.stack([np.cos(pt) * np.sin(yw), -np.sin(pt), -np.cos(pt) * np.cos(yw)], 1)
    return e1, e2, ok


def main():
    for v in ("dp", "fl"):
        out1, out2 = {}, {}
        with np.load(G5 / f"gaze_V9_R192_{v}.npz", allow_pickle=False) as zv, np.load(G5 / f"gaze_bins_gate_ship_{v}.npz", allow_pickle=False) as zb:
            for name in GE.STREAM_NAMES:
                gv, gb = zv[name], zb[name]
                e1, e2, ok = combine(gv, gb)
                out1[name], out2[name] = e1, e2
                print(v, name, "both valid", int(ok.sum()), "ridge only", int((np.isfinite(gv).all(1) & ~ok).sum()),
                      "per-eye only (invalid)", int((np.isfinite(gb).all(1) & ~np.isfinite(gv).all(1)).sum()), flush=True)
        for tag, o in (("E1", out1), ("E2", out2)):
            p = G5 / f"gaze_{tag}_{v}.npz"
            tmp = p.with_name(p.stem + ".tmp.npz")
            np.savez_compressed(tmp, **o)
            os.replace(tmp, p)


if __name__ == "__main__":
    main()
