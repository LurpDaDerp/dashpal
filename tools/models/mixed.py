#!/usr/bin/env python3
"""Per-layer sensitivity and mixed int8 / int16x8 precision search for the rewritten landmark graph.

Units of precision are 'blocks': the ops between two residual-stream tensors (one residual block of
the mesh, with its PReLU rewrites), plus the stem and the heads. The search never looks at the
held-out crops: it uses a validation slice of the calibration crops (not used for ranges or GPTQ).

  mixed.py --float lm_f32_dwmax_minmax.tflite --out mp_search.json
Steps:
  1. calibration statistics + GPTQ Hessians on the calibration crops (minus the validation slice);
  2. all-int16 baseline; then, for every block, the error when only that block runs int8
     (degradation, measured on the validation slice);
  3. greedy: start all-int8 (heads 16x8), move the most sensitive blocks to int16 until the
     validation error meets the gates with a margin.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import quant as Q  # noqa: E402

OP = C.OP


def blocks(float_path: Path) -> list[list[int]]:
    """Split the op list at every op that writes a residual-stream tensor (ADD outputs, the stream
    PReLU-rewrite outputs) so each block = one residual block's ops."""
    m = C.load(float_path)
    g = m.subgraphs[0]
    heads = Q.head_ops_of(float_path)
    prod, cons = C.prod_cons(g)
    out, cur = [], []
    for i, op in enumerate(g.operators):
        if i in heads or (prod.get(op.inputs[0]) in heads if op.inputs else False):
            continue
        cur.append(i)
        c = C.code_of(m, op)
        # a block ends at the op producing the input of the next block's first 1x1 conv and of an ADD skip
        t = op.outputs[0]
        nxt = [C.code_of(m, g.operators[j]) for j in cons.get(t, [])]
        if c in (OP.MAXIMUM, OP.MINIMUM, OP.PRELU, OP.ADD) and (OP.ADD in nxt or OP.MAX_POOL_2D in nxt) and OP.CONV_2D in nxt:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


class Searcher:
    def __init__(self, float_path: Path, calib: np.ndarray, val: np.ndarray, ref_val: np.ndarray, cache: Path,
                 mode: str = "minmax", use_gptq: bool = True):
        self.fp = float_path
        self.val = val
        self.ref = ref_val
        self.mode = mode
        if cache.exists():
            self.st, self.hess = pickle.loads(cache.read_bytes())
        else:
            self.st = Q.calibrate(float_path, calib, sample=256)
            self.hess = None
            if use_gptq:
                import gptq
                m = C.load(float_path)
                convs = [i for i, op in enumerate(m.subgraphs[0].operators)
                         if C.code_of(m, op) in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D)]
                self.hess = gptq.hessians(float_path, calib, convs, per_image=64)
            cache.write_bytes(pickle.dumps((self.st, self.hess)))
        self.heads = Q.head_ops_of(float_path)
        self.nops = len(C.load(float_path).subgraphs[0].operators)

    def build(self, int16: set, out: Path) -> Path:
        Q.quantize(self.fp, out, self.st, mode=self.mode, int16_ops=set(int16), head_ops=self.heads, hess=self.hess)
        return out

    def score(self, int16: set, tmp: Path) -> dict:
        p = self.build(int16, tmp)
        return C.fidelity(C.run_mesh(p, self.val)["lm"], self.ref)


def gates_ok(f: dict, margin: float = 1.0) -> bool:
    return f["eye_iris_mean_px"] <= 0.8 * margin and f["iris_rel_eye_p95_pct"] <= 2.7 * margin


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--float", type=Path, required=True)
    ap.add_argument("--calib", type=Path, default=C.WORK / "data" / "crops_calib.npz")
    ap.add_argument("--extra-calib", type=Path, default=C.ROOT / "artifacts" / "calib_crops.npz")
    ap.add_argument("--n-val", type=int, default=96)
    ap.add_argument("--mode", default="minmax")
    ap.add_argument("--margin", type=float, default=0.85)
    ap.add_argument("--cle", type=float, default=0.0, help="cross-layer equalisation power (0 = off) applied to the float graph first")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fp = a.float if a.float.is_absolute() else C.WORK / a.float
    z = np.load(a.calib)
    X = z["mesh_u8"]
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(X))
    val_idx, cal_idx = perm[: a.n_val], perm[a.n_val:]
    cal = X[cal_idx]
    if a.extra_calib and a.extra_calib.exists():
        import calib_set
        e = np.load(a.extra_calib)
        # only LBW calibration subjects 01-20 (the first build also used the 85 subject 21-28 crops, which are
        # held-out people; its caches cache_lm_f32_dwmax_minmax*_minmax.pkl in build_models_probe/t1 hold them)
        cal = np.concatenate([cal, e["mesh_u8"][calib_set.extra_clean_mask(e["sessions"])]])
    calf = cal.astype(np.float32) / 255.0
    val = X[val_idx]
    ref = C.run_mesh(fp, val)["lm"]
    if a.cle > 0:
        import equalize as E
        import prelu_rewrite as R
        eq = C.WORK / f"{fp.stem}_cle{int(round(a.cle * 100))}.tflite"
        cm = E.channel_max(fp, calf[::2])
        E.equalize(fp, eq, cm, power=a.cle)
        print("CLE float check (TFLite float32 max abs diff)", R.check(fp, eq, val[:4]), flush=True)
        fp = eq
    cache = C.WORK / f"cache_{fp.stem}_{a.mode.replace(':', '')}.pkl"
    S = Searcher(fp, calf, val, ref, cache, a.mode)
    B = blocks(fp)
    tmp = C.WORK / f"_mp_{fp.stem}.tflite"
    allops = set(range(S.nops))
    res = {"float": str(fp), "mode": a.mode, "n_cal": int(len(cal)), "n_val": int(len(val)), "blocks": B}
    res["all16"] = S.score(allops, tmp)
    res["all8"] = S.score(set(), tmp)
    print("all16", res["all16"], "\nall8", res["all8"], flush=True)
    sens = []
    for k, b in enumerate(B):
        f = S.score(allops - set(b), tmp)
        sens.append({"block": k, "ops": len(b), "eye_iris": f["eye_iris_mean_px"], "iris_rel_p95": f["iris_rel_eye_p95_pct"],
                     "all478": f["all478_mean_px"]})
        print("block", k, len(b), round(f["eye_iris_mean_px"], 3), round(f["iris_rel_eye_p95_pct"], 3), flush=True)
    res["sensitivity"] = sens
    base = res["all16"]
    order = sorted(range(len(B)), key=lambda k: -((sens[k]["eye_iris"] - base["eye_iris_mean_px"]) / 0.8
                                                  + (sens[k]["iris_rel_p95"] - base["iris_rel_eye_p95_pct"]) / 2.7))
    # smallest prefix of the sensitivity order that meets the gates (binary search), then drop
    # chosen blocks again, the most expensive (largest tensors) first, while the gates still hold
    path = []
    cache_scores = {}

    def sc(ks):
        key = tuple(sorted(ks))
        if key not in cache_scores:
            ops = set().union(*[set(B[k]) for k in ks]) if ks else set()
            cache_scores[key] = S.score(ops, tmp)
            f = cache_scores[key]
            path.append({"int16_blocks": list(key), "eye_iris": f["eye_iris_mean_px"], "iris_rel_p95": f["iris_rel_eye_p95_pct"]})
            print("try", len(key), round(f["eye_iris_mean_px"], 3), round(f["iris_rel_eye_p95_pct"], 3), flush=True)
        return cache_scores[key]
    lo, hi = 0, len(order)
    if not gates_ok(sc(order), a.margin):
        print("all-int16 order fails the margin", flush=True)
    while lo < hi:
        mid = (lo + hi) // 2
        if gates_ok(sc(order[:mid]), a.margin):
            hi = mid
        else:
            lo = mid + 1
    chosen_k = list(order[:lo])
    m = C.load(fp)
    g = m.subgraphs[0]
    cost = {k: sum(int(np.prod(g.tensors[g.operators[i].outputs[0]].shape)) for i in B[k]) for k in chosen_k}
    for k in sorted(chosen_k, key=lambda k: -cost[k]):
        trial = [x for x in chosen_k if x != k]
        if gates_ok(sc(trial), a.margin):
            chosen_k = trial
    chosen = set().union(*[set(B[k]) for k in chosen_k]) if chosen_k else set()
    f = sc(chosen_k)
    res["int16_blocks"] = sorted(chosen_k)
    res["greedy"] = path
    res["int16_ops"] = sorted(chosen)
    res["final_val"] = f
    C.write_json(a.out, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
