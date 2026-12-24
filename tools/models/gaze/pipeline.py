"""Runs the two TFLite graphs (float or quantised) with the C-side steps of cside.py, one frame per invoke as on the device.

Quantised graphs have integer inputs and outputs; the (de)quantisation uses each tensor's scale and zero point, as the C code does.
run_many() spreads frames over worker processes (one interpreter pair per process)."""
from __future__ import annotations

import os

import numpy as np

import cside

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _interp(path, threads=1):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path), num_threads=threads)
    it.allocate_tensors()
    return it


def _io(it):
    ins = sorted(it.get_input_details(), key=lambda d: d["name"])
    outs = it.get_output_details()
    return ins, outs


def _set(it, d, x):
    dt = d["dtype"]
    if dt == np.float32:
        it.set_tensor(d["index"], np.asarray(x, np.float32).reshape(d["shape"]))
    else:
        s, z = d["quantization"]
        it.set_tensor(d["index"], cside.quantize(x, s, z, dt).reshape(d["shape"]))


def _get(it, d):
    v = it.get_tensor(d["index"])
    if d["dtype"] == np.float32:
        return v.astype(np.float32)
    s, z = d["quantization"]
    return cside.dequantize(v, s, z)


class Pipeline:
    def __init__(self, path_a, path_b, threads=1):
        self.a, self.b = _interp(path_a, threads), _interp(path_b, threads)
        self.a_in, self.a_out = _io(self.a)
        self.b_in, self.b_out = _io(self.b)
        self.b_tok = [d for d in self.b_in if list(d["shape"]) == [62, 4]][0]
        self.b_R = [d for d in self.b_in if list(d["shape"]) == [1, 9]][0]

    def frame(self, feat):
        """features (98, 4) -> dict(a6, R (3, 3), e3, e, g, valid) for one frame. The graphs always run (so fidelity can be measured
        on every frame); valid is the C-side gaze-valid rule b-d of cside.py (rule a needs the landmarks)."""
        ht, et = cside.gather(feat)
        _set(self.a, self.a_in[0], ht[None])
        self.a.invoke()
        a6 = _get(self.a, self.a_out[0]).reshape(6)
        R = cside.rot6d(a6)
        _set(self.b, self.b_tok, et[None])
        _set(self.b, self.b_R, R.reshape(1, 9))
        self.b.invoke()
        e3 = _get(self.b, self.b_out[0]).reshape(3)
        e, g = cside.post(R, e3)
        valid = bool(cside.inputs_in_range(feat) and cside.rot6d_ok(a6) and cside.post_ok(R, e3))
        return dict(a6=a6, R=R, e3=e3, e=e, g=g, valid=valid)

    def run(self, feats):
        out = {k: [] for k in ("a6", "R", "e3", "e", "g", "valid")}
        for f in feats:
            r = self.frame(f)
            for k in out:
                out[k].append(r[k])
        return {k: np.stack(v) for k, v in out.items()}


_W = None


def _init(pa, pb):
    global _W
    _W = Pipeline(pa, pb)


def _work(x):
    return _W.run(x)


def run_many(path_a, path_b, feats, workers=8, chunk=2000):
    """All frames of feats (n, 98, 4) -> dict of stacked outputs (float32), order kept."""
    if len(feats) <= chunk or workers <= 1:
        return Pipeline(path_a, path_b).run(feats)
    import multiprocessing as mp
    parts = [feats[i:i + chunk] for i in range(0, len(feats), chunk)]
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(str(path_a), str(path_b))) as pool:
        res = pool.map(_work, parts)
    return {k: np.concatenate([r[k] for r in res]) for k in res[0]}
