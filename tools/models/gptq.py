"""GPTQ weight rounding (Frantar et al. 2022, 'Optimal Brain Quantization' applied per layer) for
the int8 per-channel weights of CONV_2D / DEPTHWISE_CONV_2D layers.

Post-training only: the weights stay the network's own float weights; GPTQ only decides, column by
column, how each weight is rounded to the int8 grid of its channel, pushing the rounding error of
earlier columns onto later ones so the layer output on calibration inputs changes least.
H = E[x x^T] over input patches x of the layer, collected from the float model on calibration crops.
"""
from __future__ import annotations

import numpy as np

import common as C

OP = C.OP


def _patches(x: np.ndarray, kh, kw, sh, sw, same: bool) -> np.ndarray:
    """x: H x W x Cin -> (positions, kh*kw*Cin) in TFLite weight order (kh, kw, cin)."""
    H, W, Cn = x.shape
    if same:
        oh, ow = -(-H // sh), -(-W // sw)
        ph = max((oh - 1) * sh + kh - H, 0)
        pw = max((ow - 1) * sw + kw - W, 0)
        x = np.pad(x, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)))
    else:
        oh, ow = (H - kh) // sh + 1, (W - kw) // sw + 1
    s = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(0, 1))  # oh', ow', C, kh, kw
    s = s[: (oh - 1) * sh + 1: sh, : (ow - 1) * sw + 1: sw]
    return np.ascontiguousarray(s.transpose(0, 1, 3, 4, 2)).reshape(oh * ow, kh * kw * Cn)


def hessians(float_path, inputs: np.ndarray, ops: list[int], per_image: int = 256, seed: int = 0) -> dict:
    """{op_index: H} with H = mean of x x^T over sampled input patches (CONV_2D) or
    {op_index: (C, k, k) per-channel H} (DEPTHWISE_CONV_2D)."""
    m = C.load(float_path)
    g = m.subgraphs[0]
    it = C.interpreter(float_path, preserve=True)
    di = it.get_input_details()[0]
    rng = np.random.default_rng(seed)
    acc, cnt = {}, {}
    for x in inputs:
        it.set_tensor(di["index"], x[None].astype(np.float32))
        it.invoke()
        for i in ops:
            op = g.operators[i]
            o = op.builtinOptions
            W = g.tensors[op.inputs[1]]
            a = it.get_tensor(op.inputs[0])[0].astype(np.float64)
            kh, kw = int(W.shape[1]), int(W.shape[2])
            P = _patches(a, kh, kw, o.strideH, o.strideW, o.padding == 0)
            if len(P) > per_image:
                P = P[rng.integers(0, len(P), per_image)]
            if C.code_of(m, op) == OP.CONV_2D:
                h = P.T @ P
            else:  # depthwise: per channel k x k
                Pc = P.reshape(len(P), kh * kw, -1)
                h = np.einsum("pkc,plc->ckl", Pc, Pc)
            acc[i] = acc.get(i, 0) + h
            cnt[i] = cnt.get(i, 0) + len(P)
    return {i: acc[i] / cnt[i] for i in acc}


def gptq_rows(W: np.ndarray, H: np.ndarray, scale: np.ndarray, damp: float = 0.01) -> np.ndarray:
    """W: O x D float, H: D x D, scale: O (per-row int8 step). Returns int8 O x D."""
    W = W.astype(np.float64).copy()
    H = H.astype(np.float64).copy()
    D = W.shape[1]
    dead = np.diag(H) <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += damp * np.mean(np.diag(H)) * np.eye(D)
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T     # upper
    Q = np.zeros_like(W)
    s = scale[:, None]
    for j in range(D):
        w = W[:, j]
        q = np.clip(np.round(w / scale), -127, 127)
        Q[:, j] = q
        err = (w - q * scale) / Hinv[j, j]
        if j + 1 < D:
            W[:, j + 1:] -= np.outer(err, Hinv[j, j + 1:])
    return Q.astype(np.int8)


_MEMO: dict = {}


def quantize_weights(code: int, W: np.ndarray, H, scale: np.ndarray) -> np.ndarray:
    """GPTQ int8 weights for one layer in TFLite layout (memoised on the inputs)."""
    import hashlib
    key = hashlib.sha1(W.tobytes() + np.asarray(scale).tobytes() + np.asarray(H if code == OP.CONV_2D else H).tobytes()).hexdigest()
    if key not in _MEMO:
        _MEMO[key] = _quantize_weights(code, W, H, scale)
    return _MEMO[key]


def _quantize_weights(code: int, W: np.ndarray, H, scale: np.ndarray) -> np.ndarray:
    if code == OP.CONV_2D:
        O = W.shape[0]
        return gptq_rows(W.reshape(O, -1), H, scale).reshape(W.shape)
    # depthwise [1, kh, kw, C]: each channel its own row with its own k x k Hessian
    _, kh, kw, Cn = W.shape
    out = np.zeros(W.shape, np.int8)
    for c in range(Cn):
        q = gptq_rows(W[0, :, :, c].reshape(1, -1), H[c], scale[c:c + 1])
        out[0, :, :, c] = q.reshape(kh, kw)
    return out
