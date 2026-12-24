"""NPU-friendly float graphs of gaze-deploy's control_s0 network (same weights, same maths, no architecture change).

The network is split where note C section 9 / ARCHITECTURE section 3.5 put the CPU work:
  graph A  head stream:  head tokens [40, 2]                -> a6 [1, 6]  (before rot6d)
  graph B  eye stream:   eye tokens [62, 4], R row-major [1, 9] -> e3 [1, 3] (before the L2 normalisation)
Token gathers, rot6d, the two L2 normalisations and g = normalize(R e) run in C (cside.py is the reference).

Op mapping (TFLite builtins, all on the Ethos-U55 operator list): Linear -> FULLY_CONNECTED; LayerNorm -> MEAN, SUB, MUL (d*d),
MEAN, ADD(eps), RSQRT, two Newton steps r <- r (1.5 - 0.5 v r^2) (MUL, MUL, SUB, MUL; exact in float; they remove
the error of the integer RSQRT lookup table), MUL, MUL(gamma), ADD(beta); exact erf GELU -> GELU; attention -> FULLY_CONNECTED (q, k, v with the
1/sqrt(32) scale folded into the q weights), RESHAPE, TRANSPOSE, BATCH_MATMUL, SOFTMAX, BATCH_MATMUL; CLS / cond / token rows ->
CONCATENATION. In the second (last) encoder layer only the CLS row is used downstream, so its query, attention output and MLP are
computed for that row only (keys and values still use every row): an exact pruning of unused outputs, not a change of the network.
The CLS row's first LayerNorm (layer 0, norm1) is a constant and is computed offline (exact; see encoder()).

Usage: $PY_TF tools/models/gaze/gz_graphs.py [--weights W.npz] [--out-dir DIR] [--tag TAG]
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from paths import BUILD, out_path

D, HEADS, HD = 128, 4, 32
EPS = 1e-5
NEWTON = 2      # Newton steps after RSQRT in every LayerNorm (0 = plain RSQRT)


def _tf():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    return tf


def split_weight(Wt):
    """Wt (out, in) -> (W_hi, W_lo) with W_hi + W_lo = Wt: W_hi on the per-output-channel int8 grid (scale max|W_c| / 127, the
    converter's own choice), W_lo the remainder. Two FULLY_CONNECTEDs (hi, lo) and an ADD give about 16-bit weight precision with the
    8-bit weights the Ethos-U55 requires; in float the sum is the same linear layer."""
    Wt = np.asarray(Wt, np.float64)
    sc = np.maximum(np.abs(Wt).max(1, keepdims=True), 1e-30) / 127.0
    hi = np.clip(np.round(Wt / sc), -127, 127) * sc
    return hi.astype(np.float32), (Wt - hi).astype(np.float32)


def build_fns(W, tf, split=()):
    """tf.functions for graph A and graph B from a PyTorch state dict W (numpy). split: linear-layer kinds computed as two FCs
    (hi + lo weights, see split_weight): any of embed, cond, q, k, v, out, lin1, lin2, head."""
    c = lambda a: tf.constant(np.asarray(a, np.float32))  # noqa: E731
    split = set(split)

    def linear(x, Wt, b, kind):
        if kind in split:
            hi, lo = split_weight(Wt)
            return (tf.matmul(x, c(hi.T)) + c(b)) + tf.matmul(x, c(lo.T))
        return tf.matmul(x, c(np.asarray(Wt, np.float32).T)) + c(b)

    KIND = {"h_embed": "embed", "e_embed": "embed", "e_cond": "cond", "h_head": "head", "e_head": "head"}

    def fc(x, name):
        kind = KIND.get(name, name.split(".")[-1].replace("linear", "lin").replace("out_proj", "out"))
        return linear(x, W[name + ".weight"], W[name + ".bias"], kind)

    def ln(x, name):
        d = x - tf.reduce_mean(x, axis=-1, keepdims=True)
        v = tf.reduce_mean(d * d, axis=-1, keepdims=True) + EPS
        r = tf.math.rsqrt(v)
        for _ in range(NEWTON):                      # r <- r (1.5 - 0.5 v r^2): exact in float, removes the integer RSQRT table error
            r = r * (1.5 - (0.5 * v) * (r * r))
        return d * r * c(W[name + ".weight"]) + c(W[name + ".bias"])

    def heads(x, n):
        return tf.transpose(tf.reshape(x, [n, HEADS, HD]), [1, 0, 2])

    def attn(y_all, y_q, pre):
        n, nq = int(y_all.shape[0]), int(y_q.shape[0])
        Win, bin_ = W[pre + ".self_attn.in_proj_weight"], W[pre + ".self_attn.in_proj_bias"]
        s = 1.0 / np.sqrt(HD)
        q = linear(y_q, Win[:D] * s, bin_[:D] * s, "q")
        k = linear(y_all, Win[D:2 * D], bin_[D:2 * D], "k")
        v = linear(y_all, Win[2 * D:], bin_[2 * D:], "v")
        p = tf.nn.softmax(tf.matmul(heads(q, nq), heads(k, n), transpose_b=True), axis=-1)
        o = tf.reshape(tf.transpose(tf.matmul(p, heads(v, n)), [1, 0, 2]), [nq, D])
        return fc(o, pre + ".self_attn.out_proj")

    def mlp(x, pre):
        return fc(tf.nn.gelu(fc(x, pre + ".linear1"), approximate=False), pre + ".linear2")

    def ln_np(x, name):
        x = np.asarray(x, np.float64)
        d = x - x.mean(-1, keepdims=True)
        return (d / np.sqrt((d * d).mean(-1, keepdims=True) + EPS) * W[name + ".weight"] + W[name + ".bias"]).astype(np.float32)

    def encoder(rows, stream):
        """rows: the non-CLS rows (tokens, plus cond in the eye stream). The CLS row enters as a constant, and so does its first
        LayerNorm (LN1 of layer 0 on a constant row is a constant): computing it offline is exact and keeps its tiny variance
        (about 0.001, against 0.05-2 for the other rows) out of the RSQRT input range."""
        p0, p1 = f"{stream}_encoder.layers.0", f"{stream}_encoder.layers.1"
        cls = W[f"{stream}_cls"][0]
        s = tf.concat([c(cls), rows], axis=0)
        y = tf.concat([c(ln_np(cls, p0 + ".norm1")), ln(rows, p0 + ".norm1")], axis=0)
        s = s + attn(y, y, p0)
        s = s + mlp(ln(s, p0 + ".norm2"), p0)
        y = ln(s, p1 + ".norm1")
        s0 = s[0:1] + attn(y, y[0:1], p1)              # last layer: CLS row only
        s0 = s0 + mlp(ln(s0, p1 + ".norm2"), p1)
        return s0

    @tf.function(input_signature=[tf.TensorSpec([40, 2], tf.float32, name="head_tokens")])
    def graph_a(head_tokens):
        t = fc(head_tokens, "h_embed") + c(W["h_token_id"][0])
        return {"a6": fc(ln(encoder(t, "h"), "h_norm"), "h_head")}

    @tf.function(input_signature=[tf.TensorSpec([62, 4], tf.float32, name="eye_tokens"), tf.TensorSpec([1, 9], tf.float32, name="head_R")])
    def graph_b(eye_tokens, head_R):
        t = fc(eye_tokens, "e_embed") + c(W["e_token_id"][0])
        rows = tf.concat([fc(head_R, "e_cond"), t], axis=0)
        return {"e3": fc(ln(encoder(rows, "e"), "e_norm"), "e_head")}

    return graph_a, graph_b


def convert(fn, tf):
    conv = tf.lite.TFLiteConverter.from_concrete_functions([fn.get_concrete_function()], fn)
    conv.optimizations = []
    return conv.convert()


def build(weights, out_dir, tag, split=()):
    tf = _tf()
    z = np.load(weights)
    W = {k: z[k].astype(np.float32) for k in z.files}
    ga, gb = build_fns(W, tf, split)
    paths = {}
    for name, fn in (("A", ga), ("B", gb)):
        b = convert(fn, tf)
        p = out_path(out_dir / f"gaze_{name}_{tag}_f32.tflite")
        p.write_bytes(b)
        paths[name] = p
        print("wrote", p, len(b), "bytes")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(BUILD / "weights_control_s0.npz"))
    ap.add_argument("--out-dir", default=str(BUILD / "graphs"))
    ap.add_argument("--tag", default="control_s0")
    ap.add_argument("--split", default="", help="comma list of linear kinds to split into hi + lo FCs (see build_fns)")
    a = ap.parse_args()
    build(a.weights, out_path(a.out_dir + "/x").parent, a.tag, [k for k in a.split.split(",") if k])


if __name__ == "__main__":
    main()
