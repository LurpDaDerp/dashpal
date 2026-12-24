"""Which operation order numpy's float64 kernels use on this host for 3-element products (the C engine's
DMS_ENGINE_NP_ROUNDING=1 build reproduces it so the host parity test can require identical results).

For each operation, every candidate order (plain sums or fused multiply-adds, all permutations) is tried on random inputs and
the share of exact matches is printed; the C engine uses the order that matches every case. On the parity host (OpenBLAS
0.3.34, SkylakeX kernels): np.dot, np.linalg.norm, matrix @ matrix, M.T @ v and X @ Q.T use fused multiply-adds in the order
k = 0, 1, 2; a C-ordered matrix @ vector uses k = 1, 0, 2. Another machine or BLAS can differ: re-run this probe there.

  .venv/bin/python tools/numpy_rounding_probe.py
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np


def fma(a, b, c):
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def candidates():
    out = {}
    for a, b, c in itertools.permutations(range(3)):
        out[f"sum{a}{b}{c}"] = lambda x, y, a=a, b=b, c=c: (x[a] * y[a] + x[b] * y[b]) + x[c] * y[c]
        out[f"fma{a}{b}{c}"] = lambda x, y, a=a, b=b, c=c: fma(x[c], y[c], fma(x[b], y[b], x[a] * y[a]))
    return out


def best(pairs):
    cand = candidates()
    score = {k: sum(f(x, y) == r for x, y, r in pairs) for k, f in cand.items()}
    k = max(score, key=score.get)
    return k, score[k] / len(pairs)


def main():
    rng = np.random.default_rng(0)
    n = 1500
    X, Y = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    Q = rng.normal(size=(n, 3, 3))
    tests = {
        "np.dot(x, y)": [(X[i], Y[i], float(np.dot(X[i], Y[i]))) for i in range(n)],
        "Q @ v (C order)": [(Q[i][0], Y[i], float((Q[i] @ Y[i])[0])) for i in range(n)],
        "Q.T @ v": [(Q[i][:, 0], Y[i], float((Q[i].T @ Y[i])[0])) for i in range(n)],
        "A @ B": [(Q[i][0], Q[(i + 1) % n][:, 0], float((Q[i] @ Q[(i + 1) % n])[0, 0])) for i in range(n)],
        "X @ Q.T": [(X[i], Q[0][1], float((X @ Q[0].T)[i, 1])) for i in range(n)],
    }
    norm_ok = all(float(np.linalg.norm(x)) == math.sqrt(fma(x[2], x[2], fma(x[1], x[1], x[0] * x[0]))) for x in X)
    for name, pairs in tests.items():
        if pairs:
            k, share = best(pairs)
            print(f"{name:28s} best order {k}: {share:.4f} of cases exact")
    print(f"{'np.linalg.norm(x)':28s} sqrt(fma012): {'all cases exact' if norm_ok else 'NOT exact'}")


if __name__ == "__main__":
    main()
