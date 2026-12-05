"""Landmark students R192 / P192: the teacher -> student weight copy (tools/models/student/graph.py).

Proves, on host float:
  * every student conv (105 weights + 105 biases) and, for P192, every PReLU slope (69) copies from the teacher; nothing
    starts fresh; the teacher's Identity_2 head conv (and, for R192, the 69 PReLU slopes) are the only things dropped;
  * layer by layer, every copied conv gives the teacher conv's output on the same input (pre-activation, exact);
  * the PyTorch graph equals LiteRT on the exported float graphs (teacher at 256, R192 / P192 raw graphs at 192), so the
    copied student is l2_candidates' student and the torch graph is a faithful trainable copy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "models" / "student"))
import graph as G  # noqa: E402
import common as C  # noqa: E402


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("student_work")


@pytest.fixture(scope="module")
def built(work):
    return {n: G.build_student(n, work) for n in ("R192", "P192")}


def _litert(path, x):
    it = C.interpreter(path)
    d = it.get_input_details()[0]
    it.set_tensor(d["index"], x)
    it.invoke()
    return {o["name"]: it.get_tensor(o["index"]).reshape(1, -1) for o in it.get_output_details()}


@pytest.mark.parametrize("name,n_prelu,dropped_prelu", [("R192", 0, 69), ("P192", 69, 0)])
def test_copy_report(built, name, n_prelu, dropped_prelu):
    s = G.copy_summary(built[name][2])
    assert s["copied"] == {"conv_w": 105, "conv_b": 105, "prelu": n_prelu}
    assert s["fresh"] == {"conv_w": 0, "conv_b": 0, "prelu": 0}
    assert s["dropped"] == {"conv_w": 1, "conv_b": 1, "prelu": dropped_prelu}
    head = [r["name"] for r in built[name][2]["dropped"] if r["kind"] == "conv_w"]
    assert head == ["model_5/conv2d_152/Conv2D_dequantize"]        # the Identity_2 head nobody reads


def test_random_init_differs_before_copy(work):
    raw, _ = G.student_raw("R192", work)
    fresh = G.GraphNet(G.graph_spec(raw), init="random", seed=0)
    graph = G.GraphNet(G.graph_spec(raw), init="graph")
    k = next(iter(fresh.kind))
    assert not torch.equal(fresh.p[k], graph.p[k])


def _pre_activation(net, op, x):
    o = dict(op, opt=dict(op["opt"], fused=0))
    return net.run_op(o, {op["inputs"][0]: x})


@pytest.mark.parametrize("name", ["R192", "P192"])
def test_layerwise_copied_convs_match(built, name):
    """Each copied conv, fed the student's own activation at 192 px, gives exactly the teacher conv's output."""
    student, teacher, rep = built[name]
    x = torch.tensor(np.random.default_rng(3).random((1, 192, 192, 3), dtype=np.float32))
    with torch.no_grad():
        T = student(x, return_all=True)
        t_ops = {o["inputs"][1]: o for o in teacher.ops if o["type"] in ("CONV_2D", "DEPTHWISE_CONV_2D")}
        n = 0
        for op in student.ops:
            if op["type"] not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                continue
            xin = T[op["inputs"][0]]
            ys = _pre_activation(student, op, xin)
            yt = _pre_activation(teacher, t_ops[op["inputs"][1]], xin)
            wk = G.pkey(op["inputs"][1])
            assert torch.equal(student.p[wk], teacher.p[wk])                      # the copy itself is exact
            # outputs: equal up to the CPU conv kernel's float summation order (oneDNN may pick another blocking per call)
            assert torch.allclose(ys, yt, rtol=1e-5, atol=2e-5), op["outputs"][0]
            n += 1
    assert n == 105


def test_teacher_graph_matches_litert(work):
    t = G.GraphNet(G.graph_spec(G.teacher_f32(work)), init="graph")
    x = np.random.default_rng(1).random((1, 256, 256, 3), dtype=np.float32)
    ref = _litert(G.teacher_f32(work), x)
    with torch.no_grad():
        y = t(torch.tensor(x))
    for k in ref:
        assert np.abs(ref[k] - y[k].numpy()).max() < 2e-3, k      # host float, float accumulation order only


@pytest.mark.parametrize("name", ["R192", "P192"])
def test_copied_student_matches_exported_graph(built, work, name):
    """The copied student (fresh init + copy) equals the float graph l2_candidates exports for this candidate."""
    raw, _ = G.student_raw(name, work)
    x = np.random.default_rng(2).random((1, 192, 192, 3), dtype=np.float32)
    ref = _litert(raw, x)
    with torch.no_grad():
        y = built[name][0](torch.tensor(x))
    assert set(ref) == {"Identity", "Identity_1"}
    for k in ref:
        assert np.abs(ref[k] - y[k].numpy()).max() < 2e-3, k


def test_block_feature_matching(built):
    """34 residual block outputs; the lean teacher capture equals the full forward; the teacher matches itself (loss 0); the
    copied R192 student gets a finite, differentiable per-block loss against the 256 px teacher resized to its maps."""
    import torch
    import train as TR
    s, t, _ = built["R192"]
    pts = TR.block_points(t)
    assert len(pts) == 34
    x = torch.rand(2, 192, 192, 3)
    x256 = TR.fit(x, 256)
    assert tuple(x256.shape) == (2, 256, 256, 3)
    with torch.no_grad():
        full = t(x256, return_all=True)
        lean = TR.lean_capture(t, x256, pts, {n: tuple(full[n].shape[-2:]) for n in pts})
    assert all(torch.equal(full[n], lean[n]) for n in pts)
    assert float(TR.feat_losses(lean, full, pts).abs().max()) == 0.0
    Ts = s(x, return_all=True)
    with torch.no_grad():
        Tt = TR.lean_capture(t, x256, pts, {n: tuple(Ts[n].shape[-2:]) for n in pts})
    fb = TR.feat_losses(Ts, Tt, pts)
    assert fb.shape == (34,) and torch.isfinite(fb).all()
    fb.mean().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in s.parameters())
    y = TR.graph_outputs(s, Ts)
    with torch.no_grad():
        y2 = s(x)
    assert all(torch.allclose(y[k].detach(), y2[k], atol=1e-6) for k in y)
