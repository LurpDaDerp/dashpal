"""Landmark-student data, gates, trainer and exporter (tools/models/student): host, fast.

* Distillation never uses a sealed subject (gaze-deploy splits.json seal lists, every set including 100-Driver) nor a gate-set /
  section 2 validation subject (PROTOCOL 13.1); the row loader and assert_clean refuse both; a built cache is checked too.
* Gate quantities (gates.py) on constructed cases; the trainer's losses, Procrustes angle, fake quantisation and mount weights.
* The exporter writes trained weights into l2_candidates' float graph so that LiteRT equals the PyTorch student.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "models" / "student"))
sys.path.insert(0, str(ROOT))
import gates as GT  # noqa: E402
import sources as S  # noqa: E402

needs_splits = pytest.mark.skipif(not S.SPLITS.exists(), reason="gaze-deploy splits.json not on this machine")


# ----------------------------------------------------------------------------- exclusions
@needs_splits
@pytest.mark.parametrize("set_name", S.DISTILL_SETS)
def test_distill_subjects_exclude_sealed_and_gate(set_name):
    subs = set(S.distill_subjects(set_name))
    assert subs
    assert not subs & S.sealed(set_name)
    assert not subs & set(S.gate_subjects(set_name))
    assert not subs & set(S.validation_subjects(set_name))


@needs_splits
def test_seal_lists_are_the_pinned_splits():
    p = S.protocol()
    for s in ("lbw", "mpiifacegaze", "sjtugaze", "gaze4hri", "rgbdgaze", "columbia"):
        assert S.sealed(s) == set(p["sets"][s]["subjects"]["sealed"])
    assert len(S.sealed("100driver")) == 40 and not set(S.distill_subjects("100driver")) & S.sealed("100driver")


@needs_splits
def test_gate_set_is_section2_validation_of_five_sets():
    assert S.GATE_SETS == ("lbw", "mpiifacegaze", "sjtugaze", "gaze4hri", "rgbdgaze")
    assert S.gate_subjects("lbw") == ["10", "16", "24", "26"]
    assert S.gate_subjects("mpiifacegaze") == ["p10", "p13"]
    for s in S.GATE_SETS:
        assert not set(S.gate_subjects(s)) & S.sealed(s)


@needs_splits
def test_not_used_sets_refused():
    for s in S.NOT_USED:
        with pytest.raises(S.Refused):
            S.distill_subjects(s)


@needs_splits
@pytest.mark.parametrize("set_name,subject", [("lbw", "01"), ("mpiifacegaze", "p01"), ("gaze4hri", "subj_0045"),
                                              ("rgbdgaze", "p36"), ("100driver", "P001")])
def test_sealed_refused_everywhere(set_name, subject):
    assert subject in S.sealed(set_name)
    with pytest.raises(S.Refused):
        S.assert_clean([set_name], [subject])
    with pytest.raises(Exception):
        S.rows(set_name, [subject])


@needs_splits
@pytest.mark.parametrize("set_name", S.GATE_SETS)
def test_gate_subject_refused_in_distillation(set_name):
    with pytest.raises(S.Refused):
        S.assert_clean([set_name], [S.gate_subjects(set_name)[0]])


@needs_splits
def test_clean_table_passes():
    S.assert_clean(["lbw", "mpiifacegaze"], [S.distill_subjects("lbw")[0], S.distill_subjects("mpiifacegaze")[0]])


@needs_splits
def test_built_cache_is_clean():
    cache = ROOT / "build_models/student/cache"
    shards = [f for f in cache.glob("*/*.npz") if f.parent.name != "merged" and ".tmp." not in f.name]
    if not shards:
        pytest.skip("no distillation cache built here")
    for f in shards:
        z = np.load(f)
        S.assert_clean(z["set"], z["subject"])
    man = json.loads((cache / "manifest.json").read_text()) if (cache / "manifest.json").exists() else {"subjects": {}}
    for s, subs in man["subjects"].items():
        S.assert_clean([s] * len(subs), subs)


# ----------------------------------------------------------------------------- gate quantities
def _face(n=3, seed=0):
    rng = np.random.default_rng(seed)
    lm = rng.normal(0, 30, (n, 478, 2)) + 100
    for k, (c0, c1) in {"R": (33, 133), "L": (263, 362)}.items():
        x0 = 60 if k == "R" else 140
        lm[:, c0] = [x0, 100]
        lm[:, c1] = [x0 + 30, 100]
    lm[:, 468] = [75, 100]
    lm[:, 473] = [155, 100]
    lm[:, 159], lm[:, 145] = [75, 95], [75, 105]
    lm[:, 386], lm[:, 374] = [155, 94], [155, 106]
    return lm


def test_gate_quantities_constructed():
    t = _face()
    s = t.copy()
    assert np.allclose(GT.iris_share(t, t), 0)
    s[:, 468] += [3, 0]                         # 3 px on a 30 px eye
    assert np.allclose(GT.iris_share(s, t)[:, 0], 0.1)
    assert np.allclose(GT.lid_gap(t), [[10 / 30, 12 / 30]] * 3)
    s[:, 159] += [0, 1.5]
    assert np.allclose(GT.lid_gap_diff(s, t)[:, 0], 1.5 / 30)


def test_open_call_rule():
    ear = np.array([[0.30, 0.30], [0.30, 0.30], [0.30, 0.30], [0.14, 0.16]])
    c = GT.closed_calls(ear, np.zeros(4))
    assert c[3].tolist() == [True, False]       # 0.14 < 0.5 x 0.30, 0.16 is not
    assert GT.open_agreement(ear, ear, np.zeros(4)) == 1.0


def test_rotation_angle_and_verdict():
    a = np.radians(5.0)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert np.allclose(GT.rot_angle_deg(np.eye(3)[None], Rz[None]), 5.0)
    ref = {"G1_median": 0.02, "G1_p95": 0.06, "G2_median": 0.02, "G3_agree": 0.97, "G4_median": 0.8, "G4_p95": 2.0, "G6_drop": 0.01}
    ok = dict(ref, G1_median=0.024, G4_median=0.99)
    bad = dict(ref, G1_p95=0.08, G4_median=1.1, G3_agree=0.95)
    assert all(GT.verdict(ok, ref).values())
    v = GT.verdict(bad, ref)
    assert not v["G1"] and not v["G4"] and not v["G3"] and v["G2"]


# ----------------------------------------------------------------------------- trainer pieces
torch = pytest.importorskip("torch")
import train as TR  # noqa: E402


def test_losses_zero_on_teacher_and_rotation_proxy():
    t = torch.tensor(np.concatenate([_face(2), np.zeros((2, 478, 1))], -1), dtype=torch.float32)
    t[..., 2] = torch.randn(2, 478) * 5
    lg = torch.tensor([3.0, -1.0])
    L = TR.losses(t.clone(), lg.clone(), t, lg)
    for k in ("lm", "iris", "lid", "ear"):
        assert float(L[k]) < 1e-6, k
    a = np.radians(10.0)
    R = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=torch.float32)
    P = torch.randn(1, 16, 3)
    assert abs(float(TR.procrustes_angle(P, P @ R.T)) - a) < 1e-3


def test_fake_quant_grids():
    x = torch.linspace(-1, 1, 1001)
    q8 = TR.fake_quant(x, -1, 1, 8)
    assert len(torch.unique(q8)) <= 256
    q16 = TR.fake_quant(x, -1, 1, 16)
    assert float((q16 - x).abs().max()) <= 1.0 / 32767 + 1e-7
    w = torch.randn(4, 3, 3, 3)
    wq = TR.FakeQuant.weight("k", w, ("conv_w", "n", False))
    s = w.abs().amax(dim=(1, 2, 3), keepdim=True) / 127
    assert torch.allclose(wq / s, torch.round(wq / s), atol=1e-4)


def test_mount_weights_flatten_cells():
    ypr = np.array([[0, 0, 0]] * 90 + [[40, 0, 0]] * 10, np.float64)
    w = TR.mount_weights(ypr, cap=100)
    assert np.isclose(w[:90].sum(), w[90:].sum())


def test_monitor_split_by_subject():
    sets = np.array(["a"] * 20 + ["b"] * 10)
    subs = np.array([f"s{i // 2}" for i in range(20)] + [f"t{i}" for i in range(10)])
    m = TR.monitor_split(sets, subs)
    for s in np.unique(subs):
        assert len(set(m[subs == s].tolist())) == 1       # whole subjects only
    assert m[sets == "a"].any() and m[sets == "b"].any()


@pytest.fixture(scope="module")
def r192(tmp_path_factory):
    import graph
    work = tmp_path_factory.mktemp("stu")
    s, _, _ = graph.build_student("R192", work)
    return s, work


@pytest.mark.parametrize("prec", ["int8", "a16w8"])
def test_qat_hooks_run_and_detach(r192, prec):
    s, _ = r192
    x = torch.rand(2, 192, 192, 3)
    with torch.no_grad():
        y0 = s(x)["Identity"]
        fq = TR.attach_fake_quant(s, prec)
        y1 = s(x)["Identity"]
        TR.detach_fake_quant(s)
        y2 = s(x)["Identity"]
    assert fq.rng and torch.equal(y0, y2)
    assert 0 < float((y1 - y0).abs().mean()) < 20.0      # quantisation noise on noise input with first-batch ranges, not a broken graph (192-px units)
    assert all(b == 16 for t, b in fq.bits.items() if t in s.spec["outputs"])


def test_export_writes_trained_weights(r192, tmp_path):
    """Perturbed student weights -> export.write_weights into the raw graph -> LiteRT equals the PyTorch student."""
    import common as C
    import export as EX
    import graph
    s, work = r192
    with torch.no_grad():
        for p in s.p.values():
            p.mul_(1.01)
    probe = np.random.default_rng(5).random((1, 192, 192, 3), dtype=np.float32)
    npz = tmp_path / "w.npz"
    TR.save_weights(s, npz, probe)
    z = np.load(npz)
    w = {k[2:]: z[k] for k in z.files if k.startswith("w:")}
    raw, _ = graph.student_raw("R192", work)
    dst = tmp_path / "trained.tflite"
    assert EX.write_weights(raw, w, dst)["tensors_written"] == 210
    chk = EX.float_check(dst, dict(z))
    assert max(chk.values()) < 2e-3, chk
    it = C.interpreter(dst)
    assert [int(v) for v in it.get_input_details()[0]["shape"]] == [1, 192, 192, 3]


def test_grey_share_and_luma():
    """25 % of every batch becomes BT.601 luma in all three channels (U = V = 128 on the device); still three channels."""
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(64, 8, 8, 3)
    y = TR.photometric(x, gen)
    grey = ((y[..., 0] == y[..., 1]) & (y[..., 1] == y[..., 2])).flatten(1).all(1)
    assert y.shape == x.shape and int(grey.sum()) == 16
    g = TR.to_grey(x)
    assert torch.allclose(g[..., 0], x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114)
