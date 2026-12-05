"""Track T9: QAT of the FaceLandmarker v2 mesh to int8 activations (tools/models/qat/).

Checks the generic PyTorch twin against TFLite float, the writer's weight-scale override, the TFLite semantics of the
exported int8 file (tied MAX/MIN parameters, int8 activations, per-channel int8 weights, 16x8 heads, int16 outputs), and
that models_manifest.json lists both landmark variants with gate results that match the files.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MDIR = ROOT / "firmware" / "we2" / "models"
MAN = MDIR / "models_manifest.json"
QB = ROOT / "build_models" / "qat"
SPEC = QB / "spec"
sys.path.insert(0, str(ROOT / "tools" / "models"))
sys.path.insert(0, str(ROOT / "tools" / "models" / "qat"))


def _man():
    return json.loads(MAN.read_text())


def _variants():
    m = _man()
    if "landmark_variants" not in m:
        pytest.skip("landmark variants not in the manifest")
    return {v["key"]: v for v in m["landmark_variants"]}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _crops(n=4):
    p = QB / "data" / "val.npz"
    if not p.is_file():
        pytest.skip("validation crops missing")
    return np.load(p)["mesh_u8"][:n]


# ----------------------------------------------------------------------------- twin
def test_spec_covers_only_supported_ops_and_tied_groups():
    if not Path(str(SPEC) + ".json").is_file():
        pytest.skip("spec not built")
    s = json.loads(Path(str(SPEC) + ".json").read_text())
    assert {o["type"] for o in s["ops"]} <= {"CONV_2D", "DEPTHWISE_CONV_2D", "MAXIMUM", "MINIMUM", "ADD", "MAX_POOL_2D", "PAD", "RESHAPE", "LOGISTIC"}
    assert len(s["ops"]) == 355 and len(s["weights"]) == 208
    grp = {k: t["group"] for k, t in enumerate(s["tensors"])}
    for o in s["ops"]:
        if o["type"] in ("MAXIMUM", "MINIMUM", "PAD", "MAX_POOL_2D", "RESHAPE"):
            assert len({grp[t] for t in o["dyn"]} | {grp[o["outputs"][0]]}) == 1, o["i"]
    heads = set(s["head_ops"])
    assert len(heads) == 3
    for o in s["ops"]:
        bits = s["tensors"][o["outputs"][0]]["bits"]
        assert bits == (16 if o["i"] in heads or o["type"] in ("LOGISTIC", "RESHAPE") else 8), o["i"]


def _twin_float_diff(n=4):
    torch = pytest.importorskip("torch")
    import common as C
    import twin as TW
    if not Path(str(SPEC) + ".npz").is_file():
        pytest.skip("spec not built")
    X = _crops(n)
    ref = C.run_mesh(ROOT / "build_models_probe" / "t1" / "lm_f32_dwmax_minmax_cle50c.tflite", X)
    m = TW.Twin(SPEC, fake_quant=False).eval()
    with torch.no_grad():
        outs = [TW.output_split(m(torch.tensor(X[i:i + 16]).float() / 255.0)) for i in range(0, len(X), 16)]
    lm, pr = torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])
    return np.abs(lm.double().numpy() - ref["lm"]).max(), np.abs(pr.double().numpy() - ref["presence"]).max()


def test_float_twin_equals_tflite_float_normalised_units():
    """NORMALISED-UNIT CHECK, not the brief's raw-pixel bound. Float twin (CPU, float32) against TFLite float of the same
    graph: presence logit within 1e-4, and landmarks within 1e-4 of the 256-px crop (pixels / 256). The brief's 1e-4 bound
    on the raw pixel landmarks FAILS (measured 3.5e-4 px on 96 crops, check_twin.json); that failure is asserted separately
    in test_float_twin_raw_pixel_bound_1e4_fails as an expected failure. Do not read a pass here as a pass of that bound."""
    dl, dp = _twin_float_diff()
    assert dp <= 1e-4, dp
    assert dl / 256.0 <= 1e-4, dl


@pytest.mark.xfail(strict=True, reason="the brief's 1e-4 bound in raw pixels fails: float32 twin vs TFLite float differ by "
                                       "about 3.5e-4 px (check_twin.json, 96 crops); reported in T9.md section 4, not redefined")
def test_float_twin_raw_pixel_bound_1e4_fails():
    """The brief's bound as written: landmarks within 1e-4 px. Expected to fail (strict: an unexpected pass is an error, so
    the report must then be updated). It uses all 96 validation crops, as check_twin.py does: on a few crops the largest
    difference can happen to stay under 1e-4 px (it did on the first 4)."""
    dl, _ = _twin_float_diff(96)
    assert dl <= 1e-4, dl


INT16_LSB_TOL = 8.0     # int16 head outputs: measured max 6 LSB (PTQ) and 8 LSB (qat8), one int16 LSB is 1/256 of an int8 step


@pytest.mark.parametrize("variant", ["ptq", "qat8"])
def test_fake_quant_twin_matches_tflite_per_op(variant):
    """Teacher-forced: each op of the fake-quant twin fed TFLite's own int8 inputs gives TFLite's int8 output within 1 LSB for
    int8 outputs (TFLite's fixed-point requantisation rounds ties differently on a few elements) and within INT16_LSB_TOL LSB
    for the int16 head outputs (int64 bias and int16 requantisation rounding). 'ptq': the PTQ starting model with the twin's
    PTQ initialisation. 'qat8': the delivered qat8 file with run A's trained parameters (runs/qat8_a/best.pt) loaded into the
    twin; every activation scale of the file must also equal the twin's trained scale (the writer kept the trained ranges)."""
    torch = pytest.importorskip("torch")
    import common as C
    import twin as TW
    if variant == "ptq":
        model, state = QB / "ptq_int8.tflite", None
    else:
        model, state = MDIR / "face_landmarks_v2_dp_qat8.tflite", QB / "runs" / "qat8_a" / "best.pt"
    if not model.is_file() or (state is not None and not state.is_file()):
        pytest.skip(f"{variant} model or state missing")
    X = _crops(1)
    it = C.interpreter(model, preserve=True)
    di = it.get_input_details()[0]
    it.set_tensor(di["index"], C.quantize_input(X.astype(np.float32) / 255.0, di))
    it.invoke()
    tf = {}
    for d in it.get_tensor_details():
        try:
            v = it.get_tensor(d["index"])
        except ValueError:
            continue
        if v.dtype in (np.int8, np.int16) and v.ndim == 4:
            s, z = d["quantization"]
            tf[d["name"]] = ((v.astype(np.float64) - z) * s, s, INT16_LSB_TOL if v.dtype == np.int16 else 1.0)
    m = TW.Twin(SPEC, fake_quant=True).eval()
    if state is not None:
        missing, unexpected = m.load_state_dict(torch.load(state, map_location="cpu"), strict=False)
        assert not unexpected and all(k.startswith("wscale_log.") for k in missing), (missing, unexpected)
        with torch.no_grad():
            mism = [t["name"] for t in m.tensors if t["name"] in tf and t["group"] >= 0 and not m.g_fixed[t["group"]]
                    and abs(float(m.group_qparams(t["group"])[0]) - tf[t["name"]][1]) > 1e-6 * tf[t["name"]][1]]
        assert mism == [], mism[:5]
    x0 = torch.tensor(X).float() / 255.0
    n = 0
    with torch.no_grad():
        for o in m.ops:
            names = [m.tensors[t]["name"] for t in o["dyn"]]
            out = m.tensors[o["outputs"][0]]["name"]
            if out not in tf or not all(t == m.in_idx or m.tensors[t]["name"] in tf for t in o["dyn"]):
                continue
            T = {t: (x0.permute(0, 3, 1, 2) if t == m.in_idx else torch.tensor(tf[nm][0]).float().permute(0, 3, 1, 2)) for t, nm in zip(o["dyn"], names)}
            y = m.run_op(o, T, x0).permute(0, 2, 3, 1).numpy()
            a, s, tol = tf[out]
            assert np.abs(a - y).max() / s <= tol + 1e-3, (o["i"], o["type"], float(np.abs(a - y).max() / s))
            n += 1
    assert n > 300


# ----------------------------------------------------------------------------- writer
def test_writer_weight_scale_override():
    import common as C
    import quant as Q
    import pickle
    from spec import FLOAT, STATS
    if not STATS.is_file():
        pytest.skip("T1 statistics missing")
    st, _ = pickle.loads(STATS.read_bytes())
    m = C.load(FLOAT)
    g = m.subgraphs[0]
    w = g.tensors[g.operators[0].inputs[1]]
    W = C.arr(m, w).astype(np.float64)
    ws = 2 * np.abs(W).max(axis=(1, 2, 3)) / 127.0
    out = QB / "scratch" / "test_wscale.tflite"
    out.parent.mkdir(parents=True, exist_ok=True)
    Q.quantize(FLOAT, out, st, mode="minmax", int16_ops=set(), head_ops=Q.head_ops_of(FLOAT), weight_scales={C.tname(w): ws})
    q = C.load(out)
    qw = next(t for t in q.subgraphs[0].tensors if C.tname(t) == C.tname(w))
    assert np.allclose(np.asarray(qw.quantization.scale), ws, rtol=1e-6)
    assert np.abs(C.arr(q, qw)).max() <= 64


# ----------------------------------------------------------------------------- exported file and manifest
def test_manifest_lists_both_landmark_variants():
    v = _variants()
    assert set(v) == {"landmarks_a16w8", "landmarks_qat8"}
    man = _man()
    assert [m["key"] for m in man["models"]] == ["detector", "landmarks"]      # the firmware's entries are unchanged
    lm = next(m for m in man["models"] if m["key"] == "landmarks")
    assert v["landmarks_a16w8"]["file"] == lm["file"] and v["landmarks_a16w8"]["arena_estimate_bytes"] == lm["arena_estimate_bytes"]
    for x in v.values():
        assert (MDIR / x["file"]).is_file() and _sha(MDIR / x["file"]) == x["sha256"]
        assert _sha(MDIR / x["pre_vela_file"]) == x["pre_vela_sha256"]
        assert x["cpu_ops"] == 0 and x["vela_time_ms"] > 0 and x["arena_estimate_bytes"] > 0
        hg = x["heldout_gates"]
        for k in ("all", "day_all", "d100_night"):
            assert hg[k]["gate_eye_iris_le_0.8px"] == (hg[k]["eye_iris_mean_px"] <= 0.8)
            assert hg[k]["gate_iris_rel_p95_le_2.7pct"] == (hg[k]["iris_rel_eye_p95_pct"] <= 2.7)
    q = v["landmarks_qat8"]
    assert q["status"].startswith("passes") == q["heldout_gates"]["passes_gates_1_2_day_and_night"]
    assert "landmark_recommendation" in man


def test_qat8_vela_file_is_npu_only_and_csv_matches():
    import csv
    import common as C
    q = _variants()["landmarks_qat8"]
    fb = C.load(MDIR / q["file"])
    ops = [C.opname(fb, op) for g in fb.subgraphs for op in g.operators]
    assert ops == ["CUSTOM:ethos-u"], ops
    row = list(csv.DictReader(open(MDIR / q["summary_csv"])))[0]
    assert abs(float(row["inference_time"]) * 1000 - q["vela_time_ms"]) < 0.01
    assert abs(float(row["sram_memory_used"]) - q["sram_kib"]) < 0.01


def test_qat8_tflite_semantics():
    """int8 activations except the 16x8 heads, per-channel symmetric int8 weights, tied MAX/MIN parameters (Vela needs
    them), int8 input at 1/255 / -128, int16 outputs with the landmark output at +-512 px."""
    import common as C
    q = _variants()["landmarks_qat8"]
    m = C.load(MDIR / q["pre_vela_file"])
    g = m.subgraphs[0]
    T = g.tensors
    qp = lambda t: (float(T[t].quantization.scale[0]), int(T[t].quantization.zeroPoint[0]))
    i16 = 0
    for op in g.operators:
        n = C.opname(m, op)
        if n in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w = T[op.inputs[1]]
            assert w.type == C.T.INT8 and all(z == 0 for z in w.quantization.zeroPoint)
            assert len(w.quantization.scale) == (int(w.shape[0]) if n == "CONV_2D" else int(w.shape[3]))
            assert np.abs(C.arr(m, w)).max() <= 127
        if n in ("MAXIMUM", "MINIMUM"):
            ps = {qp(t) for t in list(op.inputs) + list(op.outputs)}
            assert len(ps) == 1, ps
        for t in op.outputs:
            if T[t].type == C.T.INT16:
                i16 += 1
            else:
                assert T[t].type == C.T.INT8
    assert i16 <= 8                                   # heads, LOGISTIC, RESHAPE and the head-input QUANTIZE only
    assert qp(g.inputs[0]) == (pytest.approx(1 / 255, rel=1e-6), -128) and T[g.inputs[0]].type == C.T.INT8
    lm = next(t for t in g.outputs if C.tname(T[t]) == "Identity")
    assert T[lm].type == C.T.INT16 and abs(qp(lm)[0] * 32767 - 512) < 1e-3


def test_qat8_heldout_regression():
    """Re-score the qat8 file on 32 held-out 100-Driver crops (16 day, 16 night, persons P071-P100) and compare with
    the manifest's full held-out numbers (loose: a 32-crop subset)."""
    import common as C
    q = _variants()["landmarks_qat8"]
    crops = ROOT / "build_models_probe" / "t1" / "data" / "crops_heldout.npz"
    if not crops.is_file():
        pytest.skip("crops missing")
    z = np.load(crops)
    pick = np.r_[np.flatnonzero((z["src"] == "d100") & (z["tod"] == "day"))[:16], np.flatnonzero(z["tod"] == "night")[:16]]
    X = z["mesh_u8"][pick]
    ref = C.run_mesh(ROOT / "models" / "face_landmarks_detector.tflite", X)["lm"]
    f = C.fidelity(C.run_mesh(MDIR / q["pre_vela_file"], X)["lm"], ref)
    full = q["heldout_gates"]["all"]["eye_iris_mean_px"]
    assert 0.5 * full <= f["eye_iris_mean_px"] <= 2.0 * full, (f["eye_iris_mean_px"], full)


# ----------------------------------------------------------------------------- review fixes
def test_manifest_presence_and_detector_gate_fields():
    """Both landmark variants carry the largest presence-logit change against float; every detector row of the int8
    comparison carries the ARCHITECTURE section 5 detector gate, consistent with its numbers (all three fail it)."""
    v = _variants()
    for x in v.values():
        hg = x["heldout_gates"]
        assert hg["presence_logit_abs_diff_max"] > 0 and isinstance(hg["presence_decision_flips"], int)
    det = _man()["detector_int8_comparison"]
    assert set(det) == {"int16_shipped", "int8_h16_clean", "int8_old_repo_float_heads"}
    for k, d in det.items():
        assert d["gate_same_faces_kept_552"] == (d["same_detections_of_552"] == 552), k
        assert d["gate_same_faces_unfiltered_400"] == (d["unfiltered_d100_face_count_differs"] == 0), k
        assert d["gate_roi_change_lt_2pct_every_frame"] == (d["roi_change_pct_face_max"] < 2.0), k
        assert d["passes_detector_gate"] == (d["gate_same_faces_kept_552"] and d["gate_same_faces_unfiltered_400"]
                                             and d["gate_roi_change_lt_2pct_every_frame"]), k
    assert det["int16_shipped"]["passes_detector_gate"] is False          # T1 open issue 3: the kept detector fails too


def test_build_final_marks_stale_a16w8_variant():
    """T1's manifest rebuild keeps T9's sections, but a variant whose file no longer matches the rebuilt models[] entry
    loses its gate results, time and arena and is marked stale."""
    import build_final as B
    prev = {"landmark_variants": [{"key": "landmarks_a16w8", "file": "x_vela.tflite", "sha256": "old", "pre_vela_file": "x.tflite",
                                   "pre_vela_sha256": "oldp", "heldout_gates": {"passes_gates_1_2_day_and_night": True},
                                   "vela_time_ms": 93.0, "arena_estimate_bytes": 1},
                                  {"key": "landmarks_qat8", "sha256": "q", "status": "failed candidate", "heldout_gates": {"x": 1}}],
            "detector_int8_comparison": {"int16_shipped": {"sha256": "detold", "roi_change_pct_face_max": 17.5}},
            "landmark_recommendation": "keep"}
    same = {"models": [{"key": "detector", "sha256": "dv", "pre_vela_sha256": "detold"},
                       {"key": "landmarks", "sha256": "old", "pre_vela_sha256": "oldp"}]}
    assert B.carry_t9_sections(prev, same) == []
    assert same["landmark_variants"][0]["heldout_gates"] == {"passes_gates_1_2_day_and_night": True}
    assert "landmark_recommendation_stale" not in same
    new = {"models": [{"key": "detector", "sha256": "dv2", "pre_vela_sha256": "detnew"},
                      {"key": "landmarks", "sha256": "new", "pre_vela_sha256": "newp"}]}
    assert B.carry_t9_sections(prev, new) == ["landmarks_a16w8", "detector_int8_comparison.int16_shipped"]
    a = new["landmark_variants"][0]
    assert a["stale"] is True and a["heldout_gates"] is None and a["vela_time_ms"] is None and a["status"].startswith("stale")
    assert new["landmark_variants"][1]["heldout_gates"] == {"x": 1}         # qat8 is not rebuilt by build_final
    assert new["detector_int8_comparison"]["int16_shipped"]["stale"] is True and "landmark_recommendation_stale" in new
    assert prev["landmark_variants"][0]["heldout_gates"] is not None       # the previous manifest dict is not modified


def _gen(monkeypatch, variant, allow=None):
    import importlib.util
    monkeypatch.setenv("DPV_LMK_VARIANT", variant)
    if allow is None:
        monkeypatch.delenv("DPV_ALLOW_FAILED_LMK", raising=False)
    else:
        monkeypatch.setenv("DPV_ALLOW_FAILED_LMK", allow)
    spec = importlib.util.spec_from_file_location("gen_models_info_t9", ROOT / "tools" / "we2" / "gen_models_info.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def test_gen_models_info_refuses_gate_failing_landmark_model(monkeypatch):
    """A qat8 build (T9's failed candidate) is refused unless DPV_ALLOW_FAILED_LMK=1; then dpv_build_cfg.h says
    DPV_LMK_FAILS_GATES 1. The shipped a16w8 build is unaffected."""
    q = _variants()["landmarks_qat8"]
    assert q["heldout_gates"]["passes_gates_1_2_day_and_night"] is False
    g = _gen(monkeypatch, "qat8")
    with pytest.raises(SystemExit) as e:
        g.collect()
    assert "failing its gates" in str(e.value)
    g = _gen(monkeypatch, "qat8", "1")
    info = g.collect()
    assert info["landmarks"]["fails_gates"] is True and info["landmarks"]["file"].endswith("face_landmarks_v2_dp_qat8_vela.tflite")
    assert "#define DPV_LMK_FAILS_GATES 1" in g.build_cfg(info)
    g = _gen(monkeypatch, "a16w8")
    info = g.collect()
    assert info["landmarks"]["fails_gates"] is False and "#define DPV_LMK_FAILS_GATES 0" in g.build_cfg(info)


def test_train_qat_requires_a_passing_probe(tmp_path):
    """train_qat.py refuses a training run without a probe of the same settings within the 8 GB budget; the probes of runs A
    and B (device footprint = reserved + CUDA context) are on disk and within it."""
    pytest.importorskip("torch")
    import train_qat as T
    args = {"tag": "x", "steps": 10, "bs": 32, "lr_w": 2e-3, "probe": False, "gpu_budget_gb": 8.0}
    pf = tmp_path / "probe.json"
    assert "no probe" in T.check_probe(pf, args, 8.0)
    pf.write_text(json.dumps({"key": T.probe_key(args | {"bs": 64}), "footprint_gb": 5.0, "device_delta_gb_sampled": 5.0}))
    assert "other settings" in T.check_probe(pf, args, 8.0)
    pf.write_text(json.dumps({"key": T.probe_key(args | {"steps": 99, "tag": "y"}), "footprint_gb": 9.7, "device_delta_gb_sampled": 5.0}))
    assert "over the 8.0 GB budget" in T.check_probe(pf, args, 8.0)
    pf.write_text(json.dumps({"key": T.probe_key(args), "footprint_gb": 6.0, "device_delta_gb_sampled": 5.9}))
    assert T.check_probe(pf, args, 8.0) is None
    for tag in ("qat8_a", "qat8_b"):
        p = QB / "runs" / f"{tag}_probe" / "probe.json"
        if not p.is_file():
            pytest.skip("probe files missing")
        pr = json.loads(p.read_text())
        assert pr["ok"] and pr["footprint_gb"] <= 8.0 and pr["footprint_gb"] >= pr["max_reserved_gb"] + 0.5 - 1e-6, tag
