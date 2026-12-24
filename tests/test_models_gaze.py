"""Gaze model for the WE2 (track T2): manifest against the files, float rewrite against gaze-deploy's ONNX, quantised gate numbers
recomputed from the saved predictions, golden vectors reproduced by the shipped graphs and by the C-side reference.

Run: /home/lurpd/dev/dashpal/.venv/bin/python -m pytest tests/test_models_gaze.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GZ = ROOT / "tools" / "models" / "gaze"
RES = GZ / "results"
FW = ROOT / "firmware" / "we2" / "models"
MAN = FW / "gaze_manifest.json"
GD_ONNX = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/runs/onnx/control_s0.onnx")
sys.path.insert(0, str(GZ))   # the tool folder (dashpal), for cside.py / pipeline.py / gdref

ort = pytest.importorskip("onnxruntime")
litert = pytest.importorskip("ai_edge_litert.interpreter")

import cside  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def man():
    return json.loads(MAN.read_text())


def interp(path):
    it = litert.Interpreter(model_path=str(path), experimental_op_resolver_type=litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    return it


def ang(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))


# ----------------------------------------------------------------------------- manifest vs files

def test_manifest_files_and_hashes(man):
    for g in ("A", "B"):
        e = man["graphs"][g]
        for k in ("file", "vela_file"):
            p = FW / e[k]
            assert p.exists(), p
            assert sha(p) == e["sha256" if k == "file" else "vela_sha256"], p
            assert len(e[k]) <= 31   # firmware file-name rule
    assert sha(FW / man["golden"]["file"]) == man["golden"]["sha256"]


def test_manifest_io_matches_tflite(man):
    for g in ("A", "B"):
        it = interp(FW / man["graphs"][g]["file"])
        for want, dets in ((man["graphs"][g]["inputs"], it.get_input_details()), (man["graphs"][g]["outputs"], it.get_output_details())):
            got = {d["name"]: d for d in dets}
            assert len(got) == len(want)
            for w in want:
                d = got[w["name"]]
                assert list(d["shape"]) == w["shape"] and np.dtype(d["dtype"]).name == w["dtype"]
                assert d["quantization"][0] == pytest.approx(w["scale"], rel=1e-7) and d["quantization"][1] == w["zero_point"]
    shapes = {tuple(i["shape"]) for i in man["graphs"]["B"]["inputs"]}
    assert shapes == {(62, 4), (1, 9)} and man["graphs"]["A"]["inputs"][0]["shape"] == [40, 2]


def test_manifest_cside_spec(man):
    from gdref.landmarks import MODEL_LANDMARKS
    c = man["cside"]
    assert c["token_landmarks"] == MODEL_LANDMARKS and len(MODEL_LANDMARKS) == 98
    assert c["gather"]["head_tokens"] == list(range(62, 98)) + [0, 8, 31, 39]
    assert c["gather"]["eye_tokens"] == list(range(62))
    assert "virtual upright camera" in c["landmarks"] and "unmirrored" in c["landmarks"]
    assert len(c["validity"]) == 5 and f"<= {cside.FEATURE_LIMIT}" in c["validity"][1]


def test_input_range_matches_feature_limit(man):
    """Rule b's limit is the int16 input range of both graphs: in-range features never clip, and the range is not wasted."""
    for g, shape in (("A", [40, 2]), ("B", [62, 4])):
        d = [i for i in man["graphs"][g]["inputs"] if i["shape"] == shape][0]
        top = (32767 - d["zero_point"]) * d["scale"]
        assert d["zero_point"] == 0 and top == pytest.approx(cside.FEATURE_LIMIT, rel=1e-6)
        assert cside.quantize(np.float32(cside.FEATURE_LIMIT), d["scale"], 0, np.int16) == 32767


def test_vela_results_recorded(man):
    v = man["vela"]["results"]
    for g in ("A", "B"):
        r = v[f"{g}_flash"]
        assert r["time_ms"] > 0 and r["sram_kib"] > 0 and r["flash_kib"] > 0
        # only the int16 attention BATCH_MATMULs stay on the Cortex-M55
        assert r["n_cpu_ops"] == 4 and all("MatMul" in op for op in r["cpu_ops"])
        m = man["memory"][g]
        assert m["sram_mode_total_kib"] == pytest.approx(v[f"{g}_sram"]["sram_kib"] + v[f"{g}_flash"]["flash_kib"], abs=0.01)
        assert m["cpu_transposed_v_persistent_bytes"] == {"A": 20992, "B": 32768}[g]


# ----------------------------------------------------------------------------- float rewrite equals the ONNX

def _float_graphs():
    a, b = RES / "graphs" / "gaze_A_control_s0_f32.tflite", RES / "graphs" / "gaze_B_control_s0_f32.tflite"
    if not a.exists():
        pytest.skip("float graphs not saved")
    return a, b


@pytest.mark.skipif(not GD_ONNX.exists(), reason="gaze-deploy ONNX not present")
def test_float_rewrite_equals_onnx_on_golden_and_perturbed():
    import pipeline
    a, b = _float_graphs()
    gold = json.loads((FW / "gaze_golden.json").read_text())
    base = np.array([f["features"] for f in gold["frames"] if f["valid"]["gaze_valid"]], np.float32)
    rng = np.random.default_rng(0)
    x = np.concatenate([base] + [base + rng.normal(0, 0.03, base.shape).astype(np.float32) for _ in range(8)])
    s = ort.InferenceSession(str(GD_ONNX), providers=["CPUExecutionProvider"])
    go = s.run(None, {s.get_inputs()[0].name: x})[0].astype(np.float64)
    gt = pipeline.Pipeline(a, b).run(x)["g"].astype(np.float64)
    assert np.abs(gt - go).max() <= 1e-5


def test_float_rewrite_saved_2000_rows():
    z = np.load(RES / "preds" / "diff2000_float.npz")
    d = np.abs(z["g"].astype(np.float64) - z["g_onnx"].astype(np.float64)).max()
    rec = json.loads((RES / "float_check.json").read_text())
    assert d <= 1e-5 and rec["passed"] and d == pytest.approx(rec["max_abs_g_vs_onnx"], abs=1e-7)


# ----------------------------------------------------------------------------- quantised gates from saved predictions

def test_gate1_diff_reproduced(man):
    tag = man["gates"]["diff_2000"]
    t = man["gates"]["tags"]["tag"]
    zf = np.load(RES / "preds" / "diff2000_float.npz")["g_onnx"].astype(np.float64)
    zq = np.load(RES / "preds" / f"diff2000_{t}.npz")["g"].astype(np.float64)
    a = ang(zq, zf)
    assert np.median(a) == pytest.approx(tag["median"], abs=1e-6)
    assert np.percentile(a, 99) == pytest.approx(tag["p99"], abs=1e-6)
    assert tag["gate"]["passed"] == bool(np.median(a) <= tag["gate"]["median"] and np.percentile(a, 99) <= tag["gate"]["p99"])
    assert tag["gate"]["median"] == pytest.approx(0.464206214261506) and tag["gate"]["p99"] == pytest.approx(1.8912465079166818)


def test_gate1_predictions_come_from_shipped_graphs(man):
    """The saved gate-1 predictions name the hashes of the graphs that made them; those are the shipped files. When the extracted
    rows are present, the shipped graphs are run on 50 of the rows and must reproduce the saved predictions."""
    t = man["gates"]["tags"]["tag"]
    z = np.load(RES / "preds" / f"diff2000_{t}.npz")
    assert str(z["graph_a_sha256"]) == man["graphs"]["A"]["sha256"] and str(z["graph_b_sha256"]) == man["graphs"]["B"]["sha256"]
    rows = ROOT / "build_models" / "gaze" / "rows" / "diff2000.npz"
    if not rows.exists():
        pytest.skip("extracted rows not present (run gz_extract.py diff)")
    import pipeline
    idx = np.random.default_rng(5).choice(2000, 50, replace=False)
    x = np.load(rows)["features"][idx]
    p = pipeline.Pipeline(FW / man["graphs"]["A"]["file"], FW / man["graphs"]["B"]["file"]).run(x)
    import importlib.metadata
    if importlib.metadata.version("ai-edge-litert") == GATE_LITERT:      # the release that made every gate number: bit for bit
        assert np.array_equal(p["a6"], z["a6"][idx]) and np.array_equal(p["e3"], z["e3"][idx]) and np.array_equal(p["g"], z["g"][idx])
    else:                                                                 # other releases: integer kernels differ (T2.md open issues)
        assert ang(p["g"].astype(np.float64), z["g"][idx].astype(np.float64)).max() < 0.15


def test_gate2_scorecard_reproduced(man):
    g = man["gates"]["scorecard"]
    t = man["gates"]["tags"]["tag"]
    cf = json.loads((RES / "card_float.json").read_text())
    cq = json.loads((RES / f"card_{t}.json").read_text())
    # calibration rows (600 each of MPIIFaceGaze, Gaze4HRI, RGBDGaze open rows) are left out of both cards
    for c in (cf, cq):
        assert not c["all_rows"] and sum(c["excluded_calibration_rows"].values()) == 1800
    import gz_scorecard
    rows = gz_scorecard.compare_cells(cq, cf)
    assert not any(r["lost"] for r in rows) and g["lost_cells"] == []
    d = [r["mdd"]["diff"] for r in rows]
    assert len(d) == g["n_cells"] == 43
    assert max(d) == pytest.approx(g["max_mdd_increase"], abs=1e-9)
    assert g["passed_all_cells"] == (max(d) < 1.0) and g["passed_all_cells"]


def test_compare_cells_fails_on_lost_mdd():
    import gz_scorecard
    cell = lambda i, mdd: dict(id=i, status="ok", reported_only=False, mdd=mdd, g=1.0, sigma=1.0)  # noqa: E731
    cf = dict(cells=[cell("a", 10.0), cell("b", 20.0), cell("c", 30.0)])
    cq = dict(cells=[cell("a", 10.2), cell("b", None)])          # b lost its MDD, c is missing
    rows = gz_scorecard.compare_cells(cq, cf)
    gate = gz_scorecard.gate(rows)
    assert gate["lost_cells"] == ["b", "c"] and not gate["passed_all_cells"] and not gate["passed_not_reported_only"]
    assert set(gate["failing_cells"]) == {"b", "c"}
    gate = gz_scorecard.gate(gz_scorecard.compare_cells(dict(cells=[cell("a", 10.2), cell("b", 20.5), cell("c", 30.9)]), cf))
    assert gate["passed_all_cells"] and gate["lost_cells"] == []


def test_gate2_from_saved_predictions_if_rows_present(man):
    """Recomputes the candidate's scorecard from its saved predictions (needs the extracted rows in build_models/)."""
    rows = ROOT / "build_models" / "gaze" / "rows"
    if not list(rows.glob("score_mobilepog__g2rec.npz")):
        pytest.skip("extracted rows not present (run gz_extract.py score)")
    from gdref import devscore as DEV
    from gdref import records as R
    tag = man["gates"]["tags"]["tag"]
    card = {c["id"]: c for c in json.loads((RES / f"card_{tag}.json").read_text())["cells"]}
    z = np.load(rows / "score_mobilepog__g2rec.npz")
    meta = json.loads(str(z["meta"]))
    rec, _ = R.load_record(meta["record"], ("detected",))
    p = np.load(RES / "preds" / f"score_{tag}" / "mobilepog__g2rec.npz")["g_cam"].astype(np.float64)
    pred = np.full((len(rec["detected"]), 3), np.nan)
    pred[z["pred_rows"]] = p
    pred /= np.linalg.norm(pred, axis=1, keepdims=True)
    res = DEV.score_deviation("mobilepog", z["label"], pred, rec["detected"].astype(bool), z["unit"], z["subject"], z["group"],
                              reported_only=DEV.reported_only_rule("mobilepog", None))
    for c in res["cells"]:
        if c.get("mdd") is not None:
            assert c["mdd"] == pytest.approx(card[c["id"]]["mdd"], abs=1e-9)


# ----------------------------------------------------------------------------- golden vectors

GATE_LITERT = "2.3.0"   # ai-edge-litert release in .venv-models, used for every gate number
LSB_TOL = 3   # integer kernels differ by a step or two between TFLite releases (2.3.0 vs 2.4.0 seen here) and on the NPU


def test_golden_reproduced_by_shipped_graphs_and_cside(man):
    """C-side steps exactly (from the golden's own stage values), graph outputs within LSB_TOL output steps."""
    gold = json.loads((FW / man["golden"]["file"]).read_text())
    A, B = interp(FW / man["graphs"]["A"]["file"]), interp(FW / man["graphs"]["B"]["file"])
    from gdref.landmarks import landmarks_to_features
    kinds = {"valid": 0, "rule_a": 0, "rule_b": 0}
    for f in gold["frames"]:
        lm = np.array(f["landmarks"], np.float32)
        assert cside.landmarks_ok(lm, f["width"], f["height"]) == f["valid"]["landmarks_ok"]
        if not f["valid"]["landmarks_ok"]:
            assert not f["valid"]["gaze_valid"] and "features" not in f
            kinds["rule_a"] += 1
            continue
        feat = cside.features_from_landmarks(lm, f["width"], f["height"])
        assert bool(cside.inputs_in_range(feat)) == f["valid"]["inputs_in_range"]
        if not f["valid"]["inputs_in_range"]:
            assert not f["valid"]["gaze_valid"] and "graph_a_output_q" not in f and np.abs(feat).max() > cside.FEATURE_LIMIT
            assert np.abs(feat - np.array(f["features"], np.float32)).max() == 0.0
            kinds["rule_b"] += 1
            continue
        kinds["valid"] += 1
        assert np.abs(feat - np.array(f["features"], np.float32)).max() == 0.0
        ref64 = landmarks_to_features(lm[None], np.array([f["width"]], float), np.array([f["height"]], float))[0]
        assert (np.abs(feat - ref64) <= 1e-5 + 4e-6 * np.abs(ref64)).all()   # float32 twin of the float64 reference
        ht, et = cside.gather(feat)
        assert np.array_equal(ht, np.array(f["head_tokens"], np.float32)) and np.array_equal(et, np.array(f["eye_tokens"], np.float32))
        da = A.get_input_details()[0]
        qa = cside.quantize(ht, *da["quantization"], da["dtype"])
        assert np.array_equal(qa, np.array(f["graph_a_input_q"]))
        A.set_tensor(da["index"], qa)
        A.invoke()
        oa = A.get_output_details()[0]
        assert np.abs(A.get_tensor(oa["index"]).astype(int) - np.array(f["graph_a_output_q"])).max() <= LSB_TOL
        a6 = cside.dequantize(np.array(f["graph_a_output_q"]), *oa["quantization"]).reshape(6)
        assert np.abs(a6 - np.array(f["a6"], np.float32)).max() == 0.0
        R = cside.rot6d(a6)
        assert np.abs(R - np.array(f["R"], np.float32)).max() == 0.0
        for d in B.get_input_details():
            tok = list(d["shape"]) == [62, 4]
            q = cside.quantize(et if tok else R.reshape(1, 9), *d["quantization"], d["dtype"])
            assert np.array_equal(q, np.array(f["graph_b_input_tokens_q"] if tok else f["graph_b_input_R_q"]))
            B.set_tensor(d["index"], q)
        B.invoke()
        ob = B.get_output_details()[0]
        assert np.abs(B.get_tensor(ob["index"]).astype(int) - np.array(f["graph_b_output_q"])).max() <= LSB_TOL
        e3 = cside.dequantize(np.array(f["graph_b_output_q"]), *ob["quantization"]).reshape(3)
        e, g = cside.post(R, e3)
        assert np.abs(g - np.array(f["g_ray"], np.float32)).max() == 0.0
        assert np.abs(cside.ray_to_cam(g, np.array(f["ray"])) - np.array(f["g_cam"])).max() < 1e-12
        assert f["valid"]["gaze_valid"] and cside.rot6d_ok(a6) and cside.post_ok(R, e3)
        # no graph output at its clamp: the widened output ranges leave headroom on every golden frame
        assert max(f["a6_of_output_range"], f["e3_of_output_range"]) < 0.9
    # the golden file covers extreme poses (features beyond the first graphs' 2.83 clip) and both invalid rules
    assert kinds["valid"] >= 9 and kinds["rule_a"] == 1 and kinds["rule_b"] == 1
    assert max(f["max_abs_feature"] for f in gold["frames"] if f["valid"]["gaze_valid"]) > 5.0


def test_cside_rot6d_matches_reference():
    """cside.rot6d equals gaze-deploy's rot6d (gdref/model.py, PyTorch) element by element, so a transposed R would fail."""
    torch = pytest.importorskip("torch")
    from gdref.geometry import ray_rotation
    from gdref.model import rot6d as rot6d_ref
    rng = np.random.default_rng(1)
    a = np.concatenate([rng.normal(size=(200, 6)), rng.normal(size=(50, 6)) * 4.0]).astype(np.float32)
    R = cside.rot6d(a)
    Rr = rot6d_ref(torch.from_numpy(a)).numpy()
    assert np.abs(R - Rr).max() < 2e-6
    a_asym = np.array([[1.0, 0.2, 0.1, 0.3, 1.0, 0.4]], np.float32)       # R not symmetric: R vs R^T is caught
    assert np.abs(cside.rot6d(a_asym) - rot6d_ref(torch.from_numpy(a_asym)).numpy()).max() < 1e-6
    assert np.abs(cside.rot6d(a_asym)[0] - cside.rot6d(a_asym)[0].T).max() > 0.1
    ray = rng.normal(size=(20, 3)) + [0, 0, 3]
    assert np.allclose(cside.ray_rotation(ray), ray_rotation(ray))


def test_cside_validity_rules():
    from gz_golden import landmarks
    lm = landmarks((0.0, 0.0, 0.0, (0.0, 0.0)))
    assert cside.landmarks_ok(lm, 640, 480)
    bad = lm.copy()
    bad[263] = bad[33]                                   # coincident outer corners: s = 0
    assert not cside.landmarks_ok(bad, 640, 480)
    bad = lm.copy()
    bad[362] = bad[263]                                  # left eye width 0
    assert not cside.landmarks_ok(bad, 640, 480)
    bad = lm.copy()
    bad[468, 0] = np.nan                                 # a token landmark not finite
    assert not cside.landmarks_ok(bad, 640, 480)
    assert not cside.landmarks_ok(lm * 0.01, 640, 480)   # face a few pixels wide: s < S_MIN_PX
    f = cside.features_from_landmarks(lm, 640, 480)
    assert cside.inputs_in_range(f)
    for v in (cside.FEATURE_LIMIT * 1.001, -cside.FEATURE_LIMIT * 1.5, np.nan, np.inf):
        g = f.copy()
        g[17, 3] = v
        assert not cside.inputs_in_range(g)
    g = f.copy()
    g[17, 3] = cside.FEATURE_LIMIT
    assert cside.inputs_in_range(g)
    assert not cside.rot6d_ok(np.zeros(6, np.float32))
    assert not cside.rot6d_ok(np.array([1, 0, 0, 2, 0, 0], np.float32))          # second vector parallel to the first: u = 0
    assert not cside.rot6d_ok(np.array([np.nan, 0, 0, 0, 1, 0], np.float32))
    assert cside.rot6d_ok(np.array([1, 0, 0, 0, 1, 0], np.float32))
    R = np.eye(3, dtype=np.float32)
    assert not cside.post_ok(R, np.zeros(3, np.float32)) and not cside.post_ok(R, np.full(3, np.nan, np.float32))
    assert cside.post_ok(R, np.array([0, 0, -1], np.float32))


def test_stress_results_recorded(man):
    """Fidelity outside the gates (review fix): held-out 100-Driver Cam1-4 day and night rows and the extreme-pose sweep."""
    t = man["gates"]["tags"]["tag"]
    st = json.loads((RES / f"stress_{t}.json").read_text())
    assert st["input_range"]["A"][1] == pytest.approx(cside.FEATURE_LIMIT, rel=1e-6)
    cams = [k for k in st["100driver"] if k.startswith("chk/") and k != "chk/ALL"]
    assert len(cams) == 8
    for k in cams:
        v = st["100driver"][k]
        assert v["clipped_pct"] == pytest.approx(v["invalid_pct"])     # every frame that would clip is marked invalid, no other
    assert man["gates"]["stress"]["held_out_100driver_chk"]["ALL"]["valid_max"] == pytest.approx(st["100driver"]["chk/ALL"]["valid"]["max"], abs=1e-4)
