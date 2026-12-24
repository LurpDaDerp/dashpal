"""The PReLU-rewritten float landmark graph must equal the stock FaceLandmarker v2 mesh.

Builds the rewrite from models/face_landmarks_detector.tflite with tools/models/prelu_rewrite.py
(inner PReLUs: dwmax, stream PReLUs: minmax, the shipped choice) and compares outputs on held-out crops:
  * float64 evaluation of both graphs (tools/models/ref64.py): max abs difference <= 1e-5;
  * TFLite float32 runtime: max abs difference <= 1e-5 too (the dwmax/minmax rewrite is bit-exact in
    float32 because max/min only select values and a*y + 0 is the same float product as PReLU's a*y).
Also checks every alpha <= 1 / > 1 split and that no PRELU op is left.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "models"))

common = pytest.importorskip("common")
import prelu_rewrite as R  # noqa: E402
import ref64  # noqa: E402

SRC = ROOT / "models" / "face_landmarks_detector.tflite"
CROPS = ROOT / "artifacts" / "heldout_crops.npz"


@pytest.fixture(scope="module")
def graphs(tmp_path_factory):
    d = tmp_path_factory.mktemp("rw")
    f32 = d / "lm_f32.tflite"
    rw = d / "lm_rw.tflite"
    common.to_float32(SRC, f32)
    info = R.rewrite(f32, rw, "dwmax", "minmax")
    return f32, rw, info


@pytest.mark.skipif(not SRC.is_file() or not CROPS.is_file(), reason="model or crops missing")
def test_all_prelus_rewritten(graphs):
    _, rw, info = graphs
    assert info["prelus"] == 69
    assert info["counts"] == {"dwmax": 34, "minmax": 35}
    m = common.load(rw)
    names = [common.opname(m, op) for op in m.subgraphs[0].operators]
    assert "PRELU" not in names


@pytest.mark.skipif(not SRC.is_file() or not CROPS.is_file(), reason="model or crops missing")
def test_float32_widening_exact(graphs):
    f32, _, _ = graphs
    X = np.load(CROPS)["mesh_u8"][:4]
    a, b = common.run_mesh(SRC, X), common.run_mesh(f32, X)
    assert np.abs(a["lm"] - b["lm"]).max() == 0.0
    assert np.abs(a["presence"] - b["presence"]).max() == 0.0


@pytest.mark.skipif(not SRC.is_file() or not CROPS.is_file(), reason="model or crops missing")
def test_rewrite_equals_original_tflite_float32(graphs):
    f32, rw, _ = graphs
    X = np.load(CROPS)["mesh_u8"][:8]
    w = R.check(SRC, rw, X)
    assert max(w.values()) <= 1e-5, w


@pytest.mark.skipif(not SRC.is_file() or not CROPS.is_file(), reason="model or crops missing")
def test_rewrite_equals_original_float64(graphs):
    f32, rw, _ = graphs
    X = np.load(CROPS)["mesh_u8"][:1]
    d = ref64.max_diff(f32, rw, X)["outputs_max_abs_diff_f64"]
    assert max(d) <= 1e-5, d


@pytest.mark.skipif(not SRC.is_file() or not CROPS.is_file(), reason="model or crops missing")
def test_float64_reference_matches_tflite(graphs):
    """The float64 evaluator itself agrees with TFLite float32 on the original graph (to float32 rounding)."""
    f32, _, _ = graphs
    X = np.load(CROPS)["mesh_u8"][:1]
    y = ref64.run(f32, X.astype(np.float64) / 255.0)[0].reshape(478, 3)
    r = common.run_mesh(f32, X)["lm"][0]
    assert np.abs(y - r).max() < 1e-3


CLE = ROOT / "build_models_probe" / "t1" / "lm_f32_dwmax_minmax_cle50c.tflite"


@pytest.mark.skipif(not SRC.is_file() or not CROPS.is_file() or not CLE.is_file(), reason="model, crops or CLE graph missing")
def test_cle_graph_close_to_original():
    """The float graph the shipped model is quantised from is the rewrite PLUS cross-layer equalisation
    (tools/models/lm_calib.py). Equalisation rescales weights by per-channel factors, so it is exact in real
    arithmetic but not bit-exact in float32: its outputs differ from the original by float32 rounding only
    (measured max 1.7e-4 px on the landmarks). Tolerance 1e-3 px / 1e-3 logit; the 1e-5 exactness bound
    applies to the rewrite alone (tests above)."""
    X = np.load(CROPS)["mesh_u8"][:8]
    w = R.check(SRC, CLE, X)
    assert w["Identity"] <= 1e-3 and w["Identity_1"] <= 1e-3, w
