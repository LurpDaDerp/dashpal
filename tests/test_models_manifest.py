"""firmware/we2/models/models_manifest.json must describe the files next to it exactly."""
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
sys.path.insert(0, str(ROOT / "tools" / "models"))

pytestmark = pytest.mark.skipif(not MAN.is_file(), reason="manifest not built")


def _man():
    return json.loads(MAN.read_text())


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _io_from_flatbuffer(path):
    import common
    m = common.load(path)
    g = m.subgraphs[0]

    def one(i):
        t = g.tensors[i]
        q = t.quantization
        sc = float(q.scale[0]) if q is not None and q.scale is not None and len(q.scale) else 0.0
        zp = int(q.zeroPoint[0]) if q is not None and q.zeroPoint is not None and len(q.zeroPoint) else 0
        return {"name": common.tname(t), "shape": [int(v) for v in t.shape],
                "dtype": np.dtype(common.NP_OF[t.type]).name, "scale": sc, "zero_point": zp}
    return [one(i) for i in g.inputs], [one(i) for i in g.outputs]


def test_models_present():
    keys = [m["key"] for m in _man()["models"]]
    assert keys == ["detector", "landmarks"]


@pytest.mark.parametrize("key", ["detector", "landmarks"])
def test_files_and_hashes(key):
    m = next(x for x in _man()["models"] if x["key"] == key)
    f, pre = MDIR / m["file"], MDIR / m["pre_vela_file"]
    assert f.is_file() and pre.is_file()
    assert _sha(f) == m["sha256"] and f.stat().st_size == m["bytes"]
    assert _sha(pre) == m["pre_vela_sha256"] and pre.stat().st_size == m["pre_vela_bytes"]
    assert (MDIR / m["summary_csv"]).is_file()


@pytest.mark.parametrize("key", ["detector", "landmarks"])
def test_io_tensors_match_files(key):
    m = next(x for x in _man()["models"] if x["key"] == key)
    for path in (MDIR / m["pre_vela_file"], MDIR / m["file"]):
        ins, outs = _io_from_flatbuffer(path)
        assert [(t["name"], t["shape"], t["dtype"]) for t in ins] == [(t["name"], t["shape"], t["dtype"]) for t in m["inputs"]]
        assert [(t["name"], t["shape"], t["dtype"]) for t in outs] == [(t["name"], t["shape"], t["dtype"]) for t in m["outputs"]]
        for a, b in zip(ins + outs, m["inputs"] + m["outputs"]):
            assert a["zero_point"] == b["zero_point"]
            assert abs(a["scale"] - b["scale"]) <= 1e-9 * max(1.0, abs(b["scale"]))


def test_integer_io_and_npu_only():
    for m in _man()["models"]:
        for t in m["inputs"] + m["outputs"]:
            assert t["dtype"] in ("int8", "int16"), (m["key"], t)
        assert m["cpu_ops"] == [], (m["key"], m["cpu_ops"])
        assert m["vela"]["cpu_ops"] == 0
        assert m["arena_estimate_bytes"] > 0


@pytest.mark.parametrize("key", ["detector", "landmarks"])
def test_vela_file_is_npu_only(key):
    """Parse the Vela-compiled file itself (not the manifest): its only operator is the CUSTOM 'ethos-u' op."""
    import common
    m = next(x for x in _man()["models"] if x["key"] == key)
    fb = common.load(MDIR / m["file"])
    ops = []
    for g in fb.subgraphs:
        for op in g.operators:
            oc = fb.operatorCodes[op.opcodeIndex]
            code = max(int(oc.builtinCode), int(oc.deprecatedBuiltinCode))
            custom = oc.customCode.decode() if isinstance(oc.customCode, bytes) else (oc.customCode or "")
            ops.append((code, custom))
    assert ops == [(common.OP.CUSTOM, "ethos-u")], ops


def _firmware_flash_map():
    import re
    txt = (ROOT / "firmware" / "we2" / "app" / "dashpal_vision" / "common_config.h").read_text()
    v = {k: int(x, 16) for k, x in re.findall(r"#define\s+(DPV_FLASH_(?:OFF|SLOT)_\w+)\s+\(?(0x[0-9a-fA-F]+)u?", txt)}
    return {"detector": (v["DPV_FLASH_OFF_DET"], v["DPV_FLASH_SLOT_DET"]), "landmarks": (v["DPV_FLASH_OFF_LMK"], v["DPV_FLASH_SLOT_LMK"])}


def test_flash_layout():
    """Offsets equal the firmware's flash map (common_config.h owns it), 4 KiB aligned, files fit their slots."""
    fmap = _firmware_flash_map()
    for m in _man()["models"]:
        off, end = int(m["flash_offset"], 16), int(m["flash_end"], 16)
        assert (off, m["flash_slot_bytes"]) == fmap[m["key"]], (m["key"], hex(off))
        assert int(m["flash_addr"], 16) == off
        assert off % 4096 == 0
        assert end - off == m["bytes"] <= m["flash_slot_bytes"]


def test_output_ranges():
    """Landmark output covers +-512 px (no clipping of off-crop points at about 239.5 px); detector logits
    use MediaPipe's +-100 clip range, so a logit near 0 is not rounded to exactly score 0.5 by a coarse step."""
    man = {m["key"]: m for m in _man()["models"]}
    lm = next(t for t in man["landmarks"]["outputs"] if t["name"] == "Identity")
    assert lm["dtype"] == "int16" and lm["zero_point"] == 0 and abs(lm["scale"] * 32767 - 512.0) < 1e-3
    cls = next(t for t in man["detector"]["outputs"] if t["name"] == "classificators")
    assert cls["dtype"] == "int16" and cls["zero_point"] == 0 and abs(cls["scale"] * 32767 - 100.0) < 1e-4


def test_calibration_people_not_held_out():
    """The calibration sets (tools/models/calib_set.py) hold no held-out person (LBW 21-28, 100-Driver P071-P100)."""
    import calib_set
    if not (calib_set.CALIB.is_file() and calib_set.HELDOUT.is_file() and calib_set.EXTRA.is_file()):
        pytest.skip("crops missing")
    r = calib_set.check_disjoint()
    assert r["overlap"] == [], r
    e = np.load(calib_set.EXTRA)
    keep = calib_set.extra_clean_mask(e["sessions"])
    assert keep.sum() == 235 and (~keep).sum() == 85
    assert all(calib_set.lbw_subject(s) <= 20 for s in e["sessions"][keep])


def test_input_quantisation_convention():
    """Firmware feeds pixel - 128: the mesh input is exactly u8/255 (1/255, -128); the detector input
    is (u8 - 128)/127.5 (2/255, 0)."""
    man = {m["key"]: m for m in _man()["models"]}
    lm, fd = man["landmarks"]["inputs"][0], man["detector"]["inputs"][0]
    assert lm["shape"] == [1, 256, 256, 3] and abs(lm["scale"] - 1 / 255) < 1e-9 and lm["zero_point"] == -128
    assert fd["shape"] == [1, 128, 128, 3] and abs(fd["scale"] - 2 / 255) < 1e-9 and fd["zero_point"] == 0


def test_landmark_model_fidelity_regression():
    """The shipped pre-Vela landmark model against the float original on held-out 100-Driver crops of
    held-out people (build_models_probe/t1/data/crops_heldout.npz, persons P071-P100, 16 day + 16 night;
    never used for calibration): the ARCHITECTURE.md section 5 gates. The full held-out evaluation
    (LBW + 100-Driver day + night) is tools/models/eval_landmarks.py."""
    import common
    crops = ROOT / "build_models_probe" / "t1" / "data" / "crops_heldout.npz"
    if not crops.is_file():
        pytest.skip("crops missing")
    m = next(x for x in _man()["models"] if x["key"] == "landmarks")
    z = np.load(crops)
    person = np.array([int(p[1:]) if str(p).startswith("P") else -1 for p in z["person"]])
    assert set(person[person > 0]) <= set(range(71, 101))
    pick = np.r_[np.flatnonzero((z["src"] == "d100") & (z["tod"] == "day"))[:16], np.flatnonzero(z["tod"] == "night")[:16]]
    X = z["mesh_u8"][pick]
    ref = common.run_mesh(ROOT / "models" / "face_landmarks_detector.tflite", X)["lm"]
    q = common.run_mesh(MDIR / m["pre_vela_file"], X)["lm"]
    f = common.fidelity(q, ref)
    assert f["eye_iris_mean_px"] <= 0.8, f
    assert f["iris_rel_eye_p95_pct"] <= 2.7, f
