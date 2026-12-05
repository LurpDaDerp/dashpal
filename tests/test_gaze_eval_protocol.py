"""The sealed gaze evaluation protocol (docs/gaze_eval/PROTOCOL.md, tools/gaze_eval/protocol.json) agrees with gaze-deploy's
splits.json: same sealed lists, validation inside training, no sealed subject in any training or validation list, and any
result file of the accuracy track holds no sealed subject."""
import json
from pathlib import Path

import pytest

from tools.gaze_eval import PROTOCOL_JSON, SPLITS_JSON, derive, load_protocol, select_validation, sha256_file

ROOT = Path(__file__).resolve().parents[1]
P = load_protocol()
EXPECTED_SEALED_N = {"lbw": 10, "mpiifacegaze": 5, "sjtugaze": 5, "mobilepog": 5, "rgbdgaze": 10, "gaze4hri": 11, "ivgaze": 25, "columbia": 0}
EXPECTED_VAL_N = {"lbw": 4, "mpiifacegaze": 2}
have_splits = pytest.mark.skipif(not SPLITS_JSON.exists(), reason="gaze-deploy splits.json not on this machine")


def test_sealed_counts_and_disjoint():
    for s, d in P["sets"].items():
        sub = d["subjects"]
        assert len(sub["sealed"]) == EXPECTED_SEALED_N[s], s
        sealed = set(sub["sealed"])
        for part in ("train_pool", "validation", "train_fit"):
            assert not sealed & set(sub[part]), (s, part)
        assert set(sub["validation"]) <= set(sub["train_pool"]), s
        assert set(sub["train_fit"]) | set(sub["validation"]) == set(sub["train_pool"]), s
        assert not set(sub["train_fit"]) & set(sub["validation"]), s
        assert sub["validation"] == sorted(sub["validation"])
    for s, n in EXPECTED_VAL_N.items():
        assert len(P["sets"][s]["subjects"]["validation"]) == n


def test_columbia_validation_from_tune_only():
    sub = P["sets"]["columbia"]["subjects"]
    assert P["sets"]["columbia"]["validation_drawn_from"] == "tune"
    assert P["sets"]["columbia"]["development_only"] is True
    assert sub["sealed"] == []


@have_splits
def test_matches_splits_json():
    splits = json.loads(SPLITS_JSON.read_text())
    assert P["splits"]["sha256"] == sha256_file(SPLITS_JSON), "splits.json changed since the protocol was sealed"
    for s, d in P["sets"].items():
        src = splits["sets"][s]
        assert d["subjects"]["sealed"] == sorted(src["sealed"]), s
        pool = sorted(x for r in d["pool_roles"] for x in src[r])
        assert d["subjects"]["train_pool"] == pool, s
        assert set(d["subjects"]["validation"]) <= set(src[d["validation_drawn_from"]]), s
    assert P["sets"]["sjtugaze"]["excluded"] == splits["sets"]["sjtugaze"]["excluded"]
    for x in splits["sets"]["sjtugaze"]["excluded"]:
        assert x not in P["sets"]["sjtugaze"]["subjects"]["train_pool"]


@have_splits
def test_validation_rederives():
    """The stored lists are authoritative; this catches an edit by hand or a numpy that draws differently."""
    splits = json.loads(SPLITS_JSON.read_text())
    d = derive(splits)
    for s in P["sets"]:
        assert P["sets"][s]["subjects"] == d[s], s


def test_select_validation_is_deterministic():
    ids = [f"x{i:02d}" for i in range(18)]
    a = select_validation("lbw", ids)
    assert a == select_validation("lbw", list(reversed(ids))) and len(a) == 4


def test_device_rules_and_counts():
    dp = P["device_path"]
    assert dp["lens"] == {"fx": 665.71, "fy": 665.71, "cx": 320.0, "cy": 240.0, "pixel_convention": "mpgraph: pixel i centre at i + 0.5",
                          "k1": 0.0, "k2": 0.0, "source": "firmware default pinhole"}
    assert (dp["frame"]["w"], dp["frame"]["h"]) == (640, 480)
    assert dp["orientation"] == {"k": 0, "locked": True, "roll_correct": False}
    assert dp["seed"] == P["seed"] == 20261205
    assert P["metric"]["bootstrap"]["resamples"] == 10000
    assert P["sealed_scorings"]["allowed"] == 2
    assert set(P["validity"]["rules"]) == {"a", "b", "c", "d"}


def test_validity_constants_match_firmware():
    h = (ROOT / "firmware/we2/app/dashpal_vision/dpv_gaze.h").read_text()
    for name, val in (("DPV_GZ_FEATURE_LIMIT", "8.0f"), ("DPV_GZ_S_MIN_PX", "10.0f"), ("DPV_GZ_W_MIN_PX", "1.0f"), ("DPV_GZ_VEC_MIN", "1e-6f")):
        assert f"#define {name} {val}" in h, name


def test_results_hold_no_sealed_subject():
    sealed = {s: set(d["subjects"]["sealed"]) for s, d in P["sets"].items()}
    for f in (ROOT / "tools/models/gaze/results").glob("a1_*.json"):
        r = json.loads(f.read_text())
        for s, used in r.get("subjects_used", {}).items():
            assert not sealed.get(s, set()) & set(used), (f.name, s)


def test_protocol_doc_lists_the_same_validation_subjects():
    doc = (ROOT / "docs/gaze_eval/PROTOCOL.md").read_text()
    assert P["splits"]["sha256"] in doc
    for s, d in P["sets"].items():
        for x in d["subjects"]["validation"]:
            assert x in doc, (s, x)
    assert PROTOCOL_JSON.exists()
