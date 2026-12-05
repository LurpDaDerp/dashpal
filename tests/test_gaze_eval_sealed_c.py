"""Sealed scoring #1 of configuration C (tools/gaze_eval/sealed_c.py): guards, log row, board subset rule, V9 reference line.
No sealed row is read here."""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "tools/gaze_eval/protocol.json").read_text())


def test_cli_refuses_without_flag_and_leaves_protocol():
    from tools.gaze_eval import cli
    before = cli.PROTOCOL_MD.read_text()
    with pytest.raises(SystemExit) as e:
        cli.main(["sealed"])
    assert "refused" in str(e.value)
    with pytest.raises(SystemExit) as e:
        cli.main(["sealed-board-stills", "--out", "/tmp/x.npz"])
    assert "refused" in str(e.value)
    assert cli.PROTOCOL_MD.read_text() == before


def test_log_row_names_c_and_references(tmp_path):
    from tools.gaze_eval import cli
    from tools.gaze_eval import sealed_c as SC
    row = SC.log_row(["lbw", "ivgaze"], ["mobilepog"], "abc1234", "tools/models/gaze/results/m1/sealed/sealed1_c.json", "2026-12-05")
    for part in ("| 1 |", SC.C_COMMIT, "abc1234", "association + refresh-fix", "lib_assoc_rf_b49e5d4e1c41.so", SC.SHA_C[:12],
                 SC.SHA_C_E960939[:12], "lib_hhyb.so", SC.SHA_H[:12], "ridge_v9_c.npz", "float", "lbw, ivgaze, mobilepog"):
        assert part in row, part
    doc = tmp_path / "P.md"
    text = (ROOT / "docs/gaze_eval/PROTOCOL.md").read_text()      # the real file now logs row #1: start from a copy without it
    doc.write_text("\n".join(ln for ln in text.split("\n") if not ln.startswith("| 1 |")))
    assert not SC.logged_once(doc.read_text())
    cli.append_sealed_log(row, doc)
    assert SC.logged_once(doc.read_text())
    with pytest.raises(SystemExit):
        cli.append_sealed_log(row, doc)


def test_run_refuses_when_output_exists(tmp_path, monkeypatch):
    from tools.gaze_eval import cli
    from tools.gaze_eval import sealed_c as SC
    f = tmp_path / "sealed1_c.json"
    f.write_text("{}")
    monkeypatch.setattr(SC, "OUT", f)
    before = cli.PROTOCOL_MD.read_text()
    with pytest.raises(SystemExit) as e:
        SC.run(dry=False)
    assert "runs once" in str(e.value)
    assert cli.PROTOCOL_MD.read_text() == before


def test_board_subset_rule():
    from tools.gaze_eval import sealed_c as SC
    rows = {"lbw": {"01": list(range(100, 400, 3)), "03": [5, 9, 2]}, "mpiifacegaze": {"p01": list(range(1000))}, "sjtugaze": {"p01": [1]}}
    b = SC.board_subset(rows)
    assert set(b) == {"lbw", "mpiifacegaze"}
    want = sorted(np.random.default_rng([20261205, zlib.crc32(b"lbw"), zlib.crc32(b"01")]).choice(np.array(rows["lbw"]["01"]), 40,
                                                                                                    replace=False).tolist())
    assert b["lbw"]["01"] == want
    assert b["lbw"]["03"] == [2, 5, 9]
    assert len(b["mpiifacegaze"]["p01"]) == 40 and b["mpiifacegaze"]["p01"] == sorted(b["mpiifacegaze"]["p01"])
    assert SC.board_subset(rows) == b


def test_accessory_tokens():
    from tools.gaze_eval import sealed_c as SC
    root = "/x/IVGazeDataset/Origin/20221013/"
    assert SC.accessory(root + "subject0101_eye_glasses_masked_out/1.jpg") == (True, False)
    assert SC.accessory(root + "subject0104_eye_glasses_mask_out/1.jpg") == (True, False)
    assert SC.accessory(root + "subject0115_eye_sum_sec_out/3.jpg") == (False, True)
    assert SC.accessory(root + "subject0100_eye_glasses_in/1.jpg") == (False, False)
    assert SC.accessory(root + "subject0050_eye_nomask_out/1.jpg") == (False, False)


def test_dry_subjects_are_validation_only():
    from tools.gaze_eval import sealed_c as SC
    for s, subs in SC.DRY_SUBJECTS.items():
        assert set(subs) <= set(P["sets"][s]["subjects"]["validation"])
        assert not set(subs) & set(P["sets"][s]["subjects"]["sealed"])
    assert set(SC.DEVICE_SETS) | set(SC.FLOAT_SETS) == {s for s, d in P["sets"].items() if d["subjects"]["sealed"]}


def test_v9_reference_matches_the_arm_code():
    """v9_device (numpy, ship-fit npz) equals the arms' torch path (features_from_F, standardise, ridge, to_cam) on a validation cache."""
    torch = pytest.importorskip("torch")
    from tools.gaze_eval import devpath as D
    from tools.gaze_eval import sealed_c as SC
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import ablate as AB
    from tools.gaze_eval.arms.v8_refs import _Std
    path = D.cache_path("shipped_assoc_rf", "mpiifacegaze", "p13")
    if not path.exists() or not SC.RIDGE_V9.exists():
        pytest.skip("validation cache or V9 ship fit not built")
    c = D.load_cache("shipped_assoc_rf", "mpiifacegaze", ["p13"])
    c = {k: v[:300] for k, v in c.items()}
    g, ok = SC.v9_device(c, "device")
    z = np.load(SC.RIDGE_V9)
    n = len(c["flags"])
    F = c["feat"].reshape(n, 98, 4)[ok][..., :2]
    H = (ray_rotation(c["ray"][ok].astype(np.float64)) @ c["head_R"].reshape(n, 3, 3)[ok].astype(np.float64)).reshape(-1, 9)
    W = torch.as_tensor(z["W"], dtype=torch.float32)
    ref = AB.to_cam(AB.g_ray(_Std(z["mu"], z["sd"]), W, F, H), c["ray"][ok])
    from tools.gaze_eval import geometry as G
    assert ok.sum() > 200
    assert float(np.max(G.ang_err(g[ok], ref))) < 1e-3
