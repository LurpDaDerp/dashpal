"""Device-path step, scoring and sealed guards of the gaze evaluation harness (tools/gaze_eval/devpath.py, score.py, cli.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

from tools.gaze_eval import adapters as A
from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S

ROOT = Path(__file__).resolve().parents[1]
P = load_protocol()


def _fake_rows(lm_ok=True):
    K = np.array([[400.0, 401.0, 399.0, 411.3]])       # s > 1: the face can leave the 640 x 480 frame
    lm = np.full((1, 478, 3), np.nan, np.float32)
    if lm_ok:
        rng = np.random.default_rng(1)
        lm[0, :, :2] = rng.uniform(0.02, 0.22, (478, 2))     # a face near the top-left corner: must be shifted in
        lm[0, :, 2] = 0
    return dict(set="lbw", subject=np.array(["10"]), K=K, dist=np.zeros((1, 5)), w=np.array([800]), h=np.array([800]), lm=lm,
                eye_mm=np.array([[0.0, 0.0, 650.0]]), src=np.array(["x"]))


def test_plan_rows_shift_and_lens():
    from tools.gaze_eval import devpath as D
    d = _fake_rows()
    jobs, meta = D.plan_rows(d)
    sim = G.Similarity(*meta[0]["sim"])
    box = G.face_box(sim.apply(d["lm"][0, :, :2].astype(np.float64) * 800))
    assert box[0] >= -1e-9 and box[1] >= -1e-9 and box[2] <= 640 + 1e-9 and box[3] <= 480 + 1e-9
    assert meta[0]["shift"][0] > 0 and meta[0]["shift"][1] > 0
    lens = jobs[0]["lens"]
    Kd = sim.device_K(d["K"][0])
    assert np.allclose(lens[:4], [Kd[0], Kd[1], Kd[2] + 0.5, Kd[3] + 0.5]) and lens[4:] == (0.0, 0.0)
    assert abs(0.5 * (lens[0] + lens[1]) - G.DEV_F) < 1e-9
    # the float-landmark ray in the device frame equals the dataset landmark ray
    r = G.landmark_ray(d["lm"][0], 800, 800, d["K"][0])
    assert G.ang_err(jobs[0]["ray_fl_dev"][None], r[None])[0] < 1e-3


def test_plan_rows_fallback_box_from_annotated_eye():
    from tools.gaze_eval import devpath as D
    d = _fake_rows(lm_ok=False)
    _, meta = D.plan_rows(d)
    assert meta[0]["box_src"] == "annotated_eye" and meta[0]["shift"] == (0.0, 0.0)


def test_sealed_subjects_refused():
    with pytest.raises(A.SealedRefused):
        A.check_subjects("lbw", ["01"])
    with pytest.raises(A.SealedRefused):
        A.check_subjects("mpiifacegaze", ["p10", "p01"])
    A.check_subjects("lbw", P["sets"]["lbw"]["subjects"]["validation"])


def test_cli_sealed_refuses_without_flag(tmp_path, monkeypatch):
    from tools.gaze_eval import cli
    before = cli.PROTOCOL_MD.read_text()
    with pytest.raises(SystemExit) as e:
        cli.main(["sealed", "--set", "lbw"])
    assert "refused" in str(e.value)
    assert cli.PROTOCOL_MD.read_text() == before


def test_sealed_log_row_appended_once(tmp_path):
    from tools.gaze_eval import cli
    doc = tmp_path / "P.md"
    doc.write_text((ROOT / "docs/gaze_eval/PROTOCOL.md").read_text())
    row = cli.sealed_log_row(["lbw"], "abc1234", "tools/models/gaze/results/m1/sealed/x.json", date="2026-12-05")
    cli.append_sealed_log(row, doc)
    assert row in doc.read_text()
    with pytest.raises(SystemExit):
        cli.append_sealed_log(row, doc)


def test_score_path_constant_and_validity():
    label = G.vec_from_yaw_pitch(np.array([10.0, -5.0, 0.0, 3.0]), np.array([0.0, 5.0, -10.0, 2.0]))
    ray = G.unit(np.array([[0.1, 0.0, 1.0]] * 4))
    const = S.constant_pred(ray)
    assert np.allclose(const, -ray)
    pred = label.copy()
    valid = np.array([True, True, False, True])
    subj = np.array(["a", "a", "b", "b"])
    r = S.score_path(pred, valid, label, subj, const)
    assert r["valid_share"] == 0.75
    assert r["valid_frames"]["subject_mean"] == pytest.approx(0.0, abs=1e-9)
    e_const = G.ang_err(const[2:3], label[2:3])[0]
    assert r["all_frames"]["per_subject"]["b"] == pytest.approx(e_const / 2)
    assert r["pitch_gain"] == pytest.approx(1.0)
    assert S.constant_pred(np.full((1, 3), np.nan))[0].tolist() == [0.0, 0.0, -1.0]


def test_pitch_set_to_mean_line():
    rng = np.random.default_rng(3)
    yaw, pitch = rng.uniform(-20, 20, 200), rng.uniform(-15, 15, 200)
    label = G.vec_from_yaw_pitch(yaw, pitch)
    r = S.score_path(label, np.ones(200, bool), label, np.array(["s"] * 200), -label, train_pitch_mean=0.0)
    assert r["pitch_set_to_training_mean"]["subject_mean"] > 5


def test_ship_order_steps():
    shipped = dict(loco=8.0, lodo=9.0)
    base = dict(lbw_val=6.0, mpii_val=6.1, loco=8.1, lodo=9.1, loco_pitch_gain=0.7)
    arms = {"a": dict(base, tier="landmark", loco=8.2), "b": dict(base, tier="landmark", loco=7.9, loco_pitch_gain=0.3),
            "d": dict(base, tier="hybrid", loco=7.0)}
    r = S.ship_order(arms, shipped)
    assert r["step"] == 1 and r["ship"] == "a"
    arms["a"]["loco_pitch_gain"] = 0.2
    r = S.ship_order(arms, shipped)
    assert r["step"] == 2 and r["ship"] == "d"
    for a in arms.values():
        a["lbw_val"] = 7.0
    r = S.ship_order(arms, shipped)
    assert r["step"] == 3 and r["ship"] == "d"
    arms["d"]["loco_pitch_gain"] = 0.1
    r = S.ship_order(arms, shipped)
    assert r["step"] == 4 and len(r["notes"]) == 2


def test_baseline_results_use_validation_subjects_only():
    f = ROOT / "tools/models/gaze/results/m1/baseline_dev.json"
    if not f.exists():
        pytest.skip("baseline not computed yet")
    r = json.loads(f.read_text())
    for s, d in r["sets"].items():
        assert set(d["subjects"]) <= set(P["sets"][s]["subjects"]["validation"]), s
        assert not set(d["subjects"]) & set(P["sets"][s]["subjects"]["sealed"]), s


@pytest.mark.skipif(not (ROOT / "build_we2app/libdpv_host.so").exists() or not A.LBW_ROOT.exists(),
                    reason="host build or LBW not available")
def test_device_path_two_lbw_stills():
    """Two real stills through the host build: the lens read back equals the lens sent, FRAME gaze = Rn(ray)^T g_ray."""
    from tools.gaze_eval import devpath as D
    d = A.load("lbw", ["10"])
    jobs, _ = D.plan_rows(d, [0, len(d["subject"]) // 2])
    res = D.run_jobs(jobs, procs=1)
    for j, r in zip(jobs, res):
        assert np.allclose(r["lens_back"], np.float32(j["lens"]), rtol=1e-6)
        assert 3 <= r["feeds"] <= 8
        if r["flags"] & 2:
            g = G.cam_from_ray(G.unit(r["g_ray"].astype(np.float64)), r["ray"].astype(np.float64))
            assert G.ang_err(g[None], r["gaze"][None].astype(np.float64))[0] < 1e-3


def test_head_convention_signs_only():
    rng = np.random.default_rng(5)
    H = np.stack([G.ray_rotation(G.unit(np.r_[rng.normal(0, 0.1, 2), 1.0])) for _ in range(50)])
    C, info = S.head_convention(H @ np.diag([-1.0, -1.0, 1.0]))
    assert np.allclose(C, np.diag([-1.0, -1.0, 1.0])) and info["mean_trace"] > 2.9


def test_iod_similarity_sets_face_size_and_centre():
    from tools.gaze_eval import devpath as D
    d = _fake_rows()
    sim, src = D.iod_similarity(d, 0, 45.0)
    px = d["lm"][0, :, :2].astype(np.float64) * 800
    q = sim.apply(px)
    assert src == "float_landmarks" and abs(np.linalg.norm(q[33] - q[263]) - 45.0) < 1e-9
    assert np.allclose(0.5 * (q.min(0) + q.max(0)), G.DEV_C_CV)
    d2 = _fake_rows(lm_ok=False)
    sim2, src2 = D.iod_similarity(d2, 0, 45.0)
    assert src2 == "annotated_eye" and sim2.s == pytest.approx(45.0 / (400.5 * 90.0 / 650.0))
