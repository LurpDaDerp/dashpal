"""A3 arms: data loader, folds and feature geometry (tools/gaze_eval/arms). No sealed subject is ever loaded, held-out subjects
are never in their own fold's training rows, and the rebuilt features equal the shipped feature code."""
import numpy as np
import pytest

from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D

P = load_protocol()


def test_fold_table_uses_training_pool_only():
    ft = D.fold_table(P)
    for s, tab in ft.items():
        subs = set(tab)
        assert subs == set(P["sets"][s]["subjects"]["train_pool"]), s
        assert not subs & set(P["sets"][s]["subjects"]["sealed"]), s
    lbw = ft["lbw"]
    assert sorted(np.bincount(list(lbw.values())).tolist()) == [3] * 6          # 18 drivers, 6 folds of 3 (PROTOCOL 12.1)
    assert sorted(ft["mpiifacegaze"].values()) == list(range(10))                 # leave one out
    tune = set(D._columbia_tune(P))
    assert all((f >= 0) == (sub in tune) for sub, f in ft["columbia"].items())   # Columbia train identities: always trained on


def test_every_validation_subject_is_held_out_in_exactly_one_fold():
    ft = D.fold_table(P)
    for s in ("lbw", "mpiifacegaze", "sjtugaze", "columbia", "mobilepog", "gaze4hri", "rgbdgaze"):
        for sub in P["sets"][s]["subjects"]["validation"]:
            assert ft[s][sub] >= 0, (s, sub)


def test_features_from_F_matches_shipped_feature_code():
    import sys
    sys.path.insert(0, str(D.WT / "tools/models/gaze"))
    from gdref.landmarks import landmarks_to_features
    rng = np.random.default_rng(0)
    lm = rng.uniform(0.2, 0.8, (5, 478, 3))
    w, h = np.full(5, 640.0), np.full(5, 480.0)
    ref = landmarks_to_features(lm, w, h)
    F, _ = D.face_coords(lm[..., :2] * np.stack([w, h], -1)[:, None])
    np.testing.assert_allclose(D.features_from_F(F), ref, atol=1e-5)
    np.testing.assert_allclose(D.features_from_F(3.0 * F + 1.0), ref, atol=1e-5)   # renormalised: any centre / scale


def test_head_ray_from_matrix_is_a_rotation_and_ignores_nan():
    rng = np.random.default_rng(1)
    M = np.zeros((4, 4, 4))
    M[:, :3, :3] = np.linalg.qr(rng.normal(size=(4, 3, 3)))[0] * 1.3
    M[:, :3, 3] = rng.normal(size=(4, 3)) + [0, 0, -50]
    M[:, 3, 3] = 1
    M[2] = np.nan
    H = D.head_ray_from_matrix(M)
    ok = [0, 1, 3]
    np.testing.assert_allclose(H[ok] @ H[ok].transpose(0, 2, 1), np.tile(np.eye(3), (3, 1, 1)), atol=1e-9)
    assert np.isnan(H[2]).all()


def test_patch_normaliser_centres_each_eye_and_cancels_roll():
    from tools.gaze_eval.arms import patches as PT
    rng = np.random.default_rng(2)
    px = rng.uniform(250, 390, (478, 2))
    px[33], px[133], px[263], px[362] = (280, 240), (305, 242), (360, 238), (335, 240)
    K = (665.71, 665.71, 319.5, 239.5)
    a = np.radians(12.0)
    head = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])     # 12 deg roll
    W, Rn = PT.normalisers(px, K, head)
    for k, (i, j) in enumerate(PT.EYES):
        c = 0.5 * (px[i] + px[j])
        q = W[k] @ np.array([c[0], c[1], 1.0])
        np.testing.assert_allclose(q[:2] / q[2], (PT.PATCH_W / 2, PT.PATCH_H / 2), atol=1e-6)   # eye centre -> patch centre
        np.testing.assert_allclose(Rn[k] @ Rn[k].T, np.eye(3), atol=1e-12)
        assert abs(np.dot(Rn[k][1], head[:, 0])) < 1e-12                                       # virtual y orthogonal to head x


@pytest.fixture(scope="module")
def pool():
    if not D.POOL.exists():
        pytest.skip("pool not built (python -m tools.gaze_eval.arms.data build)")
    return D.load_pool()[0]


def test_pool_holds_no_sealed_subject(pool):
    subs = D.check_pool(pool, P)
    for s, lst in subs.items():
        assert not set(lst) & set(P["sets"][s]["subjects"]["sealed"])
    assert "ivgaze" not in subs                                                    # not trained on (PROTOCOL 3)


def test_folds_never_train_on_their_test_subjects(pool):
    from tools.gaze_eval.arms.run import folds
    key = np.char.add(np.char.add(pool["set"].astype(str), ":"), pool["subject"].astype(str))
    for name, (tr, te) in folds(pool).items():
        assert te.any() and not (tr & te).any(), name
        if name.startswith("cv"):
            assert not set(key[tr].tolist()) & set(key[te].tolist()), name       # validation subjects not in their fold's training
        if name.startswith("loco"):
            _, cam, _ = name.split("_")
            assert not (tr & (pool["set"] == "sjtugaze") & (pool["camera"] == cam)).any(), name
            assert not set(key[tr].tolist()) & set(key[te].tolist()), name
        if name.startswith("lodo"):
            assert not (tr & (pool["set"] == name[5:])).any(), name
